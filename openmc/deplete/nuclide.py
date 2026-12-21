"""Nuclide module.xml.etree.Ele

Contains the per-nuclide components of a depletion chain.
"""

import bisect
import re
from collections.abc import Mapping
from collections import namedtuple, defaultdict
from warnings import warn
from numbers import Real

import lxml.etree as ET
import numpy as np

from openmc.checkvalue import check_type
from openmc.stats import Univariate
from .._xml import get_elem_list, get_text

__all__ = [
    "DecayTuple", "ReactionTuple", "Nuclide", "FissionYield",
    "FissionYieldDistribution"]


DecayTuple = namedtuple('DecayTuple', 'type target branching_ratio')
DecayTuple.__doc__ = """\
Decay mode information

Parameters
----------
type : str
    Type of the decay mode, e.g., 'beta-'
target : str or None
    Nuclide resulting from decay. A value of ``None`` implies the
    target does not exist in the currently configured depletion
    chain
branching_ratio : float
    Branching ratio of the decay mode

"""
try:
    DecayTuple.type.__doc__ = None
    DecayTuple.target.__doc__ = None
    DecayTuple.branching_ratio.__doc__ = None
except AttributeError:
    # Can't set __doc__ on properties on Python 3.4
    pass


ReactionTuple = namedtuple(
    'ReactionTuple', 'type target Q branching_ratio pendf_lfs',
    defaults=(None,))
ReactionTuple.__doc__ = """\
Transmutation reaction information

Parameters
----------
type : str
    Type of the reaction, e.g., 'fission'
target : str or None
    Nuclide resulting from reaction. A value of ``None``
    implies either no single target, e.g. from fission,
    or that the target nuclide is not considered
    in the current depletion chain
Q : float
    Q value of the reaction in [eV]
branching_ratio : float
    Branching ratio of the reaction
pendf_lfs : int or None
    Informational MF=10 final-state (``LFS``) level index of the PENDF
    partial this reaction was built from, or ``None`` when the reaction is
    not backed by an MF=10 partial. Purely an audit record; nothing in the
    depletion solve keys on it.

"""
try:
    ReactionTuple.type.__doc__ = None
    ReactionTuple.target.__doc__ = None
    ReactionTuple.Q.__doc__ = None
    ReactionTuple.branching_ratio.__doc__ = None
    ReactionTuple.pendf_lfs.__doc__ = None
except AttributeError:
    pass


# Trailing metastable qualifier, e.g. the '_m1' in the product name 'In116_m1'
# or in the product-qualified reaction type '(n,gamma)_m1'. The captured group
# is the isomer ordinal used when folding/unfolding <isomeric_branching>.
_ISOMER_SUFFIX = re.compile(r'_m(\d+)$')


def _isomer_ordinal(name):
    """Return the ``_m<n>`` isomer ordinal of a name, or 0 when it has none."""
    match = _ISOMER_SUFFIX.search(name)
    return int(match.group(1)) if match else 0


def _unfold_isomeric_branching(base_type, iso_elem, elem_Q):
    """Expand a folded ``<isomeric_branching>`` child into ReactionTuples.

    Each index-parallel list entry becomes one qualified
    :class:`ReactionTuple`. The ground pathway keeps ``base_type``; a metastable
    pathway gets an ``_m<n>`` suffix where ``n`` is the isomer ordinal parsed
    from the *target* name (not the LFS value). See the Phase 1 chain spec.

    A non-zero LFS whose target carries NO ``_m<n>`` suffix is a
    GROUND-RECIPIENT entry: the patcher's ``--orphan-policy reattribute`` folds
    an unidentified level's share into the reaction's ground product, which
    keeps the level's own LFS (and Q) while naming the ground as its target.
    Such an entry is read back as a second ``base_type`` pathway -- the LFS
    distinguishes the two, and the collapse sums same-named rows by design.

    Parameters
    ----------
    base_type : str
        Reaction type from the parent ``<reaction>`` element, e.g. ``'(n,gamma)'``.
    iso_elem : lxml.etree._Element
        The ``<isomeric_branching>`` child.
    elem_Q : float
        Q value on the parent element, used as the per-entry fallback when the
        child omits ``Q`` (and its ``q_values`` legacy alias).
    """
    targets = get_text(iso_elem, "targets", "").split()

    # A child with a 'gendf_lfs' list is the GENDF form and is never unfolded
    lfs_text = iso_elem.get("pendf_lfs")
    lfs_vals = [int(v) for v in lfs_text.split()] if lfs_text is not None else None
    if lfs_vals is not None and len(lfs_vals) != len(targets):
        warn(f"isomeric_branching LFS count ({len(lfs_vals)}) != target count "
             f"({len(targets)}) for reaction '{base_type}'; ignoring LFS")
        lfs_vals = None

    # Per-entry Q values, else the element Q (or 0.0) applies to every entry.
    # Canonical attribute is 'Q'; 'q_values' is the legacy alias (dual-read).
    q_text = iso_elem.get("Q")
    if q_text is None:
        q_text = iso_elem.get("q_values")
    q_vals = [float(v) for v in q_text.split()] if q_text is not None else None
    if q_vals is not None and len(q_vals) != len(targets):
        warn(f"isomeric_branching Q count ({len(q_vals)}) != target "
             f"count ({len(targets)}) for reaction '{base_type}'; using element Q")
        q_vals = None

    reactions = []
    for i, target in enumerate(targets):
        lfs = lfs_vals[i] if lfs_vals is not None else None
        Q = q_vals[i] if q_vals is not None else elem_Q

        # Ground vs metastable: keyed on LFS when known, else the target suffix.
        ordinal = _isomer_ordinal(target)
        is_ground = (lfs == 0) if lfs is not None else (ordinal == 0)
        # A ground-named target is a ground pathway whatever its LFS: with
        # lfs == 0 it is the reaction's own ground row, with lfs != 0 it is a
        # ground-RECIPIENT fold (see the docstring). Only the target name can
        # carry an isomer ordinal, so there is nothing else such an entry could
        # mean and nothing is lost by reading it.
        if is_ground or ordinal == 0:
            r_type = base_type
        else:
            r_type = f"{base_type}_m{ordinal}"
        reactions.append(ReactionTuple(r_type, target, Q, 1.0, lfs))

    return reactions


class Nuclide:
    """Decay modes, reactions, and fission yields for a single nuclide.

    Parameters
    ----------
    name : str, optional
        GNDS name of this nuclide, e.g. ``"He4"``, ``"Am242_m1"``

    Attributes
    ----------
    name : str or None
        Name of nuclide.
    half_life : float or None
        Half life of nuclide in [s].
    decay_energy : float
        Energy deposited from decay in [eV].
    n_decay_modes : int
        Number of decay pathways.
    decay_modes : list of openmc.deplete.DecayTuple
        Decay mode information. Each element of the list is a named tuple with
        attributes 'type', 'target', and 'branching_ratio'.
    n_reaction_paths : int
        Number of possible reaction pathways.
    reactions : list of openmc.deplete.ReactionTuple
        Reaction information. Each element of the list is a named tuple with
        attributes 'type', 'target', 'Q', 'branching_ratio', and the optional
        informational 'pendf_lfs'.
    sources : dict
        Dictionary mapping particle type as string to energy distribution of
        decay source represented as :class:`openmc.stats.Univariate`
    yield_data : FissionYieldDistribution or None
        Fission product yields at tabulated energies for this nuclide. Can be
        treated as a nested dictionary ``{energy: {product: yield}}``
    yield_energies : tuple of float or None
        Energies at which fission product yields exist
    """

    def __init__(self, name=None):
        # Information about the nuclide
        self.name = name
        self.half_life = None
        self.decay_energy = 0.0

        # Decay paths
        self.decay_modes = []

        # Reaction paths
        self.reactions = []

        # Decay sources
        self.sources = {}

        # Neutron fission yields, if present
        self._yield_data = None

    def __repr__(self):
        n_modes, n_rx = self.n_decay_modes, self.n_reaction_paths
        return f"<Nuclide: {self.name} ({n_modes} modes, {n_rx} reactions)>"

    @property
    def n_decay_modes(self):
        return len(self.decay_modes)

    @property
    def n_reaction_paths(self):
        return len(self.reactions)

    @property
    def yield_data(self):
        if self._yield_data is None:
            return None
        return self._yield_data

    @yield_data.setter
    def yield_data(self, fission_yields):
        if fission_yields is None:
            self._yield_data = None
        else:
            check_type("fission_yields", fission_yields, Mapping)
            if isinstance(fission_yields, FissionYieldDistribution):
                self._yield_data = fission_yields
            else:
                self._yield_data = FissionYieldDistribution(fission_yields)

    @property
    def yield_energies(self):
        if self._yield_data is None:
            return None
        return self.yield_data.energies

    def add_decay_mode(self, type, target, branching_ratio):
        """Add decay mode to the nuclide

        Parameters
        ----------
        type : str
            Type of the decay mode, e.g., 'beta-'
        target : str or None
            Nuclide resulting from decay. A value of ``None`` implies the
            target does not exist in the currently configured depletion
            chain
        branching_ratio : float
            Branching ratio of the decay mode

        """
        self.decay_modes.append(
            DecayTuple(type, target, branching_ratio)
        )

    def add_reaction(self, type, target, Q, branching_ratio, pendf_lfs=None):
        """Add transmutation reaction to the nuclide

        Parameters
        ----------
        type : str
            Type of the reaction, e.g., 'fission'
        target : str or None
            Nuclide resulting from reaction. A value of ``None``
            implies either no single target, e.g. from fission,
            or that the target nuclide is not considered
            in the current depletion chain
        Q : float
            Q value of the reaction in [eV]
        branching_ratio : float
            Branching ratio of the reaction
        pendf_lfs : int or None, optional
            Informational MF=10 final-state (``LFS``) level index of the PENDF
            partial this reaction was built from. ``None`` (the default) marks a
            reaction that is not backed by an MF=10 partial.

        """
        self.reactions.append(
            ReactionTuple(type, target, Q, branching_ratio, pendf_lfs)
        )

    @classmethod
    def from_xml(cls, element, root=None, fission_q=None):
        """Read nuclide from an XML element.

        Parameters
        ----------
        element : lxml.etree._Element
            XML element to read nuclide data from
        root : lxml.etree._Element, optional
            Root XML element for chain file (only used when fission product
            yields are borrowed from another parent)
        fission_q : None or float
            User-supplied fission Q value [eV].
            Will be read from the element if not given

        Returns
        -------
        nuc : openmc.deplete.Nuclide
            Instance of a nuclide

        """
        nuc = cls()
        nuc.name = get_text(element, "name")

        # Check for half-life
        half_life = get_text(element, "half_life")
        if half_life is not None:
            nuc.half_life = float(half_life)
            nuc.decay_energy = float(get_text(element, "decay_energy", 0.0))

        # Check for decay paths
        for decay_elem in element.iter('decay'):
            d_type = get_text(decay_elem, "type")
            target = get_text(decay_elem, "target")
            if target is not None and target.lower() == "nothing":
                target = None
            branching_ratio = float(get_text(decay_elem, "branching_ratio"))
            nuc.decay_modes.append(DecayTuple(d_type, target, branching_ratio))

        # Check for sources
        for src_elem in element.iter('source'):
            # Skip source elements with empty parameters
            parameters = src_elem.find('parameters')
            if parameters is not None and not (parameters.text or '').strip():
                continue

            particle = get_text(src_elem, "particle")
            distribution = Univariate.from_xml_element(src_elem)
            nuc.sources[particle] = distribution

        # Check for reaction paths
        for reaction_elem in element.iter('reaction'):
            r_type = get_text(reaction_elem, "type")

            # The LFS attribute of an <isomeric_branching> child selects the
            # reader. With 'pendf_lfs' it is the PENDF form: every entry
            # becomes its own product-qualified ReactionTuple and the element
            # Q/target are ignored beyond the Q fallback. Any other child is
            # the GENDF form: the reaction stays one tuple (below) and
            # Chain.from_xml loads the child into the chain dictionaries.
            iso_elem = reaction_elem.find('isomeric_branching')
            if iso_elem is not None and iso_elem.get('pendf_lfs') is not None:
                elem_Q = float(get_text(reaction_elem, "Q", 0.0))
                nuc.reactions.extend(
                    _unfold_isomeric_branching(r_type, iso_elem, elem_Q))
                continue

            branching_ratio = float(get_text(reaction_elem, "branching_ratio", 1.0))

            # Read the scalar Q as raw text so an absent attribute can be told
            # apart from an explicit "0.0". In the folded isomeric-branching
            # form a BRANCHED reaction carries neither ``target`` nor ``Q`` on
            # the <reaction> element -- both live on the <isomeric_branching>
            # child's first (slot-0) entry -- so fall back to that child to keep
            # the in-memory ReactionTuple's legacy fields populated. ``.target``
            # is the ground pathway as before (form_rxn_matrix's single-target
            # fallback, _build_isomeric_families_cache's ground). ``.Q`` is the
            # slot-0 PATHWAY Q, which since 48bf86e24 comes from the MF=10
            # QM/QI of that pathway's own level and so need NOT equal the old
            # top-level attribute (it differs for 124 JEFF-4.0 / 53 ENDF/B-8.1
            # reactions, by design -- the old value double-charged the level
            # energy for MT=4). Its only numeric consumer is the fission-gated
            # heating vector (helpers.py), which a decorated reaction never
            # reaches; everywhere else Q is merely copied.
            Q_text = get_text(reaction_elem, "Q")

            # Optional informational MF=10 LFS level; absent -> not MF=10-backed
            pendf_lfs = get_text(reaction_elem, "pendf_lfs")
            if pendf_lfs is not None:
                pendf_lfs = int(pendf_lfs)

            # If the type is not fission, get target and Q value, otherwise
            # just set null values
            if r_type != 'fission':
                target = get_text(reaction_elem, "target")
                if target is not None and target.lower() == "nothing":
                    target = None
                if target is None or Q_text is None:
                    iso_elem = reaction_elem.find('isomeric_branching')
                    if iso_elem is not None:
                        iso_targets = iso_elem.get('targets', '').split()
                        # Accept the GENDF-fork ``Q`` attribute and the
                        # PENDF-style ``q_values`` (forward-compat).
                        q_attr = iso_elem.get('Q')
                        if q_attr is None:
                            q_attr = iso_elem.get('q_values')
                        if target is None and iso_targets:
                            target = iso_targets[0]
                        if Q_text is None and q_attr:
                            Q_text = q_attr.split()[0]
                Q = float(Q_text) if Q_text is not None else 0.0
            else:
                Q = float(Q_text) if Q_text is not None else 0.0
                target = None
                if fission_q is not None:
                    Q = fission_q

            # Append reaction
            nuc.reactions.append(ReactionTuple(
                r_type, target, Q, branching_ratio, pendf_lfs))

        fpy_elem = element.find('neutron_fission_yields')
        if fpy_elem is not None:
            # Check for use of FPY from other nuclide
            parent = get_text(fpy_elem, "parent")
            if parent is not None:
                assert root is not None
                fpy_elem = root.find(
                    f'.//nuclide[@name="{parent}"]/neutron_fission_yields'
                )
                if fpy_elem is None:
                    raise ValueError(
                        "Fission product yields for {0} borrow from {1}, but {1} is"
                        " not present in the chain file or has no yields.".format(
                            nuc.name, parent
                        ))
                nuc._fpy = parent

            nuc.yield_data = FissionYieldDistribution.from_xml_element(fpy_elem)

        return nuc

    def to_xml_element(self):
        """Write nuclide to XML element.

        Returns
        -------
        elem : lxml.etree._Element
            XML element to write nuclide data to

        """
        elem = ET.Element('nuclide')
        elem.set('name', self.name)

        if self.half_life is not None:
            elem.set('half_life', str(self.half_life))
            elem.set('decay_modes', str(len(self.decay_modes)))
            elem.set('decay_energy', str(self.decay_energy))
            for mode_type, daughter, br in self.decay_modes:
                mode_elem = ET.SubElement(elem, 'decay')
                mode_elem.set('type', mode_type)
                if daughter:
                    mode_elem.set('target', daughter)
                mode_elem.set('branching_ratio', str(br))

        # Write decay sources
        if self.sources:
            for particle, source in self.sources.items():
                src_elem = source.to_xml_element('source')
                src_elem.set('particle', particle)
                elem.append(src_elem)

        elem.set('reactions', str(len(self.reactions)))

        # Refold isomeric pathway groups into the canonical type-only
        # <reaction> + <isomeric_branching> form. Folding demands complete,
        # unambiguous pathway data: a product-qualified member plus a target
        # and a DISTINCT known LFS on every member. Legacy chains can carry
        # duplicate per-level entries (same base type, several Q values, no
        # LFS) alongside the qualified pair -- those groups, and any group
        # with missing data, serialize stock so the round trip is lossless.
        grouped = defaultdict(list)
        for rx in self.reactions:
            grouped[_ISOMER_SUFFIX.sub('', rx.type)].append(rx)

        def _foldable(group):
            if not any(_ISOMER_SUFFIX.search(rx.type) for rx in group):
                return False
            if any(rx.target is None or rx.pendf_lfs is None for rx in group):
                return False
            lfs = [rx.pendf_lfs for rx in group]
            return len(set(lfs)) == len(lfs)

        foldable = {base for base, group in grouped.items()
                    if _foldable(group)}

        # Emit in original reaction order; a folded group appears once, at its
        # first member's position.
        emitted = set()
        for rx in self.reactions:
            base_type = _ISOMER_SUFFIX.sub('', rx.type)
            if base_type in foldable:
                if base_type in emitted:
                    continue
                emitted.add(base_type)
                ordered = sorted(grouped[base_type],
                                 key=lambda r: r.pendf_lfs)
                rx_elem = ET.SubElement(elem, 'reaction')
                rx_elem.set('type', base_type)
                iso_elem = ET.SubElement(rx_elem, 'isomeric_branching')
                iso_elem.set('targets',
                             ' '.join(r.target for r in ordered))
                iso_elem.set('pendf_lfs',
                             ' '.join(str(r.pendf_lfs) for r in ordered))
                iso_elem.set('Q',
                             ' '.join(str(r.Q) for r in ordered))
            else:
                rx_elem = ET.SubElement(elem, 'reaction')
                rx_elem.set('type', rx.type)
                rx_elem.set('Q', str(rx.Q))
                if rx.target is not None:
                    rx_elem.set('target', rx.target)
                if rx.branching_ratio != 1.0:
                    rx_elem.set('branching_ratio', str(rx.branching_ratio))
                if rx.pendf_lfs is not None:
                    rx_elem.set('pendf_lfs', str(rx.pendf_lfs))

        if self.yield_data:
            fpy_elem = ET.SubElement(elem, 'neutron_fission_yields')

            if hasattr(self, '_fpy'):
                # Check for link to other nuclide data
                fpy_elem.set('parent', self._fpy)
            else:
                energy_elem = ET.SubElement(fpy_elem, 'energies')
                energy_elem.text = ' '.join(str(E) for E in self.yield_energies)
                self.yield_data.to_xml_element(fpy_elem)

        return elem

    def validate(self, strict=True, quiet=False, tolerance=1e-4):
        """Search for possible inconsistencies

        The following checks are performed:

            1) for all non-fission reactions and decay modes,
               does the sum of branching ratios equal about one?
            2) for fission reactions, does the sum of fission yield
               fractions equal about two?

        Parameters
        ----------
        strict : bool, optional
            Raise exceptions at the first inconsistency if true.
            Otherwise mark a warning
        quiet : bool, optional
            Flag to suppress warnings and return immediately at
            the first inconsistency. Used only if
            ``strict`` does not evaluate to ``True``.
        tolerance : float, optional
            Absolute tolerance for comparisons. Used to compare computed
            value ``x`` to intended value ``y`` as::

                valid = (y - tolerance <= x <= y + tolerance)

        Returns
        -------
        valid : bool
            True if no inconsistencies were found

        Raises
        ------
        ValueError
            If ``strict`` evaluates to ``True`` and an inconistency was
            found

        See Also
        --------
        openmc.deplete.Chain.validate
        """

        msg_func = ("Nuclide {name} has {prop} that sum to {actual} "
                    "instead of {expected} +/- {tol:7.4e}").format
        valid = True

        # check decay modes
        if self.decay_modes:
            sum_br = sum(m.branching_ratio for m in self.decay_modes)
            stat = 1.0 - tolerance <= sum_br <= 1.0 + tolerance
            if not stat:
                msg = msg_func(
                    name=self.name, actual=sum_br, expected=1.0, tol=tolerance,
                    prop="decay mode branch ratios")
                if strict:
                    raise ValueError(msg)
                elif quiet:
                    return False
                warn(msg)
                valid = False

        if self.reactions:
            type_map = defaultdict(set)
            for reaction in self.reactions:
                type_map[reaction.type].add(reaction)
            for rxn_type, reactions in type_map.items():
                sum_rxn = sum(rx.branching_ratio for rx in reactions)
                stat = 1.0 - tolerance <= sum_rxn <= 1.0 + tolerance
                if stat:
                    continue
                msg = msg_func(
                    name=self.name, actual=sum_br, expected=1.0, tol=tolerance,
                    prop=f"{rxn_type} reaction branch ratios")
                if strict:
                    raise ValueError(msg)
                elif quiet:
                    return False
                warn(msg)
                valid = False

        if self.yield_data:
            for energy, fission_yield in self.yield_data.items():
                sum_yield = fission_yield.yields.sum()
                stat = 2.0 - tolerance <= sum_yield <= 2.0 + tolerance
                if stat:
                    continue
                msg = msg_func(
                    name=self.name, actual=sum_yield,
                    expected=2.0, tol=tolerance,
                    prop=f"fission yields (E = {energy:7.4e} eV)")
                if strict:
                    raise ValueError(msg)
                elif quiet:
                    return False
                warn(msg)
                valid = False

        return valid


class FissionYieldDistribution(Mapping):
    """Energy-dependent fission product yields for a single nuclide

    Can be used as a dictionary mapping energies and products to fission
    yields::

        >>> fydist = FissionYieldDistribution(
        ...     {0.0253: {"Xe135": 0.021}})
        >>> fydist[0.0253]["Xe135"]
        0.021

    Parameters
    ----------
    fission_yields : dict
        Dictionary of energies and fission product yields for that energy.
        Expected to be of the form ``{float: {str: float}}``. The first
        float is the energy, typically in eV, that represents this
        distribution. The underlying dictionary maps fission products
        to their respective yields.

    Attributes
    ----------
    energies : tuple
        Energies for which fission yields exist. Sorted by
        increasing energy
    products : tuple
        Fission products produced at all energies. Sorted by name.
    yield_matrix : numpy.ndarray
        Array ``(n_energy, n_products)`` where
        ``yield_matrix[g, j]`` is the fission yield of product
        ``j`` for energy group ``g``.

    See Also
    --------
    * :meth:`from_xml_element` - Construction methods
    * :class:`FissionYield` - Class used for storing yields at a given energy
    """

    def __init__(self, fission_yields):
        # mapping {energy: {product: value}}
        energies = sorted(fission_yields)

        # Get a consistent set of products to produce a matrix of yields
        shared_prod = set.union(*(set(x) for x in fission_yields.values()))
        ordered_prod = sorted(shared_prod)

        yield_matrix = np.empty((len(energies), len(shared_prod)))

        for g_index, energy in enumerate(energies):
            prod_map = fission_yields[energy]
            for prod_ix, product in enumerate(ordered_prod):
                yield_matrix[g_index, prod_ix] = prod_map.get(product, 0.0)
        self.energies = tuple(energies)
        self.products = tuple(ordered_prod)
        self.yield_matrix = yield_matrix

    def __len__(self):
        return len(self.energies)

    def __getitem__(self, energy):
        if energy not in self.energies:
            raise KeyError(energy)
        return FissionYield(
            self.products, self.yield_matrix[self.energies.index(energy)])

    def __iter__(self):
        return iter(self.energies)

    def __repr__(self):
        return "<{} with {} products at {} energies>".format(
            self.__class__.__name__, self.yield_matrix.shape[1],
            len(self.energies))

    @classmethod
    def from_xml_element(cls, element):
        """Construct a distribution from a depletion chain xml file

        Parameters
        ----------
        element : lxml.etree._Element
            XML element to pull fission yield data from

        Returns
        -------
        FissionYieldDistribution
        """
        all_yields = {}
        for yield_elem in element.iter("fission_yields"):
            energy = float(get_text(yield_elem, "energy"))
            products = get_elem_list(yield_elem, "products", str) or []
            yields = get_elem_list(yield_elem, "data", float) or []
            # Get a map of products to their corresponding yield
            all_yields[energy] = dict(zip(products, yields))

        return cls(all_yields)

    def to_xml_element(self, root):
        """Write fission yield data to an xml element

        Parameters
        ----------
        root : lxml.etree._Element
            Element to write distribution data to
        """
        for energy, yield_obj in self.items():
            yield_element = ET.SubElement(root, "fission_yields")
            yield_element.set("energy", str(energy))
            product_elem = ET.SubElement(yield_element, "products")
            product_elem.text = " ".join(map(str, yield_obj.products))
            data_elem = ET.SubElement(yield_element, "data")
            data_elem.text = " ".join(map(str, yield_obj.yields))

    def restrict_products(self, possible_products):
        """Return a new distribution with select products

        .. versionadded:: 0.12

        Parameters
        ----------
        possible_products : iterable of str
            Candidate pool of fission products. Existing products
            not contained here will not exist in the new instance

        Returns
        -------
        FissionYieldDistribution or None
            A value of None indicates no values in
            ``possible_products`` exist in :attr:`products`

        """

        overlap = set(self.products).intersection(possible_products)
        if not overlap:
            return None

        products = sorted(overlap)
        indices = np.searchsorted(self.products, products)

        # coerce back to dictionary to pass back to __init__
        new_yields = {}
        for ene, yields in zip(self.energies, self.yield_matrix.copy()):
            new_yields[ene] = dict(zip(products, yields[indices]))

        return type(self)(new_yields)


class FissionYield(Mapping):
    """Mapping for fission yields of a parent at a specific energy

    Separated to support nested dictionary-like behavior for
    :class:`FissionYieldDistribution`, and allowing math operations
    on a single vector of yields. Can in turn be used like a
    dictionary to fetch fission yields.
    Supports multiplication of a scalar to scale the fission
    yields and addition of another set of yields.

    Does not support resizing / inserting new products that do
    not exist.

    Parameters
    ----------
    products : tuple of str
        Sorted products for this specific distribution
    yields : numpy.ndarray
        Fission product yields for each product in ``products``

    Attributes
    ----------
    products : tuple of str
        Products for this specific distribution
    yields : numpy.ndarray
        Fission product yields for each product in ``products``

    Examples
    --------
    >>> import numpy
    >>> fy_vector = FissionYield(
    ...     ("I129", "Sm149", "Xe135"),
    ...     numpy.array((0.001, 0.0003, 0.002)))
    >>> fy_vector["Xe135"]
    0.002
    >>> new = FissionYield(fy_vector.products, fy_vector.yields.copy())
    >>> fy_vector *= 2
    >>> fy_vector["Xe135"]
    0.004
    >>> new["Xe135"]
    0.002
    >>> (new + fy_vector)["Sm149"]
    0.0009
    >>> dict(new) == {"Xe135": 0.002, "I129": 0.001, "Sm149": 0.0003}
    True
    """

    def __init__(self, products, yields):
        self.products = products
        self.yields = yields

    def __contains__(self, product):
        ix = bisect.bisect_left(self.products, product)
        return ix != len(self.products) and self.products[ix] == product

    def __getitem__(self, product):
        ix = bisect.bisect_left(self.products, product)
        if ix == len(self.products) or self.products[ix] != product:
            raise KeyError(product)
        return self.yields[ix]

    def __len__(self):
        return len(self.products)

    def __iter__(self):
        return iter(self.products)

    def items(self):
        """Return pairs of product, yield"""
        return zip(self.products, self.yields)

    def __add__(self, other):
        """Add one set of fission yields to this set, return new yields"""
        if not isinstance(other, FissionYield):
            return NotImplemented
        new = FissionYield(self.products, self.yields.copy())
        new += other
        return new

    def __iadd__(self, other):
        """Increment value from other fission yield"""
        if not isinstance(other, FissionYield):
            return NotImplemented
        self.yields += other.yields
        return self

    def __radd__(self, other):
        return self + other

    def __imul__(self, scalar):
        """Scale these fission yields by a real scalar"""
        if not isinstance(scalar, Real):
            return NotImplemented
        self.yields *= scalar
        return self

    def __mul__(self, scalar):
        """Return a new set of yields scaled by a real scalar"""
        if not isinstance(scalar, Real):
            return NotImplemented
        new = FissionYield(self.products, self.yields.copy())
        new *= scalar
        return new

    def __rmul__(self, scalar):
        return self * scalar

    def __repr__(self):
        return f"<{self.__class__.__name__} containing {len(self)} products and yields>"

    def __deepcopy__(self, memo):
        result = FissionYield(self.products, self.yields.copy())
        memo[id(self)] = result
        return result

    # Avoid greedy numpy operations like np.float64 * fission_yield
    # converting this to an array on the fly. Force __rmul__ and
    # __radd__. See issue #1492
    __array_ufunc__ = None
