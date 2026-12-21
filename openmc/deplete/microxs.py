"""MicroXS module

A class for storing microscopic cross section data that can be used with the
IndependentOperator class for depletion.
"""

from __future__ import annotations
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Union, TypeAlias, Self

import h5py
import pandas as pd
import numpy as np

from openmc.checkvalue import check_type, check_value, check_iterable_type, PathLike
from openmc import StatePoint
from openmc.mgxs import GROUP_STRUCTURES
from openmc.data import REACTION_MT
import openmc
from .chain import Chain, REACTIONS, _get_chain
from .coupled_operator import _find_cross_sections, _get_nuclides_with_data
from ..utility_funcs import h5py_file_or_group
import openmc.lib
from openmc.mpi import comm
from .gendf import GENDFLibrary, _PythonGENDFLibrary, _CppGENDFLibrary

# Build tuple of valid GENDF backend types for isinstance checks
_GENDF_TYPES = (_PythonGENDFLibrary,)
if _CppGENDFLibrary is not None:
    _GENDF_TYPES = (_PythonGENDFLibrary, _CppGENDFLibrary)

_valid_rxns = list(REACTIONS)
_valid_rxns.append('fission')
_valid_rxns.append('damage-energy')


# TODO: Replace with type statement when support is Python 3.12+
DomainTypes: TypeAlias = Union[
    Sequence[openmc.Material],
    Sequence[openmc.Cell],
    Sequence[openmc.Universe],
    openmc.MeshBase,
    openmc.Filter,
    Sequence[openmc.Filter]
]


class Flux(np.ndarray):
    """Multigroup flux array carrying its energy-group boundaries.

    A thin :class:`numpy.ndarray` subclass returned by
    :func:`get_microxs_and_flux`. It behaves exactly like a 1D flux array
    (indexing, arithmetic, ``.sum()``, ...) while also transporting the energy
    group boundaries in the :attr:`energy_bounds` attribute so downstream
    isomeric-branching logic can recover the group structure. Because it *is*
    an ndarray, code that previously expected a plain array keeps working.

    .. versionadded:: 0.15.4

    Parameters
    ----------
    input_array : array_like
        Flux values in each energy group in [n-cm/src].
    energy_bounds : iterable of float, optional
        Energy group boundaries in [eV]; length ``len(input_array) + 1``.

    Attributes
    ----------
    energy_bounds : numpy.ndarray or None
        Energy group boundaries in [eV], or ``None`` if not provided.

    """

    def __new__(cls, input_array, energy_bounds=None):
        obj = np.asarray(input_array).view(cls)
        obj.energy_bounds = (None if energy_bounds is None
                             else np.asarray(energy_bounds))
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        # Only carry the group boundaries when the array length still matches
        # the group structure (len(bounds) == len(self) + 1). Views/ufuncs that
        # preserve shape (e.g. flux * 2.0) keep them; slices and reductions that
        # change the length would leave stale bounds, so drop them.
        bounds = getattr(obj, 'energy_bounds', None)
        if (bounds is not None and self.ndim == 1
                and len(bounds) == self.shape[0] + 1):
            self.energy_bounds = bounds
        else:
            self.energy_bounds = None

    def __reduce__(self):
        # Append energy_bounds to ndarray's pickle state
        reconstruct, args, state = super().__reduce__()
        return reconstruct, args, state + (self.energy_bounds,)

    def __setstate__(self, state):
        self.energy_bounds = state[-1]
        super().__setstate__(state[:-1])


def get_microxs_and_flux(
    model: openmc.Model,
    domains: DomainTypes,
    nuclides: Sequence[str] | None = None,
    reactions: Sequence[str] | None = None,
    energies: Sequence[float] | str | None = None,
    reaction_rate_mode: str = 'direct',
    chain_file: PathLike | Chain | None = None,
    path_statepoint: PathLike | None = None,
    path_input: PathLike | None = None,
    run_kwargs=None,
    gendf_library: PathLike | 'openmc.deplete.gendf.GENDFLibrary' | None = None,
    reaction_rate_opts: dict | None = None,
    include_model_tallies: bool = False,
    gendf_mt4_fallback: bool = False,
    one_group_rr: bool = False,
) -> tuple[list[Flux], list[MicroXS]]:
    """Generate microscopic cross sections and fluxes for multiple domains.

    This function runs a neutron transport solve to obtain the flux and reaction
    rates in the specified domains and computes multigroup microscopic cross
    sections that can be used in depletion calculations with the
    :class:`~openmc.deplete.IndependentOperator` class.

    .. versionadded:: 0.14.0

    .. versionchanged:: 0.15.3
        Added `reaction_rate_mode`, `path_statepoint`, `path_input` arguments.

    .. versionchanged:: 0.16.0
        Added the `include_model_tallies` argument.

    Parameters
    ----------
    model : openmc.Model
        OpenMC model object. Must contain geometry, materials, and settings.
    domains : list of openmc.Material or openmc.Cell or openmc.Universe, or openmc.MeshBase, or openmc.Filter, or list of openmc.Filter
        Domains in which to tally reaction rates, or a spatial tally filter.
        A list of filters can be provided to create one set of tallies per
        filter (e.g., one :class:`~openmc.MeshMaterialFilter` per mesh) that
        are all evaluated in a single transport solve. Results are
        concatenated across all filters in order.
    nuclides : list of str
        Nuclides to get cross sections for. If not specified, all burnable
        nuclides from the depletion chain file are used.
    reactions : list of str
        Reactions to get cross sections for. If not specified, all neutron
        reactions listed in the depletion chain file are used.
    energies : iterable of float or str, optional
        Energy group boundaries in [eV] or the name of the group structure.
        If left as None, energies default to [0.0, 100e6] and no energy
        filter is applied to the flux tally — unless ``gendf_library`` is
        provided (see below).
        When `reaction_rate_mode` is "direct", these boundaries define the output
        flux and microscopic cross section energy group structure (one group
        for the cross sections with `one_group_rr`). When
        `reaction_rate_mode` is "flux", these boundaries define the multigroup
        flux tally used to collapse continuous-energy cross sections; returned
        microscopic cross sections are one-group.
    reaction_rate_mode : {"direct", "flux"}, optional
        The "direct" method tallies reaction rates directly (per energy
        group). The "flux" method tallies a multigroup flux spectrum and then
        collapses reaction rates after a transport solve. When
        `reaction_rate_opts` is provided with `reaction_rate_mode='flux'`, the
        specified nuclide/reaction pairs are tallied directly and those values
        override the flux-collapsed values. See `one_group_rr` to tally
        direct reaction rates over one energy bin.
    chain_file : PathLike or Chain, optional
        Path to the depletion chain XML file or an instance of
        openmc.deplete.Chain. Used to determine cross sections for materials not
        present in the inital composition. Defaults to
        ``openmc.config['chain_file']``.
    path_statepoint : path-like, optional
        Path to write the statepoint file from the neutron transport solve to.
        By default, The statepoint file is written to a temporary directory and
        is not kept.
    path_input : path-like, optional
        Path to write the model XML file from the neutron transport solve to.
        By default, the model XML file is written to a temporary directory and
        not kept.
    run_kwargs : dict, optional
        Keyword arguments passed to :meth:`openmc.Model.run`
    reaction_rate_opts : dict, optional
        When `reaction_rate_mode="flux"`, allows selecting a subset of
        nuclide/reaction pairs to be computed via direct reaction-rate tallies
        over one energy bin spanning the full `energies` range. Supported keys:
        "nuclides", "reactions". If "reactions" are specified without
        "nuclides", all selected nuclides are used.
    include_model_tallies : bool, optional
        Whether to include tallies already assigned to ``model`` in the
        transport solve. The original tally collection is restored after the
        solve, including if an exception is raised. Defaults to False.
    gendf_library : path-like or GENDFLibrary, optional
        GENDF library instance or path to GENDF library directory. When
        provided and ``energies`` is None, the energy group structure is
        automatically set from the library's energy bounds.

        .. versionadded:: 0.15.4
    gendf_mt4_fallback : bool, optional
        If True, fill the (n,n') cross section from GENDF MT=4 data. CE HDF5
        libraries typically lack the lumped MT=4 reaction, so (n,n') cross
        sections are otherwise silently zero. Applied only to nuclides
        present in both the CE library and the GENDF library. Requires
        ``gendf_library``; the energy group structure must match the GENDF
        library's.

        .. versionadded:: 0.15.4
    one_group_rr : bool, optional
        If True, direct reaction rates are tallied over one energy bin
        spanning `energies` while the flux tally keeps the group structure,
        so the returned fluxes carry the spectrum (isomeric branching, GENDF
        MT=4 fallback) and the MicroXS are one-group. Only affects
        `reaction_rate_mode='direct'`; flux mode always tallies one-group
        reaction rates.

        .. versionadded:: 0.15.4

    Returns
    -------
    list of openmc.deplete.Flux
        Flux in each group in [n-cm/src] for each domain. Each :class:`Flux`
        is a :class:`numpy.ndarray` subclass that also carries the energy group
        boundaries in its ``energy_bounds`` attribute (backward compatible with
        plain-array expectations).
    list of MicroXS
        Cross section data in [b] for each domain

    See Also
    --------
    openmc.deplete.IndependentOperator

    """
    check_value('reaction_rate_mode', reaction_rate_mode, {'direct', 'flux'})
    if gendf_mt4_fallback and gendf_library is None:
        raise ValueError(
            "gendf_mt4_fallback requires the gendf_library argument.")

    # Save any original tallies on the model
    original_tallies = list(model.tallies)

    # Auto-detect energy structure from GENDF library
    if gendf_library is not None:
        if isinstance(gendf_library, (str, Path)):
            gendf_library = GENDFLibrary(gendf_library)
        elif not isinstance(gendf_library, _GENDF_TYPES):
            raise TypeError(
                f"gendf_library must be a path or GENDFLibrary instance, "
                f"not {type(gendf_library)}")
        if energies is None:
            energies = gendf_library.energy_bounds

    # Set up the reaction rate and flux tallies. When energies are omitted, no
    # energy filter is needed for the transport calculation. A one-group energy
    # range is still needed later if flux collapse is requested.
    collapse_energies = energies
    if energies is None:
        energy_filter = None
        collapse_energies = [0.0, 100.0e6]
    elif isinstance(energies, str):
        energy_filter = openmc.EnergyFilter.from_group_structure(energies)
    else:
        energy_filter = openmc.EnergyFilter(energies)

    if gendf_mt4_fallback:
        bounds = np.asarray(gendf_library.energy_bounds)
        if (len(energy_filter.values) != len(bounds)
                or not np.allclose(energy_filter.values, bounds)):
            raise ValueError(
                "gendf_mt4_fallback requires the energy group structure to "
                f"match the GENDF library ('{gendf_library.energy_structure}')."
                " Omit the energies argument to use it automatically.")

    # Determine what reactions and nuclides are available in chain
    chain = _get_chain(chain_file)
    if reactions is None:
        reactions = chain.reactions
    nuclides_with_data = None
    if not nuclides or gendf_mt4_fallback:
        cross_sections = _find_cross_sections(model)
        nuclides_with_data = _get_nuclides_with_data(cross_sections)
    if not nuclides:
        nuclides = [nuc.name for nuc in chain.nuclides
                    if nuc.name in nuclides_with_data]

    # Build list of domain filters
    if isinstance(domains, openmc.Filter):
        domain_filters = [domains]
    elif isinstance(domains, openmc.MeshBase):
        domain_filters = [openmc.MeshFilter(domains)]
    elif isinstance(domains, Sequence) and len(domains) > 0 and \
            isinstance(domains[0], openmc.Filter):
        domain_filters = list(domains)
    elif isinstance(domains[0], openmc.Material):
        domain_filters = [openmc.MaterialFilter(domains)]
    elif isinstance(domains[0], openmc.Cell):
        domain_filters = [openmc.CellFilter(domains)]
    elif isinstance(domains[0], openmc.Universe):
        domain_filters = [openmc.UniverseFilter(domains)]
    else:
        raise ValueError(f"Unsupported domain type: {type(domains[0])}")

    # Prepare reaction-rate nuclides/reactions
    rr_nuclides: list[str] = []
    rr_reactions: list[str] = []
    if reaction_rate_mode == 'direct':
        rr_nuclides = list(nuclides)
        rr_reactions = list(reactions)
    elif reaction_rate_mode == 'flux' and reaction_rate_opts:
        opts = reaction_rate_opts or {}
        rr_reactions = list(opts.get('reactions', []))
        if rr_reactions:
            rr_nuclides = list(opts.get('nuclides', nuclides))
        else:
            rr_nuclides = list(opts.get('nuclides', []))
        # Keep only requested pairs within overall sets
        if rr_nuclides:
            rr_nuclides = [n for n in rr_nuclides if n in set(nuclides)]
        if rr_reactions:
            rr_reactions = [r for r in rr_reactions if r in set(reactions)]

    # Use a 1-group energy filter for RR in flux mode, or in direct mode when
    # one_group_rr is set; the flux tally keeps the group structure
    has_rr = bool(rr_nuclides and rr_reactions)
    rr_one_group = (has_rr and energy_filter is not None and
                    (reaction_rate_mode == 'flux' or one_group_rr))
    if rr_one_group:
        rr_energy_filter = openmc.EnergyFilter(
            [energy_filter.values[0], energy_filter.values[-1]])
    else:
        rr_energy_filter = energy_filter

    # Create one flux tally (and optionally one RR tally) per domain filter.
    flux_tallies = []
    rr_tallies = []
    model.tallies = original_tallies if include_model_tallies else []
    for i, domain_filter in enumerate(domain_filters):
        flux_tally = openmc.Tally(name=f'MicroXS flux {i}')
        flux_tally.filters = [domain_filter]
        if energy_filter is not None:
            flux_tally.filters.append(energy_filter)
        flux_tally.scores = ['flux']
        model.tallies.append(flux_tally)
        flux_tallies.append(flux_tally)

        if has_rr:
            rr_tally = openmc.Tally(name=f'MicroXS RR {i}')
            rr_tally.filters = [domain_filter]
            if rr_energy_filter is not None:
                rr_tally.filters.append(rr_energy_filter)
            rr_tally.nuclides = rr_nuclides
            rr_tally.multiply_density = False
            rr_tally.scores = rr_reactions
            model.tallies.append(rr_tally)
            rr_tallies.append(rr_tally)

    if openmc.lib.is_initialized:
        openmc.lib.finalize()

        if comm.rank == 0:
            model.export_to_model_xml()
        comm.barrier()
        # Reinitialize with tallies
        output = run_kwargs.get('output', True) if run_kwargs else True
        openmc.lib.init(intracomm=comm, output=output)

    with TemporaryDirectory() as temp_dir:
        # Indicate to run in temporary directory unless being executed through
        # openmc.lib, in which case we don't need to specify the cwd
        run_kwargs = dict(run_kwargs) if run_kwargs else {}
        if not openmc.lib.is_initialized:
            run_kwargs.setdefault('cwd', temp_dir)

        # Run transport simulation and synchronize
        statepoint_path = model.run(**run_kwargs)
        comm.barrier()

        if comm.rank == 0:
            # Move the statepoint file if it is being saved to a specific path
            if path_statepoint is not None:
                shutil.move(statepoint_path, path_statepoint)
                statepoint_path = path_statepoint

            # Export the model to path_input if provided
            if path_input is not None:
                model.export_to_model_xml(path_input)

        # Broadcast updated statepoint path to all ranks
        statepoint_path = comm.bcast(statepoint_path)

        # Read in tally results (on all ranks)
        with StatePoint(statepoint_path) as sp:
            for i in range(len(flux_tallies)):
                flux_tallies[i] = sp.tallies[flux_tallies[i].id]
                flux_tallies[i]._read_results()
                if rr_tallies:
                    rr_tallies[i] = sp.tallies[rr_tallies[i].id]
                    rr_tallies[i]._read_results()

    # Concatenate results across all domain filters
    fluxes = []
    all_flux_arrays = []
    for flux_tally in flux_tallies:
        # Get flux values and make energy groups last dimension
        flux = flux_tally.get_reshaped_data()
        if energy_filter is None:
            flux = flux[..., np.newaxis]  # (domains, 1, 1, groups)
        else:
            # (domains, groups, 1, 1) -> (domains, 1, 1, groups)
            flux = np.moveaxis(flux, 1, -1)
        all_flux_arrays.append(flux)
        fluxes.extend(flux.squeeze((1, 2)))

    # If we built reaction-rate tallies, compute microscopic cross sections
    if rr_tallies:
        direct_micros = []
        for flux_arr, rr_tally in zip(all_flux_arrays, rr_tallies):
            flux = flux_arr
            # Get reaction rates and make energy groups last dimension
            reaction_rates = rr_tally.get_reshaped_data()
            if rr_energy_filter is None:
                # (domains, nuclides, reactions) ->
                # (domains, nuclides, reactions, groups)
                reaction_rates = reaction_rates[..., np.newaxis]
            else:
                # (domains, groups, nuclides, reactions) ->
                # (domains, nuclides, reactions, groups)
                reaction_rates = np.moveaxis(reaction_rates, 1, -1)

            # If RR is 1-group, sum flux over groups
            if rr_one_group:
                flux = flux.sum(axis=-1, keepdims=True)

            xs = np.zeros_like(reaction_rates)
            d, _, _, g = np.nonzero(flux)
            xs[d, ..., g] = reaction_rates[d, ..., g] / flux[d, :, :, g]
            direct_micros.extend(
                MicroXS(xs_i, rr_nuclides, rr_reactions) for xs_i in xs)

    if reaction_rate_mode == 'flux':
        # Compute flux-collapsed microscopic XS
        flux_micros = [MicroXS.from_multigroup_flux(
            energies=collapse_energies,
            multigroup_flux=flux_i,
            chain_file=chain_file,
            nuclides=nuclides,
            reactions=reactions
        ) for flux_i in fluxes]

    # Decide which micros to use and merge if needed
    if reaction_rate_mode == 'flux' and rr_tallies:
        micros = [m1.merge(m2) for m1, m2 in zip(flux_micros, direct_micros)]
    elif rr_tallies:
        micros = direct_micros
    else:
        micros = flux_micros

    # Substitute GENDF MT=4 for the silently-zero CE (n,n') column
    if gendf_mt4_fallback:
        from .gendf.collapse import _apply_gendf_mt4_fallback
        _apply_gendf_mt4_fallback(micros, fluxes, gendf_library,
                                  nuclides_with_data)

    # Reset tallies
    model.tallies = original_tallies

    # Return Flux arrays carrying the energy grid for isomeric branching
    if energy_filter is not None:
        fluxes = [Flux(f, energy_bounds=energy_filter.values) for f in fluxes]
    else:
        fluxes = [Flux(f) for f in fluxes]


    return fluxes, micros


# Number of fluxes collapsed per GEMM; bounds working memory to the dense
# scatter buffer of ``chunk * n_nuclides * n_reactions`` floats regardless of
# the total flux count.
_COLLAPSE_CHUNK_SIZE = 1024


def _normalize_flux_batch(
    fluxes: Sequence[np.ndarray],
    start: int,
    n_groups: int,
) -> np.ndarray:
    """Stack, validate and row-normalize one batch of multigroup fluxes.

    The shape / finite / non-negative guards and the sum-to-1 normalization,
    factored out so the streaming GENDF collapse normalizes its flux batch
    exactly the same way -- same error messages, same *global* flux index in
    them.

    Parameters
    ----------
    fluxes : sequence of numpy.ndarray
        The batch itself (already sliced out of the full flux list).
    start : int
        Index of ``fluxes[0]`` in the full flux list, so a validation error
        names the offending flux by its global index.
    n_groups : int
        Expected number of groups per flux.

    Returns
    -------
    numpy.ndarray
        ``(n_batch, n_groups)`` array whose rows sum to 1; an all-zero flux is
        left all-zero (divided by 1, hence no NaN).
    """
    phi = np.asarray(fluxes, dtype=float)
    if phi.ndim != 2 or phi.shape[1] != n_groups:
        raise ValueError(f'Each multigroup flux must have length {n_groups}')

    # Vectorized equivalents of the per-flux finite / non-negative checks,
    # reporting the first offending flux in iteration order. As in the
    # per-flux path, the finite check takes precedence for a flux that
    # fails both.
    not_finite = ~np.isfinite(phi).all(axis=1)
    negative = (phi < 0).any(axis=1)
    bad = not_finite | negative
    if bad.any():
        local = int(np.argmax(bad))
        index = start + local
        if not_finite[local]:
            raise ValueError(
                f'Multigroup flux {index} contains non-finite values')
        raise ValueError(
            f'Multigroup flux {index} contains negative values')

    # Row-normalize to sum 1; zero-sum rows (all zeros) divide by 1 and
    # stay all-zero instead of producing NaN.
    flux_sum = phi.sum(axis=1)
    return phi / np.where(flux_sum > 0, flux_sum, 1.0)[:, np.newaxis]


@dataclass
class _SparseXSTable:
    """Sparse storage of GENDF cross-sections for vectorized flux collapse.

    Stores only non-zero (nuclide, reaction) pairs. xs_matrix has shape
    (nnz, n_groups); nuc_indices and rxn_indices map rows to positions
    in the dense (n_nuclides, n_reactions) result.
    """
    nuclides: list[str]
    reactions: list[str]
    xs_matrix: np.ndarray
    nuc_indices: np.ndarray
    rxn_indices: np.ndarray

    def collapse(self, flux: np.ndarray) -> np.ndarray:
        """Collapse group XS against the supplied group weights.

        Pass a normalized flux (sum=1) to get one-group cross sections, or the
        raw group flux to get reaction rates (sigma_g * phi_g summed).
        """
        collapsed_sparse = self.xs_matrix @ flux
        result = np.zeros((len(self.nuclides), len(self.reactions)))
        result[self.nuc_indices, self.rxn_indices] = collapsed_sparse
        return result


def _stage_gendf_rows(gendf_library, nuclides, reactions, mts, emit) -> None:
    """Read the GENDF group XS rows one nuclide at a time, handing each to ``emit``.

    Rows are read once per call; the caller decides whether to keep them (the
    sparse table) or contract them against the flux and drop them (the
    streaming collapse).

    Parameters
    ----------
    gendf_library : _PythonGENDFLibrary or _CppGENDFLibrary
        GENDF library instance
    nuclides : list of str
        Nuclide names to include
    reactions : list of str
        Reaction names (parallel to mts)
    mts : list of int
        MT numbers corresponding to reactions
    emit : callable
        Called as ``emit(nuc_idx, rxn_idx, xs_arr)`` for every group XS row
        found, in nuclide-then-MT order.
    """
    if len(reactions) != len(mts):
        raise ValueError(
            f"reactions ({len(reactions)}) and mts ({len(mts)}) "
            f"must have same length")

    # Each MT maps to exactly one table column; duplicate MTs would collapse
    # in mt_to_rxn_idx and silently zero one reaction's column. Fail loudly.
    if len(set(mts)) != len(mts):
        seen = {}
        dups = []
        for name, mt in zip(reactions, mts):
            if mt in seen:
                dups.append(f"'{seen[mt]}' and '{name}' (MT={mt})")
            else:
                seen[mt] = name
        raise ValueError(
            "Duplicate reaction MT numbers requested for the GENDF sparse "
            "table; each MT maps to a single column: " + "; ".join(dups))

    mt_to_rxn_idx = {mt: i for i, mt in enumerate(mts)}

    for nuc_idx, nuc in enumerate(nuclides):
        all_xs = gendf_library.get_all_xs(nuc, mts=mts)
        for mt, xs_arr in all_xs.items():
            if mt not in mt_to_rxn_idx:
                continue
            emit(nuc_idx, mt_to_rxn_idx[mt], xs_arr)


def _build_sparse_xs_table(
    gendf_library,
    nuclides: list[str],
    reactions: list[str],
    mts: list[int]
) -> _SparseXSTable:
    """Build a sparse XS table from a GENDF library.

    Parameters
    ----------
    gendf_library : _PythonGENDFLibrary or _CppGENDFLibrary
        GENDF library instance
    nuclides : list of str
        Nuclide names to include
    reactions : list of str
        Reaction names (parallel to mts)
    mts : list of int
        MT numbers corresponding to reactions

    Returns
    -------
    _SparseXSTable
        Sparse table ready for vectorized collapse
    """
    rows = []
    nuc_idx_list = []
    rxn_idx_list = []

    def emit(nuc_idx, rxn_idx, xs_arr):
        rows.append(xs_arr)
        nuc_idx_list.append(nuc_idx)
        rxn_idx_list.append(rxn_idx)

    _stage_gendf_rows(gendf_library, nuclides, reactions, mts, emit)

    if rows:
        xs_matrix = np.vstack(rows)
    else:
        xs_matrix = np.empty((0, gendf_library.n_groups))

    return _SparseXSTable(
        nuclides=nuclides,
        reactions=reactions,
        xs_matrix=xs_matrix,
        nuc_indices=np.array(nuc_idx_list, dtype=np.int32),
        rxn_indices=np.array(rxn_idx_list, dtype=np.int32),
    )


# Group XS rows accumulated before each GEMM against the flux batch.
_DEFAULT_BLOCK_ROWS = 256


def _collapse_gendf_streaming(
    gendf_library,
    nuclides: list[str],
    reactions: list[str],
    mts: list[int],
    phi: np.ndarray,
    block_rows: int = _DEFAULT_BLOCK_ROWS,
    scaler=None,
) -> np.ndarray:
    """Collapse GENDF group XS against a batch of fluxes without a table.

    Rows are staged ``block_rows`` at a time, contracted against the whole
    flux batch with one GEMM, scattered into the dense result and dropped, so
    the ``(nnz, n_groups)`` matrix and its ``vstack`` copy are never
    materialized. Peak working memory is ``block_rows * n_groups`` floats
    (2.2 MB at 1102 groups), independent of the number of non-zero rows.

    The arithmetic is that of :meth:`_SparseXSTable.collapse` -- the same rows
    and the same dot products, only grouped ``block_rows`` at a time. Each
    (nuclide, MT) row appears once, so the scatter into the result never
    collides. Values are not bit-identical to the table path: BLAS accumulates
    a row block in a different order than it accumulates the whole matrix, so
    the two agree only to a few ULP (~1e-15 relative), for a single flux as
    much as for a batch, unless every row fits in one block.

    Parameters
    ----------
    gendf_library : _PythonGENDFLibrary or _CppGENDFLibrary
        GENDF library instance
    nuclides : list of str
        Nuclide names to include
    reactions : list of str
        Reaction names (parallel to mts)
    mts : list of int
        MT numbers corresponding to reactions
    phi : numpy.ndarray
        ``(n_flux, n_groups)`` array of group weights, taken as given:
        normalized rows give one-group cross sections, raw group fluxes give
        reaction rates. No validation is applied here -- callers normalize
        with :func:`_normalize_flux_batch` or pass a raw tally flux.
    block_rows : int, optional
        Number of group XS rows accumulated per GEMM.
    scaler : openmc.deplete.gendf.calendf._CalendfRowScaler, optional
        Per-row correction applied before buffering, as
        ``scaler.scale(nuclide, reaction, row)`` on a private copy of each
        row (the library's own arrays are never modified). ``None`` (default)
        buffers the rows unchanged, with no copy.

    Returns
    -------
    numpy.ndarray
        ``(n_flux, n_nuclides, n_reactions)`` collapsed values
    """
    phi = np.asarray(phi, dtype=float)
    if phi.ndim != 2:
        raise ValueError('phi must be a 2D (n_flux, n_groups) array')
    if block_rows < 1:
        raise ValueError('block_rows must be at least 1')

    result = np.zeros((phi.shape[0], len(nuclides), len(reactions)))

    block = []
    block_keys = []

    def flush():
        if not block:
            return
        values = phi @ np.vstack(block).T
        for j, (i, r) in enumerate(block_keys):
            result[:, i, r] = values[:, j]
        block.clear()
        block_keys.clear()

    def emit(nuc_idx, rxn_idx, xs_arr):
        if scaler is None:
            block.append(np.asarray(xs_arr, dtype=float))
        else:
            # Scale a private copy: the library may still own xs_arr (the
            # Python backend caches parsed materials).
            row = np.array(xs_arr, dtype=float)
            scaler.scale(nuclides[nuc_idx], reactions[rxn_idx], row)
            block.append(row)
        block_keys.append((nuc_idx, rxn_idx))
        if len(block) >= block_rows:
            flush()

    _stage_gendf_rows(gendf_library, nuclides, reactions, mts, emit)
    flush()

    return result


class MicroXS:
    """Microscopic cross section data for use in transport-independent depletion.

    .. versionadded:: 0.13.1

    .. versionchanged:: 0.14.0
        Class was heavily refactored and no longer subclasses pandas.DataFrame.

    Parameters
    ----------
    data : numpy.ndarray of floats
        3D array containing microscopic cross section values for each
        nuclide, reaction, and energy group. Cross section values are assumed to
        be in [b], and indexed by [nuclide, reaction, energy group]
    nuclides : list of str
        List of nuclide symbols for that have data for at least one
        reaction.
    reactions : list of str
        List of reactions. All reactions must match those in
        :data:`openmc.deplete.chain.REACTIONS`

    """
    def __init__(self, data: np.ndarray, nuclides: list[str], reactions: list[str]):
        # Validate inputs
        if len(data.shape) != 3:
            raise ValueError('Data array must be 3D.')
        if data.shape[:2] != (len(nuclides), len(reactions)):
            raise ValueError(
                f'Nuclides list of length {len(nuclides)} and '
                f'reactions array of length {len(reactions)} do not '
                f'match dimensions of data array of shape {data.shape}')
        check_iterable_type('nuclides', nuclides, str)
        check_iterable_type('reactions', reactions, str)
        check_type('data', data, np.ndarray, expected_iter_type=np.floating)
        for reaction in reactions:
            check_value('reactions', reaction, _valid_rxns)

        self.data = data
        self.nuclides = nuclides
        self.reactions = reactions
        self._index_nuc = {nuc: i for i, nuc in enumerate(nuclides)}
        self._index_rx = {rx: i for i, rx in enumerate(reactions)}

    @classmethod
    def from_multigroup_flux(
        cls,
        energies: Sequence[float] | str,
        multigroup_flux: Sequence[float],
        chain_file: PathLike | None = None,
        temperature: float = 293.6,
        nuclides: Sequence[str] | None = None,
        reactions: Sequence[str] | None = None,
        **init_kwargs: dict,
    ) -> MicroXS:
        """Generated microscopic cross sections from a known flux.

        The size of the MicroXS matrix depends on the chain file and cross
        sections available. MicroXS entry will be 0 if the nuclide cross section
        is not found.

        It is recommended to make repeated calls to this method within a context
        manager using the :class:`openmc.lib.TemporarySession` class to avoid
        re-initializing OpenMC and loading cross sections each time.

        .. versionadded:: 0.15.0

        Parameters
        ----------
        energies : iterable of float or str
            Energy group boundaries in [eV] or the name of the group structure
        multigroup_flux : iterable of float
            Energy-dependent multigroup flux values
        chain_file : PathLike or Chain, optional
            Path to the depletion chain XML file or an instance of
            openmc.deplete.Chain. Defaults to ``openmc.config['chain_file']``.
        temperature : int, optional
            Temperature for cross section evaluation in [K].
        nuclides : list of str, optional
            Nuclides to get cross sections for. If not specified, all burnable
            nuclides from the depletion chain file are used.
        reactions : list of str, optional
            Reactions to get cross sections for. If not specified, all neutron
            reactions listed in the depletion chain file are used.
        **init_kwargs : dict
            Keyword arguments passed to :func:`openmc.lib.init`

        Returns
        -------
        MicroXS
        """

        check_type("temperature", temperature, (int, float))
        # if energy is string then use group structure of that name
        if isinstance(energies, str):
            energies = GROUP_STRUCTURES[energies]
        else:
            # if user inputs energies check they are ascending (low to high) as
            # some depletion codes use high energy to low energy.
            if not np.all(np.diff(energies) > 0):
                raise ValueError('Energy group boundaries must be in ascending order')

        # check dimension consistency
        if len(multigroup_flux) != len(energies) - 1:
            raise ValueError('Length of flux array should be len(energies)-1')

        chain = _get_chain(chain_file)
        cross_sections = _find_cross_sections(model=None)
        nuclides_with_data = _get_nuclides_with_data(cross_sections)

        # If no nuclides were specified, default to all nuclides from the chain
        if not nuclides:
            nuclides = chain.nuclides
            nuclides = [nuc.name for nuc in nuclides]

        # Get reaction MT values. If no reactions specified, default to the
        # reactions available in the chain file
        if reactions is None:
            reactions = chain.reactions
        mts = [REACTION_MT[name] for name in reactions]

        # Create 3D array for microscopic cross sections
        microxs_arr = np.zeros((len(nuclides), len(mts), 1))

        # If flux is zero, safely return zero cross sections
        multigroup_flux = np.array(multigroup_flux)
        if (flux_sum := multigroup_flux.sum()) == 0.0:
            return cls(microxs_arr, nuclides, reactions)

        # Normalize multigroup flux
        multigroup_flux /= flux_sum

        # Compute microscopic cross sections within a temporary session
        with openmc.lib.TemporarySession(**init_kwargs):
            # For each nuclide and reaction, compute the flux-averaged xs
            for nuc_index, nuc in enumerate(nuclides):
                if nuc not in nuclides_with_data:
                    continue
                lib_nuc = openmc.lib.load_nuclide(nuc)
                for mt_index, mt in enumerate(mts):
                    microxs_arr[nuc_index, mt_index, 0] = lib_nuc.collapse_rate(
                        mt, temperature, energies, multigroup_flux
                    )

        return cls(microxs_arr, nuclides, reactions)

    @classmethod
    def from_multigroup_flux_with_gendf(
        cls,
        multigroup_flux: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
        gendf_library: PathLike | 'openmc.deplete.gendf.GENDFLibrary',
        chain_file: PathLike | Chain | None = None,
        nuclides: Sequence[str] | None = None,
        reactions: Sequence[str] | None = None,
        *,
        urr_material_dilution: openmc.Material | Mapping[str, float] | bool | None = False,
        calendf_path: PathLike | None = None,
        mat_ssf_nuclides: Sequence[str] | None = None,
    ) -> MicroXS | list[MicroXS]:
        """Generate one group microscopic cross sections by collapsing
        multigroup flux with multigroup cross-sections from a GENDF library.

        Uses pre-processed group-averaged cross-sections from a GENDF library 
        instead of calculating them from continuous-energy data, directly 
        retrieving cross-sections from a GENDF library.

        A batch of flux spectra (a 2D array, or a sequence of 1D fluxes such as
        a list of :class:`~openmc.deplete.Flux`) is collapsed in one call: the
        GENDF rows are read once per chunk of spectra instead of once per flux,
        and the batch is never copied as a whole. One :class:`MicroXS` is
        returned per spectrum, in input order.

        .. versionadded:: 0.15.4

        .. versionchanged:: 0.15.4
            ``multigroup_flux`` also accepts a batch of spectra.

        Parameters
        ----------
        multigroup_flux : iterable of float or 2D array-like
            Energy-dependent multigroup flux values for each energy group, for
            one spectrum (1D) or for a batch of spectra (2D array or sequence
            of 1D fluxes). Each spectrum must have one value per GENDF group,
            with no negative or non-finite values; an error names the
            offending flux by its index in the batch.
        gendf_library : path-like or GENDFLibrary
            Path to GENDF library directory or GENDFLibrary instance. If a path is
            provided, the energy structure is auto-detected from the GENDF library.
        chain_file : PathLike or Chain, optional
            Path to the depletion chain XML file or an instance of
            openmc.deplete.Chain. Defaults to ``openmc.config['chain_file']``.
        nuclides : list of str, optional
            Nuclides to get cross sections for. If not specified, all burnable
            nuclides from the depletion chain file that are available in the
            GENDF library are used.
        reactions : list of str, optional
            Reactions to get cross sections for. If not specified, all neutron
            reactions listed in the depletion chain file are used.
        urr_material_dilution : openmc.Material or dict or False, optional
            Apply an unresolved-resonance-range (URR) self-shielding correction
            by **material dilution** before the collapse: the infinite-dilution
            capture (and, for fissile nuclides, fission) group cross sections of
            the flagged nuclides are multiplied by a per-group self-shielding
            factor folded from CALENDF probability tables against the material
            background cross section ``sigma0_mat``. This is the exact analogue
            of FISPACT-II ``PROBTABLE multxs=1``. The CALENDF tables span the
            resolved range as well as the URR, so the correction acts across
            both. Requires ``calendf_path``. Accepts either an
            :class:`openmc.Material` (its
            :meth:`~openmc.Material.get_nuclide_atom_densities` supplies the
            composition) or a ``{nuclide: density-or-fraction}`` mapping used to
            build the background cross section
            ``sigma0_mat,g = sum_{j != p} N_j sigma_t,j(g) / N_p`` (only density
            ratios matter, so number densities or atom/weight fractions are
            equivalent). A flagged nuclide with zero / absent density is left
            infinite-dilution (self-shielding factor 1). The composition must be
            given explicitly because this is the transport-free collapse path --
            no live session exists, and a model has many materials, so one
            :class:`MicroXS` is built per material composition; with a batch of
            spectra, this one composition shields every spectrum. ``False``
            (default) or ``None`` leaves the collapse unchanged (infinite
            dilution, byte-identical to prior behaviour); bare ``True`` and an
            empty mapping raise ``ValueError``. Keyword-only. The Bondarenko fold
            uses the temperature baked into the chosen CALENDF ``tp-...``
            directory (``calendf_path``); no cross-check against the material or
            transport temperature is performed, so ensure the CALENDF temperature
            matches the conditions modelled.
        calendf_path : path-like, optional
            Directory of per-temperature CALENDF ``<Nuclide>-<T>.tpe`` probability
            tables (e.g. ``.../tp-709-294``). Required when
            ``urr_material_dilution`` is enabled (the GENDF path takes an
            explicit CALENDF path). Keyword-only.
        mat_ssf_nuclides : list of str, optional
            Restrict the material-dilution correction to this subset of nuclides.
            ``None`` (default) uses the built-in flagged set (bulk
            self-shielders: W, Ta, Re, Hf, Os isotopes and U/Pu). When given it
            is intersected with the built-in set (restrict-only). Keyword-only.

        Returns
        -------
        MicroXS or list of MicroXS
            Microscopic cross-section data. A 1D ``multigroup_flux`` gives one
            :class:`MicroXS`. A 2D array or a sequence of 1D fluxes gives a
            list in input order: a one-row 2D input gives a one-element list,
            and an empty batch gives ``[]``.

        Notes
        -----
        The collapsed one-group cross-section for each nuclide and reaction is calculated as:

        .. math::
            \\langle\\sigma\\rangle = \\sum_g \\sigma_g \\phi_g / \\sum_g \\phi_g

        where σ_g is the group-averaged cross-section from GENDF and φ_g is the
        multigroup flux.

        When ``urr_material_dilution`` is enabled, each flagged nuclide's capture
        (MT=102) and fission (MT=18) group cross sections σ_g are first replaced
        by ``mat_ssf(nuclide, g; sigma0_mat) * σ_g``, where ``mat_ssf`` is the
        narrow-resonance self-shielding factor folded from the CALENDF
        probability tables (FISPACT-II ``PROBTABLE multxs=1`` with a homogeneous
        ``sigma0_mat`` background from the material composition; no geometry /
        Dancoff). The tables cover the resolved resonance range as well as the
        URR.

        """
        from .gendf.collapse import _from_multigroup_flux_with_gendf

        return _from_multigroup_flux_with_gendf(
            cls, multigroup_flux, gendf_library, chain_file, nuclides,
            reactions, urr_material_dilution=urr_material_dilution,
            calendf_path=calendf_path, mat_ssf_nuclides=mat_ssf_nuclides)

    @classmethod
    def from_csv(cls, csv_file, **kwargs):
        """Load data from a comma-separated values (csv) file.

        Parameters
        ----------
        csv_file : str
            Relative path to csv-file containing microscopic cross section
            data. Cross section values are assumed to be in [b]
        **kwargs : dict
            Keyword arguments to pass to :func:`pandas.read_csv()`.

        Returns
        -------
        MicroXS

        """
        kwargs.setdefault('float_precision', 'round_trip')

        df = pd.read_csv(csv_file, **kwargs)
        df.set_index(['nuclides', 'reactions', 'groups'], inplace=True)
        nuclides = list(df.index.unique(level='nuclides'))
        reactions = list(df.index.unique(level='reactions'))
        groups = list(df.index.unique(level='groups'))
        shape = (len(nuclides), len(reactions), len(groups))
        data = df.values.reshape(shape)
        return cls(data, nuclides, reactions)

    def __getitem__(self, index):
        nuc, rx = index
        i_nuc = self._index_nuc[nuc]
        i_rx = self._index_rx[rx]
        return self.data[i_nuc, i_rx]

    def to_csv(self, *args, **kwargs):
        """Write data to a comma-separated values (csv) file

        Parameters
        ----------
        *args
            Positional arguments passed to :meth:`pandas.DataFrame.to_csv`
        **kwargs
            Keyword arguments passed to :meth:`pandas.DataFrame.to_csv`

        """
        groups = self.data.shape[2]
        multi_index = pd.MultiIndex.from_product(
            [self.nuclides, self.reactions, range(1, groups + 1)],
            names=['nuclides', 'reactions', 'groups']
        )
        df = pd.DataFrame({'xs': self.data.flatten()}, index=multi_index)
        df.to_csv(*args, **kwargs)

    def to_hdf5(self, group_or_filename: h5py.Group | PathLike, **kwargs):
        """Export microscopic cross section data to HDF5 format

        Parameters
        ----------
        group_or_filename : h5py.Group or path-like
            HDF5 group or filename to write to
        kwargs : dict, optional
            Keyword arguments to pass to :meth:`h5py.Group.create_dataset`.
            Defaults to {'compression': 'lzf'}.

        """
        kwargs.setdefault('compression', 'lzf')

        with h5py_file_or_group(group_or_filename, 'w') as group:
            # Store cross section data as 3D dataset
            group.create_dataset('data', data=self.data, **kwargs)

            # Store metadata as datasets using string encoding
            group.create_dataset('nuclides', data=np.array(self.nuclides, dtype='S'))
            group.create_dataset('reactions', data=np.array(self.reactions, dtype='S'))

    @classmethod
    def from_hdf5(cls, group_or_filename: h5py.Group | PathLike) -> Self:
        """Load data from an HDF5 file

        Parameters
        ----------
        group_or_filename : h5py.Group or str or PathLike
            HDF5 group or path to HDF5 file. If given as an h5py.Group, the
            data is read from that group. If given as a string, it is assumed
            to be the filename for the HDF5 file.

        Returns
        -------
        MicroXS
        """

        with h5py_file_or_group(group_or_filename, 'r') as group:
            # Read data from HDF5 group
            data = group['data'][:]
            nuclides = [nuc.decode('utf-8') for nuc in group['nuclides'][:]]
            reactions = [rxn.decode('utf-8') for rxn in group['reactions'][:]]

        return cls(data, nuclides, reactions)

    def merge(self, other: Self, prefer: str = 'other') -> Self:
        """Merge two MicroXS objects by taking the union of nuclides/reactions.

        If the two objects contain overlapping nuclide/reaction entries, values
        from `other` will overwrite values from `self` when `prefer='other'`.
        When `prefer='self'`, values from `self` are retained for overlapping
        entries, and values from `other` are used only for non-overlapping
        entries.

        Parameters
        ----------
        other : MicroXS
            Other MicroXS instance to merge with this one.
        prefer : {"other", "self"}
            Which instance's data should take precedence on overlap.

        Returns
        -------
        MicroXS
            New instance containing the merged data.
        """
        check_value('prefer', prefer, {'other', 'self'})

        # Require same number of energy groups
        if self.data.shape[2] != other.data.shape[2]:
            raise ValueError(
                'Cannot merge MicroXS with different number of energy groups: '
                f"{self.data.shape[2]} vs {other.data.shape[2]}. Ensure that "
                'both were generated with consistent group structures and '
                'treatments (e.g., both multigroup or both collapsed).'
            )

        # Build unified axes preserving order (self first, then other's new)
        new_nuclides = list(self.nuclides)
        for nuc in other.nuclides:
            if nuc not in self._index_nuc:
                new_nuclides.append(nuc)
        new_reactions = list(self.reactions)
        for rx in other.reactions:
            if rx not in self._index_rx:
                new_reactions.append(rx)

        # Allocate and fill from self (self's nuclides/reactions map to the
        # first indices of new_nuclides/new_reactions by construction)
        groups = self.data.shape[2]
        data = np.zeros((len(new_nuclides), len(new_reactions), groups))
        idx_n = {nuc: i for i, nuc in enumerate(new_nuclides)}
        idx_r = {rx: i for i, rx in enumerate(new_reactions)}

        n_self = len(self.nuclides)
        r_self = len(self.reactions)
        data[:n_self, :r_self] = self.data

        # Build destination index arrays for other's nuclides/reactions
        dst_n = np.array([idx_n[nuc] for nuc in other.nuclides])
        dst_r = np.array([idx_r[rx] for rx in other.reactions])

        # Copy from other, respecting precedence
        if prefer == 'other':
            data[np.ix_(dst_n, dst_r)] = other.data
        else:
            # Copy only entries where nuc or rx is absent from self
            nuc_is_new = np.array(
                [nuc not in self._index_nuc for nuc in other.nuclides])
            rx_is_new = np.array(
                [rx not in self._index_rx for rx in other.reactions])
            mask = nuc_is_new[:, np.newaxis] | rx_is_new[np.newaxis, :]
            src_i, src_j = np.where(mask)
            if src_i.size:
                data[dst_n[src_i], dst_r[src_j]] = other.data[src_i, src_j]

        return MicroXS(data, new_nuclides, new_reactions)


def write_microxs_hdf5(
    micros: Sequence[MicroXS],
    filename: PathLike,
    names: Sequence[str] | None = None,
    **kwargs
):
    """Write multiple MicroXS objects to an HDF5 file

    Parameters
    ----------
    micros : list of MicroXS
        List of MicroXS objects
    filename : PathLike
        Output HDF5 filename
    names : list of str, optional
        Names for each MicroXS object. If None, uses 'domain_0', 'domain_1',
        etc.
    **kwargs
        Additional keyword arguments passed to :meth:`h5py.Group.create_dataset`
    """
    if names is None:
        names = [f'domain_{i}' for i in range(len(micros))]

    # Open file once and write all domains using group interface
    with h5py.File(filename, 'w') as f:
        for microxs, name in zip(micros, names):
            group = f.create_group(name)
            microxs.to_hdf5(group, **kwargs)


def read_microxs_hdf5(filename: PathLike) -> dict[str, MicroXS]:
    """Read multiple MicroXS objects from an HDF5 file

    Parameters
    ----------
    filename : path-like
        HDF5 filename

    Returns
    -------
    dict
        Dictionary mapping domain names to MicroXS objects
    """
    with h5py.File(filename, 'r') as f:
        return {name: MicroXS.from_hdf5(group) for name, group in f.items()}


# ---------------------------------------------------------------------------
# GENDF/MPI split-out modules
#
# The HDF5 global-write / local-read implementations live in ``microxs_io``;
# they are re-exported here so existing importers keep working. The GENDF
# collapse entry point lives in ``openmc.deplete.gendf.collapse``, which
# imports from this module, so it is resolved lazily through ``__getattr__``
# (a module-level import would cycle).
# ---------------------------------------------------------------------------
from .microxs_io import (
    write_global_microxs_hdf5,
    read_local_microxs_hdf5,
    _read_global_material_count,
)


def __getattr__(name):
    """Resolve the GENDF collapse entry points without importing eagerly."""
    if name in ('get_gendfxs_and_flux', '_apply_gendf_mt4_fallback'):
        from .gendf import collapse
        return getattr(collapse, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
