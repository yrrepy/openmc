"""Tests for the chain/library pair check.

A chain in the GENDF form goes with a GENDF library and a chain in the PENDF
form goes with a PENDF library. The other pair must stop with a clear error.
The transport-coupled cases are in ``test_deplete_pendf_coupled.py``.
"""

import numpy as np
import pytest

import openmc
import openmc.deplete
import openmc.deplete.microxs as microxs_mod
from openmc.deplete import Chain, IndependentOperator, MicroXS
from openmc.deplete.chain import (
    _check_chain_for_gendf_library, _check_chain_for_pendf_library)
from openmc.deplete.pendf.chain_check import _get_pendf_chain

from tests.unit_tests.deplete_gendf.gendf_testing import MockGENDFLibrary

WRONG_PAIR = 'Wrong chain/library pair'


def _chain_xml(child):
    return f'''<depletion_chain>
<nuclide name="In115" reactions="1">
<reaction type="(n,gamma)">{child}</reaction>
</nuclide>
<nuclide name="In116" half_life="14.1" decay_modes="1" decay_energy="0.0">
<decay type="beta-" target="Sn116" branching_ratio="1.0"/>
</nuclide>
<nuclide name="In116_m1" half_life="3257.4" decay_modes="1" decay_energy="0.0">
<decay type="beta-" target="Sn116" branching_ratio="1.0"/>
</nuclide>
<nuclide name="Sn116"/>
</depletion_chain>'''


_CHILD = ('<isomeric_branching targets="In116 In116_m1" {lfs}'
          ' Q="6784720.0 6657450.0"/>')


@pytest.fixture
def gendf_chain(tmp_path):
    path = tmp_path / 'chain_gendf.xml'
    path.write_text(_chain_xml(_CHILD.format(lfs='gendf_lfs="0 1"')))
    return path


@pytest.fixture
def pendf_chain(tmp_path):
    path = tmp_path / 'chain_pendf.xml'
    path.write_text(_chain_xml(_CHILD.format(lfs='pendf_lfs="0 1"')))
    return path


@pytest.fixture
def plain_chain(tmp_path):
    path = tmp_path / 'chain_plain.xml'
    xml = _chain_xml('').replace(
        '<reaction type="(n,gamma)"></reaction>',
        '<reaction type="(n,gamma)" Q="6784720.0" target="In116"/>')
    path.write_text(xml)
    return path


class _FakePendf:
    """Duck-typed stand-in for openmc.data.PendfLibrary: MF=3 totals only."""

    def __init__(self, data):
        self._data = data

    @property
    def nuclides(self):
        return list(self._data)

    def reactions(self, nuclide):
        return list(self._data[nuclide])

    def xs(self, nuclide, mt):
        return self._data[nuclide][mt]


@pytest.fixture
def pendf_library():
    energy = np.array([0.0, 2.0e7])
    return _FakePendf({'In115': {102: (energy, np.array([3.0, 3.0]))}})


@pytest.fixture
def gendf_library(monkeypatch):
    monkeypatch.setattr(microxs_mod, '_GENDF_TYPES',
                        (MockGENDFLibrary,) + microxs_mod._GENDF_TYPES)
    return MockGENDFLibrary({'In115'})


def _material():
    mat = openmc.Material()
    mat.add_nuclide('In115', 1.0)
    mat.set_density('g/cm3', 7.3)
    mat.volume = 1.0
    mat.depletable = True
    return mat


def test_check_functions(gendf_chain, pendf_chain, plain_chain):
    """Each check stops the other form only; a plain chain passes both."""
    gendf, pendf, plain = (Chain.from_xml(p) for p in
                           (gendf_chain, pendf_chain, plain_chain))

    _check_chain_for_gendf_library(gendf)
    _check_chain_for_gendf_library(plain)
    with pytest.raises(ValueError, match=WRONG_PAIR) as exc:
        _check_chain_for_gendf_library(pendf)
    assert "'(n,gamma)_m1'" in str(exc.value)

    _check_chain_for_pendf_library(pendf)
    _check_chain_for_pendf_library(plain)
    with pytest.raises(ValueError, match=WRONG_PAIR) as exc:
        _check_chain_for_pendf_library(gendf)
    assert 'In115 (n,gamma) -> In116 In116_m1' in str(exc.value)


def test_pendf_collapse_stops_on_gendf_chain(gendf_chain, pendf_chain,
                                             pendf_library):
    """The PENDF collapse resolves its chain through _get_pendf_chain."""
    with pytest.raises(ValueError, match=WRONG_PAIR):
        _get_pendf_chain(gendf_chain)
    with pytest.raises(ValueError, match=WRONG_PAIR):
        MicroXS.from_multigroup_flux(
            energies=[0.0, 2.0e7], multigroup_flux=[1.0],
            chain_file=gendf_chain, pendf_library=pendf_library)

    # The correct pair is not stopped
    with pytest.warns(UserWarning):
        micro = MicroXS.from_multigroup_flux(
            energies=[0.0, 2.0e7], multigroup_flux=[1.0],
            chain_file=pendf_chain, pendf_library=pendf_library)
    assert micro.nuclides == ['In115']


def test_gendf_collapse_stops_on_pendf_chain(gendf_chain, pendf_chain,
                                             gendf_library):
    flux = np.ones(len(gendf_library.energy_bounds) - 1)
    with pytest.raises(ValueError, match=WRONG_PAIR):
        MicroXS.from_multigroup_flux_with_gendf(
            multigroup_flux=flux, gendf_library=gendf_library,
            chain_file=pendf_chain)

    # The correct pair is not stopped
    micro = MicroXS.from_multigroup_flux_with_gendf(
        multigroup_flux=flux, gendf_library=gendf_library,
        chain_file=gendf_chain)
    assert micro.reactions == ['(n,gamma)']


def test_get_microxs_and_flux_stops_on_pendf_chain(pendf_chain,
                                                   gendf_library):
    """The check comes before the transport calculation."""
    with pytest.raises(ValueError, match=WRONG_PAIR):
        openmc.deplete.get_microxs_and_flux(
            openmc.Model(), [_material()], chain_file=pendf_chain,
            gendf_library=gendf_library)


@pytest.mark.parametrize('reactions, data', [
    (['(n,gamma)', '(n,gamma)_m1'], [[[3.0], [1.0]]]),
    (['(n,gamma)'], [[[3.0]]]),
])
def test_independent_operator_stops_on_pendf_chain(pendf_chain, gendf_library,
                                                   reactions, data):
    """A PENDF chain with a GENDF library stops, also when the MicroXS agrees
    with the chain and the library would only be ignored."""
    micro = MicroXS(np.array(data), ['In115'], reactions)
    with pytest.raises(ValueError, match=WRONG_PAIR):
        IndependentOperator(
            [_material()], [np.array([1.0])], [micro],
            chain_file=pendf_chain, normalization_mode='source-rate',
            gendf_library=gendf_library)


def test_independent_operator_pendf_chain_without_library(pendf_chain):
    """The PENDF pair at depletion: PENDF chain, PENDF MicroXS, no library."""
    micro = MicroXS(np.array([[[3.0], [1.0]]]), ['In115'],
                    ['(n,gamma)', '(n,gamma)_m1'])
    op = IndependentOperator(
        [_material()], [np.array([1.0])], [micro],
        chain_file=pendf_chain, normalization_mode='source-rate')
    assert '(n,gamma)_m1' in op.chain.reactions
