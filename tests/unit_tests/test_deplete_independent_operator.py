"""Basic unit tests for openmc.deplete.IndependentOperator instantiation

"""

from pathlib import Path

import pytest

from openmc import Material
from openmc.deplete import IndependentOperator, MicroXS, Chain

CHAIN_PATH = Path(__file__).parents[1] / "chain_simple.xml"
ONE_GROUP_XS = Path(__file__).parents[1] / "micro_xs_simple.csv"


def test_operator_init():
    """The test uses a temporary dummy chain. This file will be removed
    at the end of the test, and only contains a depletion_chain node."""
    volume = 1
    nuclides = {'U234': 8.922411359424315e+18,
                'U235': 9.98240191860822e+20,
                'U238': 2.2192386373095893e+22,
                'U236': 4.5724195495061115e+18,
                'O16': 4.639065406771322e+22,
                'O17': 1.7588724018066158e+19}
    flux = 1.0
    micro_xs = MicroXS.from_csv(ONE_GROUP_XS)
    chain = Chain.from_xml(CHAIN_PATH)
    IndependentOperator.from_nuclides(
        volume, nuclides, flux, micro_xs, chain, nuc_units='atom/cm3')

    fuel = Material(name="uo2")
    fuel.add_element("U", 1, percent_type="ao", enrichment=4.25)
    fuel.add_element("O", 2)
    fuel.set_density("g/cc", 10.4)
    fuel.depletable = True
    fuel.volume = 1
    materials = [fuel]
    fluxes = [1.0]
    micros = [micro_xs]
    IndependentOperator(materials, fluxes, micros, CHAIN_PATH)


def test_error_handling():
    micro_xs = MicroXS.from_csv(ONE_GROUP_XS)
    fuel = Material(name="oxygen")
    fuel.add_element("O", 2)
    fuel.set_density("g/cc", 1)
    fuel.depletable = True
    fuel.volume = 1
    materials = [fuel]
    fluxes = [1.0, 2.0]
    micros = [micro_xs]
    with pytest.raises(ValueError, match=r"The length of fluxes \(2\)"):
        IndependentOperator(materials, fluxes, micros, CHAIN_PATH)


@pytest.fixture
def iodine():
    """Depletable material with a nuclide that both decays and reacts"""
    mat = Material(name="iodine")
    mat.add_nuclide("I135", 1.0)
    mat.set_density("g/cc", 1.0)
    mat.depletable = True
    mat.volume = 1
    return mat


def chain_nuclides(chain):
    return [nuc.name for nuc in chain.nuclides]


@pytest.mark.parametrize("reaction_level, decay_level, expected", [
    (0, None, {"I135", "Xe135", "Cs135"}),
    (None, 0, {"I135", "Xe136"}),
    (0, 1, {"I135", "Xe135"}),
])
def test_reduce_chain_split_levels(iodine, reaction_level, decay_level,
                                   expected):
    micro_xs = MicroXS.from_csv(ONE_GROUP_XS)
    reduced = Chain.from_xml(CHAIN_PATH).reduce(
        ["I135"], reaction_level=reaction_level, decay_level=decay_level)
    assert set(chain_nuclides(reduced)) == expected

    op = IndependentOperator(
        [iodine], [1.0], [micro_xs], CHAIN_PATH,
        normalization_mode="source-rate",
        reduce_chain_reaction_level=reaction_level,
        reduce_chain_decay_level=decay_level)
    assert chain_nuclides(op.chain) == chain_nuclides(reduced)

    op = IndependentOperator.from_nuclides(
        1.0, {"I135": 1.0}, 1.0, micro_xs, CHAIN_PATH,
        normalization_mode="source-rate",
        reduce_chain_reaction_level=reaction_level,
        reduce_chain_decay_level=decay_level)
    assert chain_nuclides(op.chain) == chain_nuclides(reduced)


@pytest.mark.parametrize("kwargs", [
    {"reduce_chain_level": 1, "reduce_chain_reaction_level": 1},
    {"reduce_chain_level": 0, "reduce_chain_decay_level": 0},
])
def test_reduce_chain_level_conflict(iodine, kwargs):
    micro_xs = MicroXS.from_csv(ONE_GROUP_XS)
    with pytest.raises(ValueError, match="cannot be combined"):
        IndependentOperator([iodine], [1.0], [micro_xs], CHAIN_PATH, **kwargs)
