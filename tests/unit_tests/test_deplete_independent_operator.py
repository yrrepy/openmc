"""Basic unit tests for openmc.deplete.IndependentOperator instantiation

"""

from pathlib import Path

import pytest

from openmc import Material
from openmc.data import JOULE_PER_EV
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
    with pytest.raises(ValueError, match='power_normalization_materials'):
        IndependentOperator(materials, [1.0], micros, CHAIN_PATH,
                            normalization_mode='source-rate',
                            power_normalization_materials=materials)


def test_power_normalization_materials():
    micro_xs = MicroXS.from_csv(ONE_GROUP_XS)
    materials = []
    for volume in (1, 2):
        fuel = Material()
        fuel.add_element("U", 1, percent_type="ao", enrichment=4.25)
        fuel.add_element("O", 2)
        fuel.set_density("g/cc", 10.4)
        fuel.depletable = True
        fuel.volume = volume
        materials.append(fuel)
    fuel1 = materials[0]
    fluxes = [1.0, 3.0]
    micros = [micro_xs, micro_xs]
    power = 1.0e4

    # Solve A: all burnable materials, power P
    op = IndependentOperator(materials, fluxes, micros, CHAIN_PATH)
    rates_a = op(op.initial_condition(), power).rates
    # Fission power of material 1 from the rates of A
    q = {nuc.name: rx.Q for nuc in op.chain.nuclides
         for rx in nuc.reactions if rx.type == 'fission'}
    mat = str(fuel1.id)
    power_1 = JOULE_PER_EV * sum(
        rates_a.get(mat, nuc, 'fission') * op.number[mat, nuc] * q[nuc]
        for nuc in q if nuc in rates_a.index_nuc)
    # Material 1 has a quarter of the power
    assert 0.1 * power < power_1 < 0.9 * power

    # Solve B: material 1, power of material 1
    op = IndependentOperator(materials, fluxes, micros, CHAIN_PATH,
                             power_normalization_materials=[fuel1])
    rates_b = op(op.initial_condition(), power_1).rates
    assert rates_b == pytest.approx(rates_a, rel=1e-12, abs=0.0)
    assert op.heavy_metal == pytest.approx(fuel1.fissionable_mass)
