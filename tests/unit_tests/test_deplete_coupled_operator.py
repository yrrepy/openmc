"""Basic unit tests for openmc.deplete.CoupledOperator instantiation

"""

from pathlib import Path

import pytest
from openmc.data import JOULE_PER_EV
from openmc.deplete import CoupledOperator, Chain, PredictorIntegrator
import openmc
import numpy as np

CHAIN_PATH = Path(__file__).parents[1] / "chain_simple.xml"


@pytest.fixture(scope="module")
def model():
    fuel = openmc.Material(name="uo2")
    fuel.add_element("U", 1, percent_type="ao", enrichment=4.25)
    fuel.add_element("O", 2)
    fuel.set_density("g/cc", 10.4)

    clad = openmc.Material(name="clad")
    clad.add_element("Zr", 1)
    clad.set_density("g/cc", 6)

    water = openmc.Material(name="water")
    water.add_element("O", 1)
    water.add_element("H", 2)
    water.set_density("g/cc", 1.0)
    water.add_s_alpha_beta("c_H_in_H2O")

    radii = [0.42, 0.45]
    fuel.volume = np.pi * radii[0] ** 2
    clad.volume = np.pi * (radii[1]**2 - radii[0]**2)
    water.volume = 1.24**2 - (np.pi * radii[1]**2)

    materials = openmc.Materials([fuel, clad, water])

    pin_surfaces = [openmc.ZCylinder(r=r) for r in radii]
    pin_univ = openmc.model.pin(pin_surfaces, materials)
    bound_box = openmc.model.RectangularPrism(
        1.24, 1.24, boundary_type="reflective")
    root_cell = openmc.Cell(fill=pin_univ, region=-bound_box)
    geometry = openmc.Geometry([root_cell])

    settings = openmc.Settings()
    settings.particles = 1000
    settings.inactive = 10
    settings.batches = 50

    return openmc.Model(geometry, materials, settings)


@pytest.fixture()
def model_with_volumes():
    mat1 = openmc.Material()
    mat1.add_element("Ag", 1, percent_type="ao")
    mat1.set_density("g/cm3", 10.49)
    mat1.depletable = True
    mat1.volume = 102

    mat2 = openmc.Material()
    mat2.add_element("Ag", 1, percent_type="ao")
    mat2.set_density("g/cm3", 10.49)

    sph1 = openmc.Sphere(r=1.0)
    sph2 = openmc.Sphere(r=2.0, x0=3)
    sph3 = openmc.Sphere(r=5.0, boundary_type="vacuum")

    cell1 = openmc.Cell(region=-sph1, fill=mat1)
    cell1.volume = 4.19
    cell2 = openmc.Cell(region=-sph2, fill=mat1)
    cell2.volume = 33.51
    cell3 = openmc.Cell(region=-sph3 & +sph1 & +sph2, fill=mat2)
    cell3.volume = 485.9

    geometry = openmc.Geometry([cell1, cell2, cell3])

    return openmc.Model(geometry)


@pytest.fixture()
def pwr_model():
    """PWR assembly with 264 fuel materials and a set of 8 of them"""
    model = openmc.examples.pwr_assembly()
    model.materials[0].volume = 264 * np.pi * 0.39218**2
    model.differentiate_depletable_mats('divide equally')
    return model, [m for m in model.materials if m.depletable][:8]


def test_operator_init(model):
    """The test uses a temporary dummy chain. This file will be removed
    at the end of the test, and only contains a depletion_chain node."""

    CoupledOperator(model, CHAIN_PATH)


def test_diff_volume_method_match_cell(model_with_volumes):
    """Tests the volumes assigned to the materials match the cell volumes"""

    operator = openmc.deplete.CoupledOperator(
        model=model_with_volumes,
        diff_burnable_mats=True,
        diff_volume_method='match cell',
        chain_file=CHAIN_PATH
    )

    all_cells = list(operator.model.geometry.get_all_cells().values())
    assert all_cells[0].fill.volume == 4.19
    assert all_cells[1].fill.volume == 33.51
    # mat2 is not depletable
    assert all_cells[2].fill.volume is None


def test_diff_volume_method_divide_equally(model_with_volumes):
    """Tests the volumes assigned to the materials are divided equally"""

    chain = Chain.from_xml(CHAIN_PATH)

    operator = openmc.deplete.CoupledOperator(
        model=model_with_volumes,
        diff_burnable_mats=True,
        diff_volume_method='divide equally',
        chain_file=chain
    )

    all_cells = list(operator.model.geometry.get_all_cells().values())
    assert all_cells[0].fill.volume == 51
    assert all_cells[1].fill.volume == 51
    # mat2 is not depletable
    assert all_cells[2].fill.volume is None


def test_power_normalization_materials_invalid(model):
    fuel, clad, _ = model.materials

    def op(mats, mode='fission-q'):
        return CoupledOperator(model, CHAIN_PATH, normalization_mode=mode,
                               power_normalization_materials=mats)

    for mats in (fuel, [fuel, str(fuel.id)]):
        with pytest.raises(TypeError, match='power normalization'):
            op(mats)
    # Empty, not depletable, not in the model
    for mats in ([], [clad], [fuel.id, 9999]):
        with pytest.raises(ValueError, match='power_normalization_materials'):
            op(mats)
    # With energy-deposition, only the depletable condition does not apply
    for mats in ([], [fuel.id, 9999]):
        with pytest.raises(ValueError, match='power_normalization_materials'):
            op(mats, 'energy-deposition')
    with pytest.raises(ValueError, match='power_normalization_materials'):
        op([fuel], 'source-rate')

    assert op([fuel]).power_normalization_materials == {str(fuel.id)}
    assert op([fuel.id]).power_normalization_materials == {str(fuel.id)}


def test_power_normalization_materials_heavy_metal(pwr_model):
    model, norm_mats = pwr_model
    op = CoupledOperator(model, CHAIN_PATH,
                         power_normalization_materials=norm_mats)
    mass = sum(m.fissionable_mass for m in norm_mats)
    assert op.heavy_metal == pytest.approx(mass)

    # power_density and MWd/kg use the heavy metal of the set
    integrator = PredictorIntegrator(op, [1.0], power_density=40.0)
    assert integrator.source_rates[0] == pytest.approx(40.0 * mass)
    integrator = PredictorIntegrator(op, [1.0], power=1.0e4,
                                     timestep_units='MWd/kg')
    assert integrator.timesteps[0] == pytest.approx(
        1.0e3 * mass / 1.0e4 * 86400)


def test_power_normalization_materials_fission_q(run_in_tmpdir, pwr_model):
    model, norm_mats = pwr_model
    power = 1.0e4

    # Solve A: all burnable materials, power P
    op = CoupledOperator(model, CHAIN_PATH)
    try:
        rates_a = op(op.initial_condition(), power).rates
        # Fission power of the set from the rates of A
        q = {nuc.name: rx.Q for nuc in op.chain.nuclides
             for rx in nuc.reactions if rx.type == 'fission'}
        power_set = JOULE_PER_EV * sum(
            rates_a.get(str(m.id), nuc, 'fission')
            * op.number[str(m.id), nuc] * q[nuc]
            for m in norm_mats for nuc in q if nuc in rates_a.index_nuc)
    finally:
        op.finalize()
    # The set has about 4 % of the power
    assert 0.0 < power_set < 0.1 * power

    # Solve B: the set, power of the set
    op = CoupledOperator(model, CHAIN_PATH,
                         power_normalization_materials=norm_mats)
    try:
        rates_b = op(op.initial_condition(), power_set).rates
    finally:
        op.finalize()
    assert rates_b == pytest.approx(rates_a, rel=1e-10, abs=0.0)


def test_power_normalization_materials_diff_burnable_mats(model_with_volumes):
    # mat1 fills two cells and gets two clones; mat2 keeps its ID
    model = model_with_volumes
    cell1, cell2, cell3 = model.geometry.get_all_cells().values()
    mat1, mat2 = cell1.fill, cell3.fill
    mat2.depletable = True
    mat2.volume = 485.9
    op = CoupledOperator(model, CHAIN_PATH, diff_burnable_mats=True,
                         power_normalization_materials=[mat1, mat2])
    assert op.power_normalization_materials == {
        str(cell1.fill.id), str(cell2.fill.id), str(mat2.id)}

    # An ID that is in no cell is still an error
    with pytest.raises(ValueError, match='power_normalization_materials'):
        CoupledOperator(model, CHAIN_PATH, diff_burnable_mats=True,
                        power_normalization_materials=[cell1.fill, 9999])

    # PWR assembly: the fuel has 264 instances in one cell. The cladding and
    # water are not depletable and keep their IDs.
    model = openmc.examples.pwr_assembly()
    fuel, clad, water = model.materials
    fuel.volume = 264 * np.pi * 0.39218**2
    mass = fuel.fissionable_mass
    op = CoupledOperator(model, CHAIN_PATH, diff_burnable_mats=True,
                         normalization_mode='energy-deposition',
                         power_normalization_materials=[fuel, clad, water])
    assert len(op.power_normalization_materials) == 266
    assert {str(clad.id), str(water.id)} < op.power_normalization_materials
    assert op.heavy_metal == pytest.approx(mass)


def test_power_normalization_materials_energy_deposition(run_in_tmpdir,
                                                         pwr_model):
    model, norm_mats = pwr_model
    # Cladding and water are not depletable, but their heating is counted
    norm_mats = norm_mats + [m for m in model.materials if not m.depletable]
    # NNDC data have no MT901, so heating-local would give zero energy
    model.settings.photon_transport = True
    # Energy deposited in the set; U235 fission in all materials
    heating = openmc.Tally()
    heating.filters = [openmc.MaterialFilter(norm_mats)]
    heating.scores = ['heating']
    fission = openmc.Tally()
    fission.nuclides = ['U235']
    fission.scores = ['fission']
    model.tallies = [heating, fission]
    power = 1.0e4

    op = CoupledOperator(model, CHAIN_PATH,
                         normalization_mode='energy-deposition',
                         power_normalization_materials=norm_mats)
    try:
        rates = op(op.initial_condition(), power).rates
        energy_set = openmc.lib.tallies[heating.id].mean.sum()
        reactions = openmc.lib.tallies[fission.id].mean.sum()
        fission_rate = sum(
            rates.get(mat, 'U235', 'fission') * op.number[mat, 'U235']
            for mat in op.burnable_mats)
    finally:
        op.finalize()
    assert fission_rate == pytest.approx(
        reactions * power / (energy_set * JOULE_PER_EV), rel=1e-10)
