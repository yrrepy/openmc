"""Basic unit tests for openmc.deplete.CoupledOperator instantiation

"""

from pathlib import Path

import pytest
from openmc.data import JOULE_PER_EV
from openmc.deplete import CoupledOperator, Chain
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
    with pytest.raises(ValueError, match='power_normalization_materials'):
        op([fuel.id, 9999], 'energy-deposition')
    with pytest.raises(ValueError, match='power_normalization_materials'):
        op([fuel], 'source-rate')

    assert op(None).heavy_metal == pytest.approx(fuel.fissionable_mass)
    assert op([fuel.id]).power_normalization_materials == {str(fuel.id)}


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

    # PWR assembly: the fuel has 264 instances in one cell. The cladding and
    # water are not depletable and keep their IDs.
    model = openmc.examples.pwr_assembly()
    fuel, clad, water = model.materials
    fuel.volume = 264 * np.pi * 0.39218**2
    op = CoupledOperator(model, CHAIN_PATH, diff_burnable_mats=True,
                         normalization_mode='energy-deposition',
                         power_normalization_materials=[fuel, clad, water])
    assert len(op.power_normalization_materials) == 266
    assert {str(clad.id), str(water.id)} < op.power_normalization_materials


@pytest.mark.parametrize('mode', ['fission-q', 'energy-deposition'])
def test_power_normalization_materials_power(run_in_tmpdir, mode):
    # Select 8 of 264 fuel materials and, with energy-deposition, the cladding
    model = openmc.examples.pwr_assembly()
    model.materials[0].volume = 264 * np.pi * 0.39218**2
    model.differentiate_depletable_mats('divide equally')
    *fuel, clad, _ = model.materials
    fuel = fuel[:8]
    norm_mats = fuel if mode == 'fission-q' else [*fuel, clad]
    # NNDC data have no MT901, so heating-local would give zero energy
    model.settings.photon_transport = mode == 'energy-deposition'
    model.settings.electron_treatment = 'led'  # faster than the default
    filters = [openmc.MaterialFilter(norm_mats)]
    model.tallies = [openmc.Tally(filters=filters, scores=[score])
                     for score in ('heating', 'fission')]
    power = 1.0e4
    fission_q = dict.fromkeys(['U234', 'U235', 'U238'], 2.0e8)

    op = CoupledOperator(model, CHAIN_PATH, normalization_mode=mode,
                         fission_q=fission_q,
                         power_normalization_materials=norm_mats)
    try:
        rates = op(op.initial_condition(), power).rates
        heating, fissions = (
            openmc.lib.tallies[t.id].mean.sum() for t in model.tallies)
    finally:
        op.finalize()

    # Fission rate = power / (energy per fission), in the selected materials
    energy = 2.0e8 if mode == 'fission-q' else heating / fissions
    fission_rate = sum(
        rates.get(str(m.id), nuc, 'fission') * op.number[str(m.id), nuc]
        for m in fuel for nuc in fission_q)
    assert fission_rate == pytest.approx(
        power / (energy * JOULE_PER_EV), rel=1e-10)
