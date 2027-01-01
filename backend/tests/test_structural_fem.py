import numpy as np
import pytest

from app.physics.structural_mechanics import IsotropicMaterial
from app.physics.structural_fem import solve_thermoelastic_tetra_fem


@pytest.fixture
def unit_tetra():
    nodes = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
         [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    return nodes, np.array([[0, 1, 2, 3]], dtype=int)


@pytest.fixture
def material():
    return IsotropicMaterial(200e9, 0.3, 12e-6)


def test_fully_constrained_uniform_heating_has_compressive_stress(unit_tetra, material):
    nodes, tets = unit_tetra
    fixed = {dof: 0.0 for dof in range(3 * len(nodes))}
    result = solve_thermoelastic_tetra_fem(
        nodes, tets, material, 500.0, 300.0, fixed
    )
    assert np.allclose(result.displacement_m, 0.0)
    assert np.all(result.element_stress_pa[0, :3] < 0.0)
    assert np.allclose(result.element_stress_pa[0, 3:], 0.0)
    assert result.element_volume_m3[0] == pytest.approx(1.0 / 6.0)


def test_positive_nodal_load_produces_positive_free_displacement(unit_tetra, material):
    nodes, tets = unit_tetra
    fixed = {dof: 0.0 for dof in range(9)}
    fixed[9] = 0.0
    fixed[10] = 0.0
    forces = np.zeros((4, 3))
    forces[3, 2] = 1.0
    result = solve_thermoelastic_tetra_fem(
        nodes, tets, material, 300.0, 300.0, fixed,
        nodal_forces_n=forces,
    )
    assert result.displacement_m[3, 2] > 0.0
    assert result.free_dof_residual_n < 1e-7


def test_invalid_mesh_is_rejected(material):
    nodes = np.zeros((4, 3))
    with pytest.raises(ValueError, match="degenerate"):
        solve_thermoelastic_tetra_fem(
            nodes, [[0, 1, 2, 3]], material, 300.0, 300.0,
            {dof: 0.0 for dof in range(12)},
        )


def test_temperature_must_match_node_count(unit_tetra, material):
    nodes, tets = unit_tetra
    with pytest.raises(ValueError, match="temperature_k"):
        solve_thermoelastic_tetra_fem(
            nodes, tets, material, [300.0, 301.0], 300.0,
            {dof: 0.0 for dof in range(12)},
        )
