import numpy as np
import pytest

from app.physics.structural_mechanics import (
    IsotropicMaterial,
    calculate_stress,
    isotropic_stiffness_matrix,
    thermal_strain,
    von_mises_stress,
)


@pytest.fixture
def material():
    return IsotropicMaterial(200e9, 0.3, 12e-6)


def test_stiffness_matrix_is_symmetric_positive_definite(material):
    matrix = isotropic_stiffness_matrix(material)
    assert matrix.shape == (6, 6)
    assert np.allclose(matrix, matrix.T)
    assert np.all(np.linalg.eigvalsh(matrix) > 0)


def test_free_uniform_thermal_expansion_produces_zero_stress(material):
    temperature, reference = 500.0, 300.0
    strain = thermal_strain(temperature, reference, material)
    stress = calculate_stress(strain, temperature, reference, material)
    assert np.allclose(stress, 0.0, atol=1e-8)


def test_fully_constrained_uniform_heating_produces_compressive_stress(material):
    stress = calculate_stress(np.zeros(6), 500.0, 300.0, material)
    assert np.all(stress[:3] < 0.0)
    assert np.allclose(stress[3:], 0.0)


def test_uniaxial_stress_von_mises(material):
    stress = np.array([100e6, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert von_mises_stress(stress) == pytest.approx(100e6)


def test_invalid_material_properties_are_rejected():
    with pytest.raises(ValueError):
        IsotropicMaterial(-1.0, 0.3, 1e-5)


def test_invalid_strain_shape_is_rejected(material):
    with pytest.raises(ValueError):
        calculate_stress(np.zeros(3), 400.0, 300.0, material)
