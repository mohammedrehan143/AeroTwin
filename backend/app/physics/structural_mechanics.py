"""Small-strain, isotropic thermoelastic constitutive relations.

Computes stress from supplied 3D strain and temperature. This is not an FEM
solver and does not establish real turbine-blade stress without validated
material properties and mechanical boundary conditions.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class IsotropicMaterial:
    """Linear-elastic material properties in SI units."""

    youngs_modulus_pa: float
    poisson_ratio: float
    thermal_expansion_per_k: float

    def __post_init__(self) -> None:
        values = (self.youngs_modulus_pa, self.poisson_ratio, self.thermal_expansion_per_k)
        if not all(np.isfinite(value) for value in values):
            raise ValueError("Material properties must be finite.")
        if self.youngs_modulus_pa <= 0:
            raise ValueError("Young's modulus must be greater than zero.")
        if not -1.0 < self.poisson_ratio < 0.5:
            raise ValueError("Poisson's ratio must be between -1 and 0.5.")
        if self.thermal_expansion_per_k < 0:
            raise ValueError("Thermal expansion coefficient cannot be negative.")


def isotropic_stiffness_matrix(material: IsotropicMaterial) -> NDArray[np.float64]:
    """Return the 6x6 3D isotropic stiffness matrix in engineering notation."""
    e, nu = material.youngs_modulus_pa, material.poisson_ratio
    lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = e / (2.0 * (1.0 + nu))
    matrix = np.zeros((6, 6), dtype=float)
    matrix[:3, :3] = lam
    np.fill_diagonal(matrix[:3, :3], lam + 2.0 * mu)
    np.fill_diagonal(matrix[3:, 3:], mu)
    return matrix


def thermal_strain(
    temperature_k: ArrayLike,
    reference_temperature_k: float,
    material: IsotropicMaterial,
) -> NDArray[np.float64]:
    """Return thermal strain vectors for one or more temperatures."""
    temperature = np.asarray(temperature_k, dtype=float)
    if not np.all(np.isfinite(temperature)) or not np.isfinite(reference_temperature_k):
        raise ValueError("Temperatures must be finite.")
    delta_t = temperature - reference_temperature_k
    result = np.zeros(temperature.shape + (6,), dtype=float)
    result[..., :3] = material.thermal_expansion_per_k * delta_t[..., np.newaxis]
    return result


def calculate_stress(
    strain: ArrayLike,
    temperature_k: ArrayLike,
    reference_temperature_k: float,
    material: IsotropicMaterial,
) -> NDArray[np.float64]:
    """Calculate stress from total strain and temperature.

    Strain component order: [exx, eyy, ezz, gamma_xy, gamma_yz, gamma_xz].
    Shear components use engineering shear-strain convention.
    """
    strain_array = np.asarray(strain, dtype=float)
    if strain_array.shape[-1:] != (6,):
        raise ValueError("Strain must have a final dimension of six components.")
    if not np.all(np.isfinite(strain_array)):
        raise ValueError("Strain values must be finite.")
    thermal = thermal_strain(temperature_k, reference_temperature_k, material)
    try:
        mechanical_strain = strain_array - thermal
    except ValueError as exc:
        raise ValueError("Temperature shape must broadcast with strain rows.") from exc
    return np.einsum("ij,...j->...i", isotropic_stiffness_matrix(material), mechanical_strain)


def von_mises_stress(stress: ArrayLike) -> NDArray[np.float64]:
    """Calculate von Mises stress from [sxx, syy, szz, txy, tyz, txz] in Pa."""
    values = np.asarray(stress, dtype=float)
    if values.shape[-1:] != (6,):
        raise ValueError("Stress must have a final dimension of six components.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Stress values must be finite.")
    sx, sy, sz, txy, tyz, txz = np.moveaxis(values, -1, 0)
    vm_squared = (
        0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2)
        + 3.0 * (txy**2 + tyz**2 + txz**2)
    )
    return np.sqrt(np.maximum(vm_squared, 0.0))
