"""Small-strain, isotropic thermoelastic constitutive relations.

Computes stress from supplied 3D strain and temperature. This is not an FEM
solver and does not establish real turbine-blade stress without validated
material properties and mechanical boundary conditions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal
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


@dataclass(frozen=True)
class TemperatureDependentIsotropicMaterial:
    """User-supplied, temperature-dependent isotropic linear-elastic material table.

    Supports piecewise-linear interpolation of ``E(T)``, ``nu(T)``, ``alpha(T)``,
    and ``rho(T)`` in SI units (Pa, dimensionless, 1/K, kg/m^3).

    Scientific scope restrictions:
      - No turbine alloy properties (René 150, MA754, etc.) are built in.
      - By default, out-of-range temperatures raise ``ValueError`` rather than
        being silently extrapolated.
      - MA754 is an extruded ODS orthotropic alloy and MUST NOT be represented
        as a validated isotropic material.
    """

    temperatures_k: NDArray[np.float64]
    youngs_modulus_pa: NDArray[np.float64]
    poisson_ratio: NDArray[np.float64]
    thermal_expansion_per_k: NDArray[np.float64]
    density_kg_m3: NDArray[np.float64]
    name: str = "unspecified_temperature_dependent_isotropic"
    provenance: str = "unspecified_user_supplied_table"
    is_validated_alloy_data: bool = False
    extrapolation_policy: Literal["raise", "clamp"] = "raise"

    def __post_init__(self) -> None:
        temps = np.asarray(self.temperatures_k, dtype=np.float64)
        e_vals = np.asarray(self.youngs_modulus_pa, dtype=np.float64)
        nu_vals = np.asarray(self.poisson_ratio, dtype=np.float64)
        alpha_vals = np.asarray(self.thermal_expansion_per_k, dtype=np.float64)
        rho_vals = np.asarray(self.density_kg_m3, dtype=np.float64)

        if temps.ndim != 1 or temps.size < 2:
            raise ValueError("temperatures_k must be a 1D array with at least 2 points.")
        for label, arr in (
            ("temperatures_k", temps),
            ("youngs_modulus_pa", e_vals),
            ("poisson_ratio", nu_vals),
            ("thermal_expansion_per_k", alpha_vals),
            ("density_kg_m3", rho_vals),
        ):
            if arr.shape != temps.shape:
                raise ValueError(f"{label} must have the same shape as temperatures_k.")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{label} must contain only finite values.")

        if np.any(temps <= 0.0):
            raise ValueError("temperatures_k must be strictly positive in kelvin.")
        if np.any(np.diff(temps) <= 0.0):
            raise ValueError("temperatures_k must be strictly increasing.")
        if np.any(e_vals <= 0.0):
            raise ValueError("youngs_modulus_pa must be strictly positive at all temperatures.")
        if np.any((nu_vals <= -1.0) | (nu_vals >= 0.5)):
            raise ValueError("poisson_ratio must lie strictly in (-1, 0.5) at all temperatures.")
        if np.any(alpha_vals < 0.0):
            raise ValueError("thermal_expansion_per_k cannot be negative.")
        if np.any(rho_vals <= 0.0):
            raise ValueError("density_kg_m3 must be strictly positive at all temperatures.")
        if self.extrapolation_policy not in ("raise", "clamp"):
            raise ValueError("extrapolation_policy must be 'raise' or 'clamp'.")
        if self.is_validated_alloy_data and "ma754" in self.name.lower():
            raise ValueError(
                "MA754 requires an orthotropic constitutive model and must not be marked "
                "as validated isotropic material data."
            )

        object.__setattr__(self, "temperatures_k", temps.copy())
        object.__setattr__(self, "youngs_modulus_pa", e_vals.copy())
        object.__setattr__(self, "poisson_ratio", nu_vals.copy())
        object.__setattr__(self, "thermal_expansion_per_k", alpha_vals.copy())
        object.__setattr__(self, "density_kg_m3", rho_vals.copy())

    @property
    def temperature_range_k(self) -> tuple[float, float]:
        """Return ``(T_min, T_max)`` bounds of the supplied table [K]."""
        return (float(self.temperatures_k[0]), float(self.temperatures_k[-1]))

    def _check_and_prepare_temps(self, temperature_k: ArrayLike) -> NDArray[np.float64]:
        temps = np.asarray(temperature_k, dtype=np.float64)
        if not np.all(np.isfinite(temps)):
            raise ValueError("Evaluation temperatures must be finite.")
        t_min, t_max = self.temperature_range_k
        if self.extrapolation_policy == "raise":
            if np.any(temps < t_min) or np.any(temps > t_max):
                raise ValueError(
                    f"Temperature value outside material table range [{t_min}, {t_max}] K "
                    f"(got [{float(temps.min())}, {float(temps.max())}] K)."
                )
        return np.clip(temps, t_min, t_max)

    def _interp(self, temps: NDArray[np.float64], values: NDArray[np.float64]) -> NDArray[np.float64]:
        out = np.interp(temps.ravel(), self.temperatures_k, values)
        return out.reshape(temps.shape)

    def evaluate_arrays(self, temperature_k: ArrayLike) -> dict[str, NDArray[np.float64]]:
        """Interpolate ``E``, ``nu``, ``alpha``, and ``rho`` at supplied temperatures."""
        t = self._check_and_prepare_temps(temperature_k)
        return {
            "youngs_modulus_pa": self._interp(t, self.youngs_modulus_pa),
            "poisson_ratio": self._interp(t, self.poisson_ratio),
            "thermal_expansion_per_k": self._interp(t, self.thermal_expansion_per_k),
            "density_kg_m3": self._interp(t, self.density_kg_m3),
        }

    def evaluate(self, temperature_k: float) -> IsotropicMaterial:
        """Return an ``IsotropicMaterial`` snapshot at a scalar temperature [K]."""
        props = self.evaluate_arrays(np.asarray(temperature_k, dtype=np.float64))
        return IsotropicMaterial(
            youngs_modulus_pa=float(props["youngs_modulus_pa"]),
            poisson_ratio=float(props["poisson_ratio"]),
            thermal_expansion_per_k=float(props["thermal_expansion_per_k"]),
        )

    def density_at(self, temperature_k: ArrayLike) -> NDArray[np.float64]:
        """Interpolate density ``rho(T)`` [kg/m^3]."""
        t = self._check_and_prepare_temps(temperature_k)
        return self._interp(t, self.density_kg_m3)

    def _alpha_antiderivative(self, t_scalar: float) -> float:
        """Exact integral of piecewise-linear ``alpha(tau)`` from ``T_min`` to ``t_scalar``."""
        tk = self.temperatures_k
        ak = self.thermal_expansion_per_k
        if t_scalar <= float(tk[0]):
            return float(ak[0] * (t_scalar - float(tk[0])))
        total = 0.0
        for idx in range(len(tk) - 1):
            t0, t1 = float(tk[idx]), float(tk[idx + 1])
            a0, a1 = float(ak[idx]), float(ak[idx + 1])
            if t_scalar >= t1:
                total += 0.5 * (a0 + a1) * (t1 - t0)
            else:
                frac = (t_scalar - t0) / (t1 - t0)
                a_t = a0 + frac * (a1 - a0)
                total += 0.5 * (a0 + a_t) * (t_scalar - t0)
                return total
        return total + float(ak[-1] * (t_scalar - float(tk[-1])))

    def integrated_thermal_strain_scalar(
        self,
        temperature_k: float,
        reference_temperature_k: float,
    ) -> float:
        """Exact integrated isotropic thermal strain ``int_{T_ref}^{T} alpha(tau) dtau``."""
        t = float(self._check_and_prepare_temps(np.asarray(temperature_k, dtype=np.float64)))
        t_ref = float(
            self._check_and_prepare_temps(np.asarray(reference_temperature_k, dtype=np.float64))
        )
        return self._alpha_antiderivative(t) - self._alpha_antiderivative(t_ref)

    def to_metadata_dict(self) -> dict[str, Any]:
        """Return JSON-serializable material table metadata and provenance."""
        return {
            "name": self.name,
            "model_type": "temperature_dependent_isotropic_piecewise_linear",
            "provenance": self.provenance,
            "is_validated_alloy_data": self.is_validated_alloy_data,
            "extrapolation_policy": self.extrapolation_policy,
            "temperature_range_k": list(self.temperature_range_k),
            "table_points": int(len(self.temperatures_k)),
            "temperatures_k": self.temperatures_k.tolist(),
            "youngs_modulus_pa": self.youngs_modulus_pa.tolist(),
            "poisson_ratio": self.poisson_ratio.tolist(),
            "thermal_expansion_per_k": self.thermal_expansion_per_k.tolist(),
            "density_kg_m3": self.density_kg_m3.tolist(),
        }


MaterialModel = IsotropicMaterial | TemperatureDependentIsotropicMaterial
