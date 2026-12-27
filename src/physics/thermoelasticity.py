"""Stage 5 — 3D Linear Isotropic Thermoelastic Stress Analysis Engine.

All quantities use SI units:
  - Coordinates: x, y, z [m]
  - Displacement: u = (u_x, u_y, u_z) [m]
  - Temperature: T, T_ref [K]
  - Young's modulus: E [Pa]
  - Poisson's ratio: nu [-] (-1 < nu < 0.5)
  - Coefficient of thermal expansion: alpha_cte [1/K]
  - Stress: sigma [Pa], body force b [N/m^3]

IMPORTANT: Default properties are configurable reference superalloy constants
for analytical verification ONLY — NOT verified NASA EEE-HPT structural
material tables or FEA-validated blade stress predictions.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.physics.fluid_thermal import _divergence_3d, _grad


@dataclass(frozen=True)
class StructuralMaterialProperties:
    """Configurable linear isotropic thermoelastic material properties (SI)."""

    name: str = "Configurable_Reference_Superalloy_Not_From_Dataset"
    E: float = 2.0e11          # [Pa] Young's modulus
    nu: float = 0.30           # [-] Poisson's ratio
    alpha_cte: float = 1.3e-5  # [1/K] coefficient of thermal expansion
    T_ref: float = 293.15      # [K] stress-free reference temperature

    def validate(self) -> None:
        if self.E <= 0:
            raise ValueError("Young's modulus E must be strictly positive.")
        if not (-1.0 < self.nu < 0.5):
            raise ValueError("Poisson's ratio nu must satisfy -1 < nu < 0.5.")
        if self.alpha_cte < 0:
            raise ValueError("Thermal expansion coefficient alpha_cte must be non-negative.")

    @property
    def lame_mu(self) -> float:
        """Shear modulus G = E / (2*(1 + nu)) [Pa]."""
        return self.E / (2.0 * (1.0 + self.nu))

    @property
    def lame_lambda(self) -> float:
        """First Lame parameter lambda = E*nu / ((1+nu)*(1-2*nu)) [Pa]."""
        return (self.E * self.nu) / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu))


def compute_thermoelastic_stress(
    coords: torch.Tensor,
    u_x: torch.Tensor,
    u_y: torch.Tensor,
    u_z: torch.Tensor,
    T: torch.Tensor,
    mat: StructuralMaterialProperties,
) -> dict[str, torch.Tensor]:
    """Compute small-strain tensor, thermal strain, Cauchy stress, and von Mises stress."""
    mat.validate()
    ux, uy, uz = u_x.reshape(-1), u_y.reshape(-1), u_z.reshape(-1)
    T_s = T.reshape(-1)

    gux = _grad(ux, coords)
    guy = _grad(uy, coords)
    guz = _grad(uz, coords)

    # Total small strain components
    eps_xx = gux[:, 0]
    eps_yy = guy[:, 1]
    eps_zz = guz[:, 2]
    eps_xy = 0.5 * (gux[:, 1] + guy[:, 0])
    eps_xz = 0.5 * (gux[:, 2] + guz[:, 0])
    eps_yz = 0.5 * (guy[:, 2] + guz[:, 1])

    # Isotropic thermal strain: alpha * (T - T_ref) * I
    eps_th = mat.alpha_cte * (T_s - mat.T_ref)
    el_xx = eps_xx - eps_th
    el_yy = eps_yy - eps_th
    el_zz = eps_zz - eps_th
    el_trace = el_xx + el_yy + el_zz

    lam, mu = mat.lame_lambda, mat.lame_mu
    sig_xx = lam * el_trace + 2.0 * mu * el_xx
    sig_yy = lam * el_trace + 2.0 * mu * el_yy
    sig_zz = lam * el_trace + 2.0 * mu * el_zz
    sig_xy = 2.0 * mu * eps_xy
    sig_xz = 2.0 * mu * eps_xz
    sig_yz = 2.0 * mu * eps_yz

    # Von Mises equivalent stress
    vm_sq = 0.5 * (
        (sig_xx - sig_yy) ** 2
        + (sig_yy - sig_zz) ** 2
        + (sig_zz - sig_xx) ** 2
    ) + 3.0 * (sig_xy ** 2 + sig_xz ** 2 + sig_yz ** 2)
    von_mises = torch.sqrt(torch.clamp(vm_sq, min=0.0))

    return {
        "eps_thermal": eps_th,
        "sigma_xx": sig_xx,
        "sigma_yy": sig_yy,
        "sigma_zz": sig_zz,
        "sigma_xy": sig_xy,
        "sigma_xz": sig_xz,
        "sigma_yz": sig_yz,
        "von_mises": von_mises,
    }


def equilibrium_residuals(
    coords: torch.Tensor,
    stress: dict[str, torch.Tensor],
    body_force: tuple[float, float, float] = (0.0, 0.0, 0.0),
    stress_scale: float = 1.0,
    L_ref: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Dimensionless Navier-Cauchy equilibrium: (div(sigma) + b) / (stress_scale / L_ref) = 0."""
    denom = max(stress_scale / max(L_ref, 1e-12), 1e-12)
    bx, by, bz = body_force
    eq_x = _divergence_3d(stress["sigma_xx"], stress["sigma_xy"], stress["sigma_xz"], coords) + bx
    eq_y = _divergence_3d(stress["sigma_xy"], stress["sigma_yy"], stress["sigma_yz"], coords) + by
    eq_z = _divergence_3d(stress["sigma_xz"], stress["sigma_yz"], stress["sigma_zz"], coords) + bz
    return {"eq_x": eq_x / denom, "eq_y": eq_y / denom, "eq_z": eq_z / denom}
