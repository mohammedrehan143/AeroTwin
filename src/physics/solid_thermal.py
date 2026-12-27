"""Stage 4 — 3D Solid-Blade Heat Conduction & Conjugate Heat Transfer (CHT) Engine.

All quantities use SI units:
  - Coordinates: x, y, z [m], time t [s]
  - Temperature: T_s, T_f [K]
  - Density:     rho_s [kg/m^3]
  - Specific heat: cp_s [J/(kg*K)]
  - Thermal conductivity: k_s, k_f [W/(m*K)]
  - Volumetric heat source: Q_s [W/m^3]

IMPORTANT: Default material properties represent configurable reference superalloy
constants for mathematical verification ONLY — NOT verified NASA EEE-HPT blade
alloy tables. No volumetric solid mesh exists in the NASA archives.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.physics.fluid_thermal import _grad, _spatial_laplacian


@dataclass(frozen=True)
class SolidMaterialProperties:
    """Configurable solid-blade thermal properties (SI units)."""

    name: str = "Configurable_Reference_Superalloy_Not_From_Dataset"
    rho_s: float = 8190.0    # [kg/m^3]
    cp_s: float = 435.0      # [J/(kg*K)]
    k_s: float = 21.0        # [W/(m*K)]

    @property
    def alpha(self) -> float:
        """Thermal diffusivity k_s / (rho_s * cp_s) [m^2/s]."""
        return self.k_s / (self.rho_s * self.cp_s)

    def validate(self) -> None:
        if self.rho_s <= 0 or self.cp_s <= 0 or self.k_s <= 0:
            raise ValueError("Solid material properties (rho_s, cp_s, k_s) must be strictly positive.")


def solid_conduction_residual(
    coords: torch.Tensor,
    T_s: torch.Tensor,
    mat: SolidMaterialProperties,
    L_ref: float = 1.0,
    T_ref: float = 1.0,
    t_ref: float = 1.0,
    heat_source: torch.Tensor | None = None,
    transient: bool = True,
) -> torch.Tensor:
    """Dimensionless residual of rho_s * cp_s * dT_s/dt - k_s * lap(T_s) - Q_s = 0."""
    mat.validate()
    if L_ref <= 0 or T_ref <= 0 or t_ref <= 0:
        raise ValueError("Reference scales (L_ref, T_ref, t_ref) must be strictly positive.")
    T_flat = T_s.reshape(-1)
    q_s = torch.zeros_like(T_flat) if heat_source is None else heat_source.reshape(-1)
    gT, lap_T = _spatial_laplacian(T_flat, coords)
    dT_dt = gT[:, 3] if transient else torch.zeros_like(T_flat)
    resid = mat.rho_s * mat.cp_s * dT_dt - mat.k_s * lap_T - q_s
    scale = max(
        mat.k_s * T_ref / (L_ref ** 2),
        (mat.rho_s * mat.cp_s * T_ref / t_ref) if transient else 0.0,
    )
    return resid / scale


def cht_interface_residuals(
    coords_f: torch.Tensor,
    T_f: torch.Tensor,
    coords_s: torch.Tensor,
    T_s: torch.Tensor,
    normals: torch.Tensor,
    k_f: float,
    k_s: float,
    T_ref: float = 1.0,
    q_ref: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Conjugate heat-transfer continuity residuals at fluid-solid interface.

    Enforces:
      - Temperature continuity: T_f - T_s = 0
      - Normal heat-flux continuity: -k_f (grad T_f . n) + k_s (grad T_s . n) = 0
    """
    if k_f <= 0 or k_s <= 0 or T_ref <= 0 or q_ref <= 0:
        raise ValueError("k_f, k_s, T_ref, and q_ref must be strictly positive.")
    n_hat = normals / torch.clamp(torch.linalg.norm(normals, dim=1, keepdim=True), min=1e-12)
    gTf = _grad(T_f.reshape(-1), coords_f)[:, :3]
    gTs = _grad(T_s.reshape(-1), coords_s)[:, :3]
    q_f = -k_f * torch.sum(gTf * n_hat, dim=1)
    q_s = -k_s * torch.sum(gTs * n_hat, dim=1)
    return {
        "temperature_continuity": (T_f.reshape(-1) - T_s.reshape(-1)) / T_ref,
        "flux_continuity": (q_f - q_s) / q_ref,
    }


def convective_robin_bc_residual(
    coords_s: torch.Tensor,
    T_s: torch.Tensor,
    normals_outward: torch.Tensor,
    h_conv: float,
    T_gas: torch.Tensor | float,
    k_s: float,
    q_ref: float = 1.0,
) -> torch.Tensor:
    """Convective Robin BC: -k_s (grad T_s . n_out) - h * (T_s - T_gas) = 0."""
    if h_conv < 0 or k_s <= 0 or q_ref <= 0:
        raise ValueError("Invalid convective BC parameters.")
    n_hat = normals_outward / torch.clamp(torch.linalg.norm(normals_outward, dim=1, keepdim=True), min=1e-12)
    gTs = _grad(T_s.reshape(-1), coords_s)[:, :3]
    q_cond = -k_s * torch.sum(gTs * n_hat, dim=1)
    q_conv = h_conv * (T_s.reshape(-1) - T_gas)
    return (q_cond - q_conv) / q_ref
