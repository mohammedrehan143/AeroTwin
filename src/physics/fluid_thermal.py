"""Stage 2 — Physics-Informed Fluid Flow & Thermal Energy Governing Equations.

All quantities use SI units unless explicitly normalized by ReferenceScales:
  - Coordinates: x, y, z [m], time t [s]
  - Velocity:    u, v, w [m/s]
  - Pressure:    p [Pa]
  - Temperature: T [K]
  - Density:     rho [kg/m^3]
  - Viscosity:   mu [Pa*s]
  - Heat cap.:   cp [J/(kg*K)], cv [J/(kg*K)]
  - Thermal cond.: k [W/(m*K)]
  - Specific gas constant: R_s [J/(kg*K)]

Regimes supported:
  1. "incompressible": continuity (div u = 0), momentum (Navier-Stokes),
     and fluid energy advection-diffusion. Intended for analytical benchmarks
     and low-Mach verification — NOT valid for high-pressure-ratio (7.65:1)
     NASA EEE-HPT flow.
  2. "compressible": conservative/non-conservative compressible continuity,
     momentum (with viscous stress divergence), internal/enthalpy energy equation
     with pressure-work term, and ideal-gas EOS p = rho * R_s * T.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch

Regime = Literal["incompressible", "compressible"]


@dataclass(frozen=True)
class FluidProperties:
    """Configurable fluid properties in SI units.

    Default values represent dry air / hot turbine-gas reference constants
    for analytical and formulation verification only — NOT measured NASA
    EEE-HPT working-fluid property tables.
    """

    name: str = "Configurable_Reference_Air_Gas"
    rho_ref: float = 1.0          # [kg/m^3] reference density (incompressible constant rho)
    mu: float = 1.8e-5            # [Pa*s] dynamic viscosity
    cp: float = 1005.0            # [J/(kg*K)] specific heat at constant pressure
    k: float = 0.026              # [W/(m*K)] thermal conductivity
    R_s: float = 287.058          # [J/(kg*K)] specific gas constant (dry air reference)
    gravity: tuple[float, float, float] = (0.0, 0.0, 0.0)  # [m/s^2]

    @property
    def cv(self) -> float:
        return self.cp - self.R_s

    @property
    def gamma(self) -> float:
        return self.cp / self.cv

    @property
    def prandtl(self) -> float:
        return (self.mu * self.cp) / self.k

    def validate(self) -> None:
        if self.rho_ref <= 0 or self.mu <= 0 or self.cp <= 0 or self.k <= 0 or self.R_s <= 0:
            raise ValueError("All fluid properties (rho_ref, mu, cp, k, R_s) must be strictly positive.")
        if self.cp <= self.R_s:
            raise ValueError("Specific heat cp must exceed specific gas constant R_s (so cv > 0).")


@dataclass(frozen=True)
class ReferenceScales:
    """Characteristic scales for nondimensionalizing PDE residuals to O(1)."""

    L_ref: float = 1.0       # [m]
    U_ref: float = 1.0       # [m/s]
    T_ref: float = 1.0       # [K]
    p_ref: float = 1.0       # [Pa]
    rho_ref: float = 1.0     # [kg/m^3]
    t_ref: float = 1.0       # [s]

    def validate(self) -> None:
        vals = (self.L_ref, self.U_ref, self.T_ref, self.p_ref, self.rho_ref, self.t_ref)
        if any(v <= 0 for v in vals):
            raise ValueError("All ReferenceScales must be strictly positive.")

    @property
    def mom_scale(self) -> float:
        """Characteristic momentum-equation scale [kg/(m^2*s^2)] = [Pa/m]."""
        return max(self.rho_ref * (self.U_ref ** 2) / self.L_ref, self.p_ref / self.L_ref)

    @property
    def cont_incomp_scale(self) -> float:
        """Characteristic incompressible continuity scale [1/s]."""
        return self.U_ref / self.L_ref

    @property
    def cont_comp_scale(self) -> float:
        """Characteristic compressible continuity scale [kg/(m^3*s)]."""
        return max(self.rho_ref * self.U_ref / self.L_ref, self.rho_ref / self.t_ref)


def _grad(scalar: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Exact first derivatives d(scalar)/d(x, y, z, t) via PyTorch autograd."""
    if scalar.ndim == 2 and scalar.shape[1] == 1:
        scalar = scalar[:, 0]
    if not scalar.requires_grad:
        return torch.zeros_like(coords)
    g = torch.autograd.grad(
        scalar,
        coords,
        grad_outputs=torch.ones_like(scalar),
        create_graph=True,
        retain_graph=True,
        allow_unused=True,
    )[0]
    return torch.zeros_like(coords) if g is None else g


def _spatial_laplacian(scalar: torch.Tensor, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (first_grads[:, :4], spatial_laplacian d2/dx2 + d2/dy2 + d2/dz2)."""
    g = _grad(scalar, coords)
    lap = torch.zeros(coords.shape[0], device=coords.device, dtype=coords.dtype)
    if not g.requires_grad:
        return g, lap
    for dim in range(3):
        if not g[:, dim].requires_grad:
            continue
        g2 = torch.autograd.grad(
            g[:, dim],
            coords,
            grad_outputs=torch.ones_like(g[:, dim]),
            create_graph=True,
            retain_graph=True,
            allow_unused=True,
        )[0]
        if g2 is not None:
            lap = lap + g2[:, dim]
    return g, lap


def _divergence_3d(
    fx: torch.Tensor, fy: torch.Tensor, fz: torch.Tensor, coords: torch.Tensor
) -> torch.Tensor:
    """Exact 3D spatial divergence dfx/dx + dfy/dy + dfz/dz."""
    gx = _grad(fx, coords)
    gy = _grad(fy, coords)
    gz = _grad(fz, coords)
    return gx[:, 0] + gy[:, 1] + gz[:, 2]


def incompressible_residuals(
    coords: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    p: torch.Tensor,
    T: torch.Tensor,
    props: FluidProperties,
    scales: ReferenceScales,
    heat_source: torch.Tensor | None = None,
    transient: bool = True,
) -> dict[str, torch.Tensor]:
    """Compute dimensionless incompressible continuity, momentum, and energy residuals.

    coords: (N, 4) tensor with requires_grad=True representing [x, y, z, t] in SI.
    u, v, w, p, T: (N,) or (N, 1) tensors in SI.
    """
    props.validate()
    scales.validate()

    u_s, v_s, w_s = u.reshape(-1), v.reshape(-1), w.reshape(-1)
    p_s, T_s = p.reshape(-1), T.reshape(-1)
    q_s = torch.zeros_like(T_s) if heat_source is None else heat_source.reshape(-1)

    gu, lap_u = _spatial_laplacian(u_s, coords)
    gv, lap_v = _spatial_laplacian(v_s, coords)
    gw, lap_w = _spatial_laplacian(w_s, coords)
    gp = _grad(p_s, coords)
    gT, lap_T = _spatial_laplacian(T_s, coords)

    div_u = gu[:, 0] + gv[:, 1] + gw[:, 2]

    rho = props.rho_ref
    mu = props.mu
    gx_b, gy_b, gz_b = props.gravity

    adv_u = u_s * gu[:, 0] + v_s * gu[:, 1] + w_s * gu[:, 2]
    adv_v = u_s * gv[:, 0] + v_s * gv[:, 1] + w_s * gv[:, 2]
    adv_w = u_s * gw[:, 0] + v_s * gw[:, 1] + w_s * gw[:, 2]

    du_dt = gu[:, 3] if transient else torch.zeros_like(u_s)
    dv_dt = gv[:, 3] if transient else torch.zeros_like(v_s)
    dw_dt = gw[:, 3] if transient else torch.zeros_like(w_s)
    dT_dt = gT[:, 3] if transient else torch.zeros_like(T_s)

    mom_x = rho * (du_dt + adv_u) + gp[:, 0] - mu * lap_u - rho * gx_b
    mom_y = rho * (dv_dt + adv_v) + gp[:, 1] - mu * lap_v - rho * gy_b
    mom_z = rho * (dw_dt + adv_w) + gp[:, 2] - mu * lap_w - rho * gz_b

    adv_T = u_s * gT[:, 0] + v_s * gT[:, 1] + w_s * gT[:, 2]
    energy = rho * props.cp * (dT_dt + adv_T) - props.k * lap_T - q_s

    energy_scale = max(
        rho * props.cp * scales.U_ref * scales.T_ref / scales.L_ref,
        props.k * scales.T_ref / (scales.L_ref ** 2),
    )

    return {
        "continuity": div_u / scales.cont_incomp_scale,
        "momentum_x": mom_x / scales.mom_scale,
        "momentum_y": mom_y / scales.mom_scale,
        "momentum_z": mom_z / scales.mom_scale,
        "energy": energy / energy_scale,
    }


def compressible_residuals(
    coords: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    p: torch.Tensor,
    T: torch.Tensor,
    rho: torch.Tensor,
    props: FluidProperties,
    scales: ReferenceScales,
    heat_source: torch.Tensor | None = None,
    transient: bool = True,
) -> dict[str, torch.Tensor]:
    """Compute dimensionless compressible continuity, momentum, energy & ideal-gas EOS residuals.

    Uses Stokes' hypothesis (bulk viscosity = 0) with constant reference mu, cp, k, R_s:
      - Continuity: d(rho)/dt + div(rho * u) = 0
      - Momentum:   rho * (du/dt + (u . grad) u) + grad(p) - div(tau) - rho * g = 0
      - Energy:     rho * cv * (dT/dt + u . grad(T)) + p * div(u) - k * lap(T) - Q = 0
                    (viscous dissipation Phi omitted when negligible; documented assumption)
      - EOS:        p - rho * R_s * T = 0
    """
    props.validate()
    scales.validate()

    u_s, v_s, w_s = u.reshape(-1), v.reshape(-1), w.reshape(-1)
    p_s, T_s, rho_s = p.reshape(-1), T.reshape(-1), rho.reshape(-1)
    q_s = torch.zeros_like(T_s) if heat_source is None else heat_source.reshape(-1)

    gu, _ = _spatial_laplacian(u_s, coords)
    gv, _ = _spatial_laplacian(v_s, coords)
    gw, _ = _spatial_laplacian(w_s, coords)
    gp = _grad(p_s, coords)
    grho = _grad(rho_s, coords)
    gT, lap_T = _spatial_laplacian(T_s, coords)

    div_u = gu[:, 0] + gv[:, 1] + gw[:, 2]

    # Continuity: d(rho)/dt + div(rho * u)
    drho_dt = grho[:, 3] if transient else torch.zeros_like(rho_s)
    div_rhou = _divergence_3d(rho_s * u_s, rho_s * v_s, rho_s * w_s, coords)
    cont = drho_dt + div_rhou

    # Compressible Newtonian viscous stress tensor (Stokes' hypothesis)
    mu = props.mu
    tau_xx = mu * (2.0 * gu[:, 0] - (2.0 / 3.0) * div_u)
    tau_yy = mu * (2.0 * gv[:, 1] - (2.0 / 3.0) * div_u)
    tau_zz = mu * (2.0 * gw[:, 2] - (2.0 / 3.0) * div_u)
    tau_xy = mu * (gu[:, 1] + gv[:, 0])
    tau_xz = mu * (gu[:, 2] + gw[:, 0])
    tau_yz = mu * (gv[:, 2] + gw[:, 1])

    div_tau_x = _divergence_3d(tau_xx, tau_xy, tau_xz, coords)
    div_tau_y = _divergence_3d(tau_xy, tau_yy, tau_yz, coords)
    div_tau_z = _divergence_3d(tau_xz, tau_yz, tau_zz, coords)

    du_dt = gu[:, 3] if transient else torch.zeros_like(u_s)
    dv_dt = gv[:, 3] if transient else torch.zeros_like(v_s)
    dw_dt = gw[:, 3] if transient else torch.zeros_like(w_s)
    dT_dt = gT[:, 3] if transient else torch.zeros_like(T_s)

    adv_u = u_s * gu[:, 0] + v_s * gu[:, 1] + w_s * gu[:, 2]
    adv_v = u_s * gv[:, 0] + v_s * gv[:, 1] + w_s * gv[:, 2]
    adv_w = u_s * gw[:, 0] + v_s * gw[:, 1] + w_s * gw[:, 2]
    gx_b, gy_b, gz_b = props.gravity

    mom_x = rho_s * (du_dt + adv_u) + gp[:, 0] - div_tau_x - rho_s * gx_b
    mom_y = rho_s * (dv_dt + adv_v) + gp[:, 1] - div_tau_y - rho_s * gy_b
    mom_z = rho_s * (dw_dt + adv_w) + gp[:, 2] - div_tau_z - rho_s * gz_b

    adv_T = u_s * gT[:, 0] + v_s * gT[:, 1] + w_s * gT[:, 2]
    energy = rho_s * props.cv * (dT_dt + adv_T) + p_s * div_u - props.k * lap_T - q_s
    eos = p_s - rho_s * props.R_s * T_s

    energy_scale = max(
        scales.rho_ref * props.cv * scales.U_ref * scales.T_ref / scales.L_ref,
        scales.p_ref * scales.U_ref / scales.L_ref,
        props.k * scales.T_ref / (scales.L_ref ** 2),
    )

    return {
        "continuity": cont / scales.cont_comp_scale,
        "momentum_x": mom_x / scales.mom_scale,
        "momentum_y": mom_y / scales.mom_scale,
        "momentum_z": mom_z / scales.mom_scale,
        "energy": energy / energy_scale,
        "eos": eos / scales.p_ref,
    }


def adiabatic_wall_residual(
    coords: torch.Tensor, T: torch.Tensor, normals: torch.Tensor, T_scale: float = 1.0
) -> torch.Tensor:
    """Normal temperature gradient residual (grad T . n) / T_scale for adiabatic walls."""
    gT = _grad(T.reshape(-1), coords)[:, :3]
    n_norm = normals / torch.clamp(torch.linalg.norm(normals, dim=1, keepdim=True), min=1e-12)
    return torch.sum(gT * n_norm, dim=1) / max(T_scale, 1e-12)


@dataclass
class LossWeights:
    """Explicit, documented multi-component PINN loss weights."""

    data: float = 1.0
    continuity: float = 1.0
    momentum: float = 1.0
    energy: float = 1.0
    eos: float = 1.0
    boundary: float = 1.0


@dataclass
class FluidThermalPINNLoss:
    """Logs each physics/data/boundary loss component independently."""

    weights: LossWeights = field(default_factory=LossWeights)

    def combine(
        self,
        residuals: dict[str, torch.Tensor],
        data_loss: torch.Tensor | None = None,
        boundary_loss: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        zero = next(iter(residuals.values())).new_tensor(0.0)
        l_data = zero if data_loss is None else data_loss
        l_cont = torch.mean(residuals["continuity"] ** 2)
        l_mom = (
            torch.mean(residuals["momentum_x"] ** 2)
            + torch.mean(residuals["momentum_y"] ** 2)
            + torch.mean(residuals["momentum_z"] ** 2)
        ) / 3.0
        l_energy = torch.mean(residuals["energy"] ** 2)
        l_eos = torch.mean(residuals["eos"] ** 2) if "eos" in residuals else zero
        l_bc = zero if boundary_loss is None else boundary_loss

        total = (
            self.weights.data * l_data
            + self.weights.continuity * l_cont
            + self.weights.momentum * l_mom
            + self.weights.energy * l_energy
            + self.weights.eos * l_eos
            + self.weights.boundary * l_bc
        )
        metrics = {
            "total": float(total.detach().item()),
            "data": float(l_data.detach().item()),
            "continuity": float(l_cont.detach().item()),
            "momentum": float(l_mom.detach().item()),
            "energy": float(l_energy.detach().item()),
            "eos": float(l_eos.detach().item()),
            "boundary": float(l_bc.detach().item()),
        }
        return total, metrics
