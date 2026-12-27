"""Stage 2 Milestone — One-Way Coupled 3D Advection-Diffusion Thermal PINN.

Model:
  theta_phi(X/D, Y/D, Z/D, BR) -> theta  (dimensionless temperature)

One-way coupling:
  - Frozen BRConditionedFourierPINN3D supplies (U/Uinf, V/Uinf, W/Uinf) at the
    exact transformed Anemometry temperature-wire coordinates.
  - Velocity model parameters remain frozen (requires_grad=False) and eval().
  - Governing steady dimensionless energy equation (constant effective Pe_eff):
      u* (dtheta/dX*) + v* (dtheta/dY*) + w* (dtheta/dZ*) - (1/Pe_eff) * lap(theta) = 0

Explicit assumptions & limitations:
  - Pressure work and viscous dissipation neglected (low-Mach atmospheric air,
    Ps ~ 14.4 psia, rel span 1.7-2.8%, T_pl/T_inf ~ 1.15).
  - 1/Pe_eff is a learned positive scalar representing an effective turbulent
    thermal diffusivity — NOT molecular diffusivity or a spatially varying eddy
    diffusivity tensor.
  - No dimensional constants (D, Uinf, Tinf, Tcool, Re, Pr) are fabricated.
  - Flat-plate film-cooling rig only; does NOT claim CHT or rotating HPT blade
    thermal validation.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn

from src.models.br_conditioned_pinn import BRConditionedFourierPINN3D

# Verified per-file probe-wire offsets (z/D_temperature - z/D) from thermal audit
VERIFIED_WIRE_OFFSETS_D: dict[str, float] = {
    "xTprobe centerline BR=1 - website.dat": 0.1333,
    "xTprobe centerline BR=2 - website.dat": 0.1333,
    "xTprobe xplanes BR=1 - website.dat": 0.0500,
    "xTprobe xplanes BR=2 - website.dat": 0.1333,
}


def anemometry_to_piv_thermal_coords(
    x_over_d: np.ndarray,
    y_over_d: np.ndarray,
    z_temp_over_d: np.ndarray,
) -> np.ndarray:
    """Verified right-handed transform: (X_PIV, Y_PIV, Z_PIV)_thermal = (x, z_temp, +y)_Anem."""
    return np.column_stack([x_over_d, z_temp_over_d, +y_over_d]).astype(np.float64)


def anemometry_to_piv_velocity(
    u: np.ndarray, v: np.ndarray, w: np.ndarray
) -> np.ndarray:
    """Verified velocity transform: (U, V, W)_PIV = (u, w, +v)_Anem."""
    return np.column_stack([u, w, +v]).astype(np.float64)


def freeze_velocity_model(vel_model: nn.Module) -> dict[str, torch.Tensor]:
    """Freeze all velocity parameters, switch to eval(), and return cloned hash snapshot."""
    vel_model.eval()
    snapshot: dict[str, torch.Tensor] = {}
    for name, p in vel_model.named_parameters():
        p.requires_grad_(False)
        snapshot[name] = p.detach().clone()
    return snapshot


def assert_velocity_model_unchanged(vel_model: nn.Module, snapshot: dict[str, torch.Tensor]) -> None:
    """Hard assertion verifying bit-exact preservation of frozen velocity weights."""
    for name, p in vel_model.named_parameters():
        assert not p.requires_grad, f"Velocity parameter '{name}' became trainable!"
        assert torch.equal(p.detach(), snapshot[name]), f"Velocity parameter '{name}' mutated!"


class ThermalAdvectionDiffusionPINN3D(nn.Module):
    """Spatial-only Fourier + separate BR conditioning -> dimensionless theta."""

    def __init__(
        self,
        xyz_min: np.ndarray | list[float],
        xyz_max: np.ndarray | list[float],
        br_min: float = 1.0,
        br_max: float = 2.0,
        theta_mean: float = 0.0,
        theta_std: float = 1.0,
        hidden_dim: int = 96,
        num_layers: int = 4,
        n_freqs: int = 24,
        freq_scale: float = 1.8,
        init_inv_pe: float = 0.02,
        seed: int = 42,
    ):
        super().__init__()
        xyz_min_t = torch.tensor(xyz_min, dtype=torch.float32)
        xyz_max_t = torch.tensor(xyz_max, dtype=torch.float32)
        xyz_span_t = torch.where((xyz_max_t - xyz_min_t) < 1e-12, torch.ones_like(xyz_min_t), xyz_max_t - xyz_min_t)
        self.register_buffer("xyz_min", xyz_min_t)
        self.register_buffer("xyz_span", xyz_span_t)

        br_span = max(float(br_max) - float(br_min), 1e-6)
        self.register_buffer("br_min", torch.tensor(float(br_min), dtype=torch.float32))
        self.register_buffer("br_span", torch.tensor(br_span, dtype=torch.float32))
        self.register_buffer("theta_mean", torch.tensor(float(theta_mean), dtype=torch.float32))
        self.register_buffer("theta_std", torch.tensor(max(float(theta_std), 1e-6), dtype=torch.float32))

        g = torch.Generator().manual_seed(seed)
        self.register_buffer("B", torch.randn(3, n_freqs, generator=g) * freq_scale)

        in_dim = 3 + 2 * n_freqs + 1
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.SiLU()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

        # Learnable effective turbulent inverse Peclet number (positive, softly bounded)
        self.log_inv_pe = nn.Parameter(torch.tensor(math.log(max(init_inv_pe, 1e-4)), dtype=torch.float32))

        self.model_config = {
            "xyz_min": [float(v) for v in xyz_min],
            "xyz_max": [float(v) for v in xyz_max],
            "br_min": float(br_min),
            "br_max": float(br_max),
            "theta_mean": float(theta_mean),
            "theta_std": float(theta_std),
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "n_freqs": n_freqs,
            "freq_scale": freq_scale,
            "init_inv_pe": float(init_inv_pe),
            "seed": seed,
        }

    def inv_pe_eff(self) -> torch.Tensor:
        return torch.clamp(torch.exp(self.log_inv_pe), min=1e-4, max=0.5)

    def forward(self, xyz: torch.Tensor, br: torch.Tensor) -> torch.Tensor:
        xn = 2.0 * (xyz - self.xyz_min) / self.xyz_span - 1.0
        br_n = 2.0 * (br.reshape(-1, 1) - self.br_min) / self.br_span - 1.0
        proj = xn @ self.B
        feats = torch.cat([xn, torch.sin(proj), torch.cos(proj), br_n], dim=-1)
        raw = self.net(feats).reshape(-1)
        return raw * self.theta_std + self.theta_mean

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def advection_diffusion_residual_3d(
    thermal_model: ThermalAdvectionDiffusionPINN3D,
    vel_model: BRConditionedFourierPINN3D,
    xyz: torch.Tensor,
    br: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Steady 3D dimensionless advection-diffusion residual using frozen PIV velocity."""
    with torch.no_grad():
        u, v, w = vel_model(xyz.detach(), br.detach())

    theta = thermal_model(xyz, br)
    gth = torch.autograd.grad(
        theta, xyz, grad_outputs=torch.ones_like(theta), create_graph=True, retain_graph=True
    )[0]
    lap = torch.zeros(xyz.shape[0], device=xyz.device, dtype=xyz.dtype)
    for d in range(3):
        g2 = torch.autograd.grad(
            gth[:, d], xyz, grad_outputs=torch.ones_like(gth[:, d]), create_graph=True, retain_graph=True
        )[0]
        lap = lap + g2[:, d]

    inv_pe = thermal_model.inv_pe_eff()
    resid = u * gth[:, 0] + v * gth[:, 1] + w * gth[:, 2] - inv_pe * lap
    return resid, inv_pe


def load_frozen_br_velocity_pinn(ckpt_path) -> tuple[BRConditionedFourierPINN3D, dict[str, torch.Tensor]]:
    """Load and immediately freeze the verified BR-conditioned 3D PIV velocity PINN."""
    ck = torch.load(str(ckpt_path), map_location="cpu")
    vel = BRConditionedFourierPINN3D(**ck["model_config"])
    vel.load_state_dict(ck["model_state_dict"], strict=True)
    snap = freeze_velocity_model(vel)
    return vel, snap
