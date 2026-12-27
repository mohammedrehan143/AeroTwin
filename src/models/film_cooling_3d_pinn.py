"""Stage 2 Continuation — Full 3D Volumetric Film-Cooling Velocity PINN.

Designed specifically for the real NASA 3-hole film-cooling 3D PIV dataset
(PIV_data.zip: 25 x 72 x 140 = 252,000 voxels, X/D streamwise, Y/D wall-normal,
Z/D spanwise).

Governing physics (dimensionless, steady, incompressible approximation):
  1. Full 3D continuity (NO omitted out-of-plane derivative!):
       dU*/dX* + dV*/dY* + dW*/dZ* = 0
  2. Optional steady 3D momentum with latent kinematic pressure p*(X*,Y*,Z*)
     and effective eddy viscosity 1/Re_eff (clearly documented as a modelled
     turbulent closure; latent p* is UNVALIDATED without direct pressure labels):
       (U* . grad) U* + grad(p*) - (1/Re_eff) * lap(U*) = 0

NOTE: This models a flat-plate 3-hole film-cooling jet rig — it must NOT be
presented as a validated 3D rotating EEE-HPT turbine blade model.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _grad3(scalar: torch.Tensor, xyz: torch.Tensor) -> torch.Tensor:
    g = torch.autograd.grad(
        scalar,
        xyz,
        grad_outputs=torch.ones_like(scalar),
        create_graph=True,
        retain_graph=True,
    )[0]
    return g


def _lap3(scalar: torch.Tensor, xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    g = _grad3(scalar, xyz)
    lap = torch.zeros(xyz.shape[0], device=xyz.device, dtype=xyz.dtype)
    for d in range(3):
        g2 = torch.autograd.grad(
            g[:, d],
            xyz,
            grad_outputs=torch.ones_like(g[:, d]),
            create_graph=True,
            retain_graph=True,
        )[0]
        lap = lap + g2[:, d]
    return g, lap


class FilmCooling3DPINN(nn.Module):
    """Maps normalized 3D coords (X/D, Y/D, Z/D) -> (U/Uinf, V/Uinf, W/Uinf, p*_latent)."""

    def __init__(
        self,
        xyz_min: tuple[float, float, float],
        xyz_max: tuple[float, float, float],
        hidden_dim: int = 96,
        num_layers: int = 5,
        activation: str = "tanh",
    ):
        super().__init__()
        c_min = torch.tensor(xyz_min, dtype=torch.float32)
        c_max = torch.tensor(xyz_max, dtype=torch.float32)
        c_span = torch.where((c_max - c_min) < 1e-12, torch.ones_like(c_min), c_max - c_min)
        self.register_buffer("c_min", c_min)
        self.register_buffer("c_span", c_span)

        act_cls: type[nn.Module] = nn.Tanh if activation.lower() == "tanh" else nn.SiLU
        layers: list[nn.Module] = [nn.Linear(3, hidden_dim), act_cls()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), act_cls()])
        layers.append(nn.Linear(hidden_dim, 4))
        self.net = nn.Sequential(*layers)

        self.model_config = {
            "xyz_min": list(xyz_min),
            "xyz_max": list(xyz_max),
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "activation": activation,
        }

    def forward(self, xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xn = 2.0 * (xyz - self.c_min) / self.c_span - 1.0
        raw = self.net(xn)
        return raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def continuity_3d_residual(
    model: FilmCooling3DPINN, xyz: torch.Tensor
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Compute exact full 3D continuity residual dU*/dX* + dV*/dY* + dW*/dZ*."""
    u, v, w, p = model(xyz)
    gu = _grad3(u, xyz)
    gv = _grad3(v, xyz)
    gw = _grad3(w, xyz)
    div = gu[:, 0] + gv[:, 1] + gw[:, 2]
    return div, (u, v, w, p)


def navier_stokes_3d_residuals(
    model: FilmCooling3DPINN,
    xyz: torch.Tensor,
    inv_re_eff: float = 0.01,
) -> dict[str, torch.Tensor]:
    """Full 3D incompressible continuity + steady momentum residuals (latent p*)."""
    u, v, w, p = model(xyz)
    gu, lu = _lap3(u, xyz)
    gv, lv = _lap3(v, xyz)
    gw, lw = _lap3(w, xyz)
    gp = _grad3(p, xyz)

    div = gu[:, 0] + gv[:, 1] + gw[:, 2]
    mom_x = u * gu[:, 0] + v * gu[:, 1] + w * gu[:, 2] + gp[:, 0] - inv_re_eff * lu
    mom_y = u * gv[:, 0] + v * gv[:, 1] + w * gv[:, 2] + gp[:, 1] - inv_re_eff * lv
    mom_z = u * gw[:, 0] + v * gw[:, 1] + w * gw[:, 2] + gp[:, 2] - inv_re_eff * lw
    return {
        "continuity": div,
        "momentum_x": mom_x,
        "momentum_y": mom_y,
        "momentum_z": mom_z,
    }
