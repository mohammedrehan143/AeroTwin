"""Stage 2 Milestone — Blowing-Ratio (BR) Conditioned Multi-Regime 3D Velocity PINN.

Extends the established FourierFilmCooling3DPINN architecture from:
  (X/D, Y/D, Z/D)     -> (U/Uinf, V/Uinf, W/Uinf)
to:
  (X/D, Y/D, Z/D, BR) -> (U/Uinf, V/Uinf, W/Uinf)

Design guarantees:
  - Fourier positional encoding is applied STRICTLY to spatial coordinates
    (X/D, Y/D, Z/D). Blowing ratio BR is an operating-condition input scaled
    linearly to [-1, +1] and concatenated alongside spatial features (never
    mixed into spatial frequencies).
  - 3D continuity residual dU*/dX* + dV*/dY* + dW*/dZ* = 0 differentiates
    STRICTLY with respect to spatial coordinates (X/D, Y/D, Z/D), holding BR fixed.
  - Existing non-conditioned models and checkpoints remain untouched.

NOTE: Flat-plate 3-hole film-cooling velocity only — does NOT predict temperature,
pressure, or rotating EEE-HPT turbine-blade flow. Intermediate BR values (e.g., 1.5)
are NOT experimentally validated by two-point (BR=1, BR=2) training alone.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class BRConditionedFourierPINN3D(nn.Module):
    """Maps spatial (X/D, Y/D, Z/D) + operating condition BR -> (U/Uinf, V/Uinf, W/Uinf)."""

    def __init__(
        self,
        xyz_min: np.ndarray | list[float],
        xyz_max: np.ndarray | list[float],
        br_min: float,
        br_max: float,
        mean_uvw: np.ndarray | list[float],
        std_uvw: np.ndarray | list[float],
        hidden_dim: int = 128,
        num_layers: int = 5,
        n_freqs: int = 32,
        freq_scale: float = 2.0,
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

        self.register_buffer("m_uvw", torch.tensor(mean_uvw, dtype=torch.float32))
        self.register_buffer("s_uvw", torch.tensor(std_uvw, dtype=torch.float32))

        # Spatial Fourier matrix operates ONLY on 3D spatial coords (X/D, Y/D, Z/D)
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("B", torch.randn(3, n_freqs, generator=g) * freq_scale)

        in_dim = 3 + 2 * n_freqs + 1  # spatial (3) + Fourier (2*n_freqs) + br_norm (1)
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.SiLU()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])
        layers.append(nn.Linear(hidden_dim, 3))
        self.net = nn.Sequential(*layers)

        self.model_config = {
            "xyz_min": [float(v) for v in xyz_min],
            "xyz_max": [float(v) for v in xyz_max],
            "br_min": float(br_min),
            "br_max": float(br_max),
            "mean_uvw": [float(v) for v in mean_uvw],
            "std_uvw": [float(v) for v in std_uvw],
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "n_freqs": n_freqs,
            "freq_scale": freq_scale,
            "seed": seed,
        }

    def forward(
        self, xyz: torch.Tensor, br: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass keeping xyz (N,3) and operating condition br (N,) or (N,1) separate."""
        xn = 2.0 * (xyz - self.xyz_min) / self.xyz_span - 1.0
        br_col = br.reshape(-1, 1)
        br_n = 2.0 * (br_col - self.br_min) / self.br_span - 1.0
        proj = xn @ self.B
        feats = torch.cat([xn, torch.sin(proj), torch.cos(proj), br_n], dim=-1)
        raw = self.net(feats)
        u = raw[:, 0] * self.s_uvw[0] + self.m_uvw[0]
        v = raw[:, 1] * self.s_uvw[1] + self.m_uvw[1]
        w = raw[:, 2] * self.s_uvw[2] + self.m_uvw[2]
        return u, v, w

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def continuity_3d_residual_br(
    model: BRConditionedFourierPINN3D, xyz: torch.Tensor, br: torch.Tensor
) -> torch.Tensor:
    """Exact 3D spatial continuity dU*/dX* + dV*/dY* + dW*/dZ* holding BR fixed."""
    u, v, w = model(xyz, br)
    gu = torch.autograd.grad(u, xyz, torch.ones_like(u), create_graph=True, retain_graph=True)[0]
    gv = torch.autograd.grad(v, xyz, torch.ones_like(v), create_graph=True, retain_graph=True)[0]
    gw = torch.autograd.grad(w, xyz, torch.ones_like(w), create_graph=True, retain_graph=True)[0]
    return gu[:, 0] + gv[:, 1] + gw[:, 2]
