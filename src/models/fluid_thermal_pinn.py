"""Stage 2 — Coupled Fluid-Thermal Physics-Informed Neural Network.

New versioned model architecture living alongside (never replacing)
ThermalPINN v2 and Phase 9 KNN/MLP models.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.physics.fluid_thermal import ReferenceScales, Regime


class FluidThermalPINN(nn.Module):
    """Maps physical (x, y, z, t) [m, s] -> physical (u, v, w, p, T[, rho]) in SI.

    Internal inputs are scaled linearly to [-1, 1] using domain bounds so the
    autograd chain rule propagates exact physical derivatives with respect to
    the input coordinates tensor `coords` (requires_grad=True).
    """

    def __init__(
        self,
        coords_min: tuple[float, float, float, float],
        coords_max: tuple[float, float, float, float],
        scales: ReferenceScales | None = None,
        regime: Regime = "incompressible",
        hidden_dim: int = 64,
        num_hidden_layers: int = 4,
        activation: str = "tanh",
    ):
        super().__init__()
        if regime not in ("incompressible", "compressible"):
            raise ValueError(f"Unsupported regime '{regime}'.")
        self.regime: Regime = regime
        self.scales = scales or ReferenceScales()
        self.scales.validate()
        self.out_dim = 5 if regime == "incompressible" else 6

        c_min = torch.tensor(coords_min, dtype=torch.float32)
        c_max = torch.tensor(coords_max, dtype=torch.float32)
        c_span = torch.where((c_max - c_min) < 1e-12, torch.ones_like(c_min), c_max - c_min)
        self.register_buffer("c_min", c_min)
        self.register_buffer("c_span", c_span)

        act_cls: type[nn.Module] = nn.Tanh if activation.lower() == "tanh" else nn.SiLU
        layers: list[nn.Module] = [nn.Linear(4, hidden_dim), act_cls()]
        for _ in range(num_hidden_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), act_cls()])
        layers.append(nn.Linear(hidden_dim, self.out_dim))
        self.net = nn.Sequential(*layers)

        self.model_config = {
            "coords_min": list(coords_min),
            "coords_max": list(coords_max),
            "regime": regime,
            "hidden_dim": hidden_dim,
            "num_hidden_layers": num_hidden_layers,
            "activation": activation,
        }

    def forward(self, coords: torch.Tensor) -> dict[str, torch.Tensor]:
        x_norm = 2.0 * (coords - self.c_min) / self.c_span - 1.0
        raw = self.net(x_norm)
        out = {
            "u": raw[:, 0] * self.scales.U_ref,
            "v": raw[:, 1] * self.scales.U_ref,
            "w": raw[:, 2] * self.scales.U_ref,
            "p": raw[:, 3] * self.scales.p_ref,
            "T": raw[:, 4] * self.scales.T_ref,
        }
        if self.regime == "compressible":
            out["rho"] = raw[:, 5] * self.scales.rho_ref
        return out

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
