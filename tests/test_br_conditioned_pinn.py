"""Unit tests for BRConditionedFourierPINN3D (spatial-only Fourier & 3D continuity)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.br_conditioned_pinn import (  # noqa: E402
    BRConditionedFourierPINN3D,
    continuity_3d_residual_br,
)


def test_br_conditioned_shapes_and_differentiability():
    model = BRConditionedFourierPINN3D(
        xyz_min=[-2.0, 0.0, -5.0],
        xyz_max=[7.3, 5.3, 5.2],
        br_min=1.0,
        br_max=2.0,
        mean_uvw=[1.0, 0.0, 0.0],
        std_uvw=[0.2, 0.1, 0.06],
        hidden_dim=32,
        num_layers=3,
        n_freqs=8,
    )
    xyz = torch.rand(16, 3, requires_grad=True)
    br = torch.full((16,), 1.5)
    u, v, w = model(xyz, br)
    assert u.shape == v.shape == w.shape == (16,)
    assert torch.all(torch.isfinite(u)) and torch.all(torch.isfinite(v)) and torch.all(torch.isfinite(w))

    div = continuity_3d_residual_br(model, xyz, br)
    assert div.shape == (16,)
    assert torch.all(torch.isfinite(div))

    # BR must affect output when varied at identical spatial coords
    u1, v1, w1 = model(xyz.detach(), torch.full((16,), 1.0))
    u2, v2, w2 = model(xyz.detach(), torch.full((16,), 2.0))
    assert float((u2 - u1).abs().max().item()) > 1e-6

    # Checkpoint reload exactness
    reloaded = BRConditionedFourierPINN3D(**model.model_config)
    reloaded.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        ru, rv, rw = reloaded(xyz.detach(), torch.full((16,), 1.0))
        assert torch.allclose(u1, ru, atol=0.0)
        assert torch.allclose(v1, rv, atol=0.0)
        assert torch.allclose(w1, rw, atol=0.0)
