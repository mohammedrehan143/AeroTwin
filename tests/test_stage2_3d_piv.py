"""Stage 2 Continuation tests: full 3D FilmCooling3DPINN & real NASA PIV grid audit."""

from __future__ import annotations

import math
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.film_cooling_3d_pinn import (  # noqa: E402
    FilmCooling3DPINN,
    continuity_3d_residual,
    navier_stokes_3d_residuals,
)


def test_film_cooling_3d_pinn_shapes_and_checkpoint():
    model = FilmCooling3DPINN((-2.0, 0.0, -5.0), (7.3, 5.3, 5.2), hidden_dim=32, num_layers=3)
    xyz = torch.rand(16, 3, requires_grad=True)
    res = navier_stokes_3d_residuals(model, xyz, inv_re_eff=0.01)
    assert set(res.keys()) == {"continuity", "momentum_x", "momentum_y", "momentum_z"}
    for v in res.values():
        assert v.shape == (16,)
        assert torch.all(torch.isfinite(v))

    reloaded = FilmCooling3DPINN(**model.model_config)
    reloaded.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        for a, b in zip(model(xyz), reloaded(xyz)):
            assert torch.allclose(a, b, atol=0.0)


def test_3d_continuity_exact_analytical_divergence_free_field():
    """Exact 3D solenoidal velocity field: U=sin(x)cos(y)cos(z), V=cos(x)sin(y)cos(z), W=-2cos(x)cos(y)sin(z)."""
    class ExactSolenoidal(FilmCooling3DPINN):
        def forward(self, xyz):
            x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
            u = torch.sin(x) * torch.cos(y) * torch.cos(z)
            v = torch.cos(x) * torch.sin(y) * torch.cos(z)
            w = -2.0 * torch.cos(x) * torch.cos(y) * torch.sin(z)
            p = torch.zeros_like(u)
            return u, v, w, p

    xyz = (torch.rand(32, 3, dtype=torch.float64) * math.pi).requires_grad_(True)
    div, _ = continuity_3d_residual(ExactSolenoidal((0, 0, 0), (1, 1, 1), hidden_dim=8, num_layers=2), xyz)
    assert float(div.abs().max().item()) < 1e-12


def test_piv_br1_zip_header_and_shape_if_present():
    zp = ROOT / "PIV_data.zip"
    if not zp.exists():
        pytest.skip("PIV_data.zip not present")
    with zipfile.ZipFile(zp, "r") as zf:
        with zf.open("PIV 3hole BR=1_Blk - Fig A5 - website.dat") as f:
            hdr = f.readline().decode("utf-8", errors="replace")
            assert "X/D" in hdr and "Y/D" in hdr and "Z/D" in hdr
            assert "U/Uinf" in hdr and "V/Uinf" in hdr and "W/Uinf" in hdr
            first_row = np.fromstring(f.readline().decode("utf-8"), sep=" ")
            assert len(first_row) == 22
