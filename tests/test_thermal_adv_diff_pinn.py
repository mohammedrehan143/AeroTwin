"""Unit tests for Stage 2 One-Way Coupled 3D Thermal Advection-Diffusion PINN."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.br_conditioned_pinn import BRConditionedFourierPINN3D  # noqa: E402
from src.models.thermal_advection_diffusion_pinn import (  # noqa: E402
    VERIFIED_WIRE_OFFSETS_D,
    ThermalAdvectionDiffusionPINN3D,
    advection_diffusion_residual_3d,
    anemometry_to_piv_thermal_coords,
    anemometry_to_piv_velocity,
    assert_velocity_model_unchanged,
    freeze_velocity_model,
)


def test_coordinate_and_velocity_transforms():
    c = anemometry_to_piv_thermal_coords(np.array([2.0]), np.array([-0.5]), np.array([1.1333]))
    assert np.allclose(c, [[2.0, 1.1333, -0.5]])
    v = anemometry_to_piv_velocity(np.array([1.2]), np.array([0.3]), np.array([-0.1]))
    assert np.allclose(v, [[1.2, -0.1, 0.3]])


def test_verified_wire_offsets_are_per_file():
    assert abs(VERIFIED_WIRE_OFFSETS_D["xTprobe centerline BR=1 - website.dat"] - 0.1333) < 1e-6
    assert abs(VERIFIED_WIRE_OFFSETS_D["xTprobe centerline BR=2 - website.dat"] - 0.1333) < 1e-6
    assert abs(VERIFIED_WIRE_OFFSETS_D["xTprobe xplanes BR=2 - website.dat"] - 0.1333) < 1e-6
    assert abs(VERIFIED_WIRE_OFFSETS_D["xTprobe xplanes BR=1 - website.dat"] - 0.0500) < 1e-6


def test_frozen_velocity_and_energy_residual_differentiability():
    vel = BRConditionedFourierPINN3D([-2, 0, -2], [10, 4, 2], 1.0, 2.0, [1.0, 0.0, 0.0], [0.2, 0.1, 0.05], hidden_dim=16, num_layers=2, n_freqs=4)
    snap = freeze_velocity_model(vel)
    th = ThermalAdvectionDiffusionPINN3D([-2, 0, -2], [10, 4, 2], 1.0, 2.0, 0.15, 0.2, hidden_dim=16, num_layers=2, n_freqs=4)

    xyz = torch.rand(12, 3, requires_grad=True)
    br = torch.full((12,), 1.0)
    resid, inv_pe = advection_diffusion_residual_3d(th, vel, xyz, br)
    assert resid.shape == (12,)
    assert torch.all(torch.isfinite(resid))
    assert float(inv_pe.item()) > 0.0

    # Backprop one step — ONLY thermal params may update, velocity stays bit-exact!
    opt = torch.optim.Adam(th.parameters(), lr=1e-2)
    loss = torch.mean(resid ** 2)
    loss.backward()
    opt.step()
    assert_velocity_model_unchanged(vel, snap)

    # BR sensitivity
    t1 = th(xyz.detach(), torch.full((12,), 1.0))
    t2 = th(xyz.detach(), torch.full((12,), 2.0))
    assert float((t2 - t1).abs().max().item()) > 1e-6

    # Checkpoint reload exactness
    th2 = ThermalAdvectionDiffusionPINN3D(**th.model_config)
    th2.load_state_dict(th.state_dict(), strict=True)
    with torch.no_grad():
        assert torch.allclose(t1, th2(xyz.detach(), torch.full((12,), 1.0)), atol=0.0)


def test_split_manifest_zero_overlap_if_generated():
    manifest = ROOT / "results" / "fluid_thermal_pinn" / "thermal_pinn_v1" / "split_manifest.json"
    if not manifest.exists():
        pytest.skip("Experiment manifest not generated yet")
    import json
    m = json.loads(manifest.read_text(encoding="utf-8"))
    assert m["duplicate_coords_across_split"] == 0
    assert m["velocity_checkpoint_unchanged"] is True
