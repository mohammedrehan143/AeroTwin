"""Stage 4 verification tests: watertight blade shells, interior sampler, k(T) & 2-way CHT."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.geometry.solid_blade_mesh import (  # noqa: E402
    load_blade_solid_shell,
    sample_interior_solid_points,
)
from src.models.solid_cht_pinn import (  # noqa: E402
    SolidBladeThermalPINN,
    TempDependentSolidMaterial,
    two_way_cht_interface_loss,
    variable_k_conduction_residual,
)


def test_all_four_nasa_blade_shells_watertight_and_sample_interior():
    cache = ROOT / "data" / "processed" / "turbine_assembly_cache.json"
    if not cache.exists():
        pytest.skip("turbine_assembly_cache.json not present")
    for rname in ("Stator_1", "Rotor_1", "Stator_2", "Rotor_2"):
        mesh = load_blade_solid_shell(cache, rname)
        assert mesh.is_watertight is True
        assert mesh.boundary_edges == 0
        assert mesh.nonmanifold_edges == 0
        assert mesh.volume_mm3 > 100.0
        assert mesh.surface_area_mm2 > 100.0
        # Global SI metres sanity (x around 6.3-6.5 m)
        assert 6.2 < float(mesh.vertices_m[:, 0].mean()) < 6.6

        pts, stats = sample_interior_solid_points(mesh, n_target=25, seed=42)
        assert len(pts) == 25
        assert np.all(np.isfinite(pts))
        assert stats["fill_ratio_est"] > 0.01


def test_variable_k_conduction_exact_nonlinear_solution():
    """Exact steady 1D solution for k(T) = k0*(1 + b*(T - Tref)):

    Let u(x) = T(x) - Tref. Integrating k0*(1 + b*u)*du/dx = -q gives:
      u + 0.5*b*u^2 = -(q/k0)*x + C
    so T(x) = Tref + (-1 + sqrt(1 + 2*b*(C - q*x/k0))) / b satisfies div(k(T) grad T) = 0!
    """
    k0, b, Tref, q = 20.0, 5e-4, 1000.0, 50000.0
    mat = TempDependentSolidMaterial(rho_s=8190.0, cp_s=435.0, k_0=k0, k_slope=b, T_ref=Tref)
    C = 100.0
    coords = torch.rand(32, 4, dtype=torch.float64)
    coords[:, 0] *= 0.02
    coords.requires_grad_(True)
    rhs = C - (q / k0) * coords[:, 0]
    T_s = Tref + (-1.0 + torch.sqrt(1.0 + 2.0 * b * rhs)) / b
    res = variable_k_conduction_residual(coords, T_s, mat, L_ref=0.02, T_ref=100.0, transient=False)
    assert float(res.abs().max().item()) < 1e-11


def test_two_way_cht_interface_loss_differentiable_both_nets():
    fnet = SolidBladeThermalPINN((-0.01, 0, 0, 0), (0, 0.01, 0.01, 0), T_mean=1200.0, T_scale=100.0, hidden_dim=16, num_layers=2)
    snet = SolidBladeThermalPINN((0, 0, 0, 0), (0.01, 0.01, 0.01, 0), T_mean=1200.0, T_scale=100.0, hidden_dim=16, num_layers=2)
    cf = torch.zeros(10, 4, requires_grad=True)
    cs = torch.zeros(10, 4, requires_grad=True)
    n = torch.tensor([[1.0, 0.0, 0.0]]).repeat(10, 1)
    lt, lf = two_way_cht_interface_loss(fnet, snet, cf, cs, n, k_f=0.05, k_s=20.0, T_ref=100.0, q_ref=1000.0)
    assert torch.isfinite(lt) and torch.isfinite(lf)
    (lt + lf).backward()
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in fnet.parameters())
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in snet.parameters())
