"""Stage 4 verification tests: 3D solid heat conduction, CHT continuity, and Robin BCs."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.physics.solid_thermal import (  # noqa: E402
    SolidMaterialProperties,
    cht_interface_residuals,
    convective_robin_bc_residual,
    solid_conduction_residual,
)


def test_solid_material_validation():
    mat = SolidMaterialProperties()
    mat.validate()
    assert mat.alpha > 0.0
    with pytest.raises(ValueError):
        SolidMaterialProperties(k_s=0.0).validate()


def test_transient_1d_heat_conduction_exact_mode():
    """Exact solution: T(x,t) = T0 + dT * sin(pi*x/L) * exp(-alpha*(pi/L)^2 * t)."""
    L = 0.02
    mat = SolidMaterialProperties()
    alpha = mat.alpha
    k_wave = math.pi / L

    coords = torch.rand(48, 4, dtype=torch.float64)
    coords[:, 0] *= L
    coords[:, 3] *= 2.0
    coords.requires_grad_(True)

    T = 900.0 + 150.0 * torch.sin(k_wave * coords[:, 0]) * torch.exp(-alpha * (k_wave ** 2) * coords[:, 3])
    resid = solid_conduction_residual(coords, T, mat, L_ref=L, T_ref=150.0, t_ref=2.0, transient=True)
    assert float(resid.abs().max().item()) < 1e-11


def test_cht_interface_continuity_exact_composite_slab():
    """Composite 2-layer slab: continuous T and -k_f dT_f/dx == -k_s dT_s/dx at x=0."""
    k_f, k_s = 0.05, 20.0
    q_flux = 5000.0  # [W/m^2]
    T_int = 1200.0

    cf = torch.zeros(16, 4, dtype=torch.float64, requires_grad=True)
    cs = torch.zeros(16, 4, dtype=torch.float64, requires_grad=True)
    normals = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64).repeat(16, 1)

    Tf = T_int - (q_flux / k_f) * cf[:, 0]
    Ts = T_int - (q_flux / k_s) * cs[:, 0]

    out = cht_interface_residuals(cf, Tf, cs, Ts, normals, k_f=k_f, k_s=k_s, T_ref=1200.0, q_ref=q_flux)
    assert float(out["temperature_continuity"].abs().max().item()) < 1e-12
    assert float(out["flux_continuity"].abs().max().item()) < 1e-12


def test_convective_robin_bc_exact():
    """Exact linear wall temperature matching -k_s dT/dx = h*(T_w - T_gas)."""
    k_s, h, T_gas, T_w = 21.0, 1200.0, 1500.0, 1100.0
    cs = torch.zeros(12, 4, dtype=torch.float64, requires_grad=True)
    n_out = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64).repeat(12, 1)
    slope = -h * (T_w - T_gas) / k_s
    Ts = T_w + slope * cs[:, 0]
    r = convective_robin_bc_residual(cs, Ts, n_out, h_conv=h, T_gas=T_gas, k_s=k_s, q_ref=1e5)
    assert float(r.abs().max().item()) < 1e-12
