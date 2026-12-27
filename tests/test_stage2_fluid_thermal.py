"""Stage 2 verification tests: governing PDEs, autograd operators, and PINN sanity.

NOTE: All analytical/synthetic test cases verify mathematical correctness ONLY.
They are NOT NASA EEE-HPT volumetric CFD solutions or real sensor measurements.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.fluid_thermal_pinn import FluidThermalPINN  # noqa: E402
from src.physics.fluid_thermal import (  # noqa: E402
    FluidProperties,
    FluidThermalPINNLoss,
    LossWeights,
    ReferenceScales,
    adiabatic_wall_residual,
    compressible_residuals,
    incompressible_residuals,
)


def test_physical_parameter_validation():
    FluidProperties().validate()
    ReferenceScales().validate()

    with pytest.raises(ValueError):
        FluidProperties(rho_ref=-1.0).validate()
    with pytest.raises(ValueError):
        FluidProperties(cp=200.0, R_s=287.058).validate()
    with pytest.raises(ValueError):
        ReferenceScales(L_ref=0.0).validate()


def test_incompressible_poiseuille_and_linear_thermal_exact():
    """Exact steady 2D Poiseuille channel flow + linear wall-to-wall conduction."""
    H = 0.1
    dp_dx = -12.0
    props = FluidProperties(rho_ref=1.2, mu=0.05, cp=1005.0, k=0.03, R_s=287.058)
    scales = ReferenceScales(L_ref=H, U_ref=1.0, T_ref=100.0, p_ref=10.0, rho_ref=props.rho_ref)

    torch.manual_seed(42)
    coords = torch.rand(64, 4, dtype=torch.float64)
    coords[:, 0] *= 1.0          # x in [0, 1]
    coords[:, 1] *= H            # y in [0, H]
    coords[:, 2] *= 0.2          # z in [0, 0.2]
    coords.requires_grad_(True)

    y = coords[:, 1]
    u = (-dp_dx / (2.0 * props.mu)) * y * (H - y)
    v = torch.zeros_like(u)
    w = torch.zeros_like(u)
    p = dp_dx * coords[:, 0] + 100.0
    T = 300.0 + 100.0 * (y / H)  # steady 1D conduction with v=0 -> d2T/dy2 = 0

    res = incompressible_residuals(coords, u, v, w, p, T, props, scales, transient=False)
    for name, tensor in res.items():
        max_abs = float(tensor.abs().max().item())
        assert math.isfinite(max_abs)
        assert max_abs < 1e-10, f"Incompressible Poiseuille residual '{name}' too large: {max_abs}"


def test_incompressible_taylor_green_vortex_transient_exact():
    """Exact transient 2D Taylor-Green vortex verifies d/dt, advection, grad(p), and laplacian."""
    rho, mu = 1.0, 0.05
    nu = mu / rho
    props = FluidProperties(rho_ref=rho, mu=mu, cp=1000.0, k=0.05, R_s=287.0)
    scales = ReferenceScales(L_ref=1.0, U_ref=1.0, T_ref=1.0, p_ref=1.0, rho_ref=rho, t_ref=1.0)

    torch.manual_seed(7)
    x = torch.rand(48, dtype=torch.float64) * 2.0 * math.pi
    y = torch.rand(48, dtype=torch.float64) * 2.0 * math.pi
    z = torch.rand(48, dtype=torch.float64)
    t = torch.rand(48, dtype=torch.float64) * 0.5
    coords = torch.stack([x, y, z, t], dim=1).requires_grad_(True)

    xx, yy, tt = coords[:, 0], coords[:, 1], coords[:, 3]
    decay = torch.exp(-2.0 * nu * tt)
    u = -torch.cos(xx) * torch.sin(yy) * decay
    v = torch.sin(xx) * torch.cos(yy) * decay
    w = torch.zeros_like(u)
    p = -0.25 * rho * (torch.cos(2.0 * xx) + torch.cos(2.0 * yy)) * (decay ** 2)
    # Passive constant temperature satisfies energy exactly
    T = torch.full_like(u, 300.0)

    res = incompressible_residuals(coords, u, v, w, p, T, props, scales, transient=True)
    for name, tensor in res.items():
        max_abs = float(tensor.abs().max().item())
        assert max_abs < 1e-10, f"Taylor-Green residual '{name}' too large: {max_abs}"


def test_compressible_eos_and_conservation_manufactured_state():
    """Verify compressible continuity, Stokes viscous stress, energy, and ideal-gas EOS."""
    props = FluidProperties(rho_ref=1.0, mu=0.02, cp=1005.0, k=0.026, R_s=287.058)
    scales = ReferenceScales(L_ref=1.0, U_ref=10.0, T_ref=500.0, p_ref=1e5, rho_ref=1.0, t_ref=1.0)

    torch.manual_seed(99)
    coords = torch.rand(32, 4, dtype=torch.float64, requires_grad=True)
    x, y, t = coords[:, 0], coords[:, 1], coords[:, 3]

    # Exact uniform compressible state with non-zero velocity -> zero residuals + EOS satisfied
    u = torch.full_like(x, 12.0)
    v = torch.full_like(x, -3.0)
    w = torch.full_like(x, 1.5)
    T = torch.full_like(x, 600.0)
    rho = torch.full_like(x, 1.2)
    p = rho * props.R_s * T

    res_u = compressible_residuals(coords, u, v, w, p, T, rho, props, scales, transient=True)
    for name, tensor in res_u.items():
        assert float(tensor.abs().max().item()) < 1e-12, f"Uniform compressible '{name}' non-zero"

    # Linear compressible expansion u = a*x, rho = rho0/(1 + a*t) -> d(rho)/dt + d(rho*u)/dx = 0
    a = 0.5
    rho_exp = 1.0 / (1.0 + a * t)
    u_exp = a * x / (1.0 + a * t)
    v_exp = torch.zeros_like(x)
    w_exp = torch.zeros_like(x)
    T_exp = torch.full_like(x, 500.0)
    p_exp = rho_exp * props.R_s * T_exp
    # Known exact non-zero source Q = p * div(u) cancels the expansion work term
    div_u_exact = a / (1.0 + a * t)
    dT_dt_exact = torch.zeros_like(x)
    q_exact = rho_exp * props.cv * dT_dt_exact + p_exp * div_u_exact

    res_exp = compressible_residuals(
        coords, u_exp, v_exp, w_exp, p_exp, T_exp, rho_exp, props, scales, heat_source=q_exact, transient=True
    )
    assert float(res_exp["continuity"].abs().max().item()) < 1e-11
    assert float(res_exp["energy"].abs().max().item()) < 1e-11
    assert float(res_exp["eos"].abs().max().item()) < 1e-11


def test_synthetic_analytical_pinn_training_and_checkpoint():
    """Small deterministic CPU training test on SYNTHETIC steady Poiseuille + conduction.

    NOT NASA CFD or real sensor data — verifies independent loss reduction & save/load.
    """
    torch.manual_seed(42)
    H = 1.0
    dp_dx = -2.0
    props = FluidProperties(rho_ref=1.0, mu=1.0, cp=1.0, k=1.0, R_s=0.5)
    scales = ReferenceScales(L_ref=1.0, U_ref=1.0, T_ref=1.0, p_ref=1.0, rho_ref=1.0)
    model = FluidThermalPINN(
        coords_min=(0.0, 0.0, 0.0, 0.0),
        coords_max=(1.0, H, 1.0, 1.0),
        scales=scales,
        regime="incompressible",
        hidden_dim=32,
        num_hidden_layers=3,
        activation="tanh",
    )
    criterion = FluidThermalPINNLoss(LossWeights(data=10.0, continuity=1.0, momentum=1.0, energy=1.0, boundary=5.0))
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)

    # Interior collocation points
    c_int = torch.rand(120, 4, requires_grad=True)
    # Exact analytical boundary samples on y=0 and y=H
    c_bc = torch.rand(64, 4)
    c_bc[:32, 1] = 0.0
    c_bc[32:, 1] = H
    y_bc = c_bc[:, 1]
    u_bc_true = (-dp_dx / (2.0 * props.mu)) * y_bc * (H - y_bc)
    p_bc_true = dp_dx * c_bc[:, 0]
    T_bc_true = y_bc / H

    def step_loss() -> tuple[torch.Tensor, dict[str, float]]:
        out_i = model(c_int)
        res = incompressible_residuals(
            c_int, out_i["u"], out_i["v"], out_i["w"], out_i["p"], out_i["T"], props, scales, transient=False
        )
        out_b = model(c_bc)
        l_bc = (
            torch.mean((out_b["u"] - u_bc_true) ** 2)
            + torch.mean(out_b["v"] ** 2)
            + torch.mean(out_b["w"] ** 2)
            + torch.mean((out_b["p"] - p_bc_true) ** 2)
            + torch.mean((out_b["T"] - T_bc_true) ** 2)
        )
        return criterion.combine(res, boundary_loss=l_bc)

    _, m_start = step_loss()
    for _ in range(120):
        opt.zero_grad()
        loss, m_end = step_loss()
        assert torch.isfinite(loss), "Loss became non-finite!"
        loss.backward()
        opt.step()

    assert m_end["total"] < m_start["total"] * 0.25, f"Total loss did not drop enough: {m_start} -> {m_end}"
    assert m_end["boundary"] < m_start["boundary"] * 0.25

    # Verify save/load exact reproducibility
    state = {k: v.clone() for k, v in model.state_dict().items()}
    model_reloaded = FluidThermalPINN(**model.model_config, scales=scales)
    model_reloaded.load_state_dict(state, strict=True)
    with torch.no_grad():
        o1 = model(c_bc)
        o2 = model_reloaded(c_bc)
    for k in o1:
        assert torch.allclose(o1[k], o2[k], atol=0.0)


def test_nasa_surface_boundary_interface_readonly():
    """Verify adiabatic_wall_residual & compressible PINN evaluate cleanly on real NASA surface coords."""
    csv_path = ROOT / "data" / "processed" / "eee_hpt_airfoil_surface_clean.csv"
    if not csv_path.exists():
        pytest.skip("Processed NASA CSV not available")
    df = pd.read_csv(csv_path).head(32)
    coords = torch.tensor(df[["x_m", "y_m", "z_m", "t_s"]].values, dtype=torch.float32, requires_grad=True)
    normals = torch.tensor(df[["Area-X[mm^2]", "Area-Y[mm^2]", "Area-Z[mm^2]"]].values, dtype=torch.float32)

    c_min = tuple(float(v) for v in coords.detach().min(dim=0).values)
    c_max = tuple(float(v) for v in coords.detach().max(dim=0).values)
    scales = ReferenceScales(L_ref=0.05, U_ref=200.0, T_ref=1400.0, p_ref=5e5, rho_ref=1.5)
    model = FluidThermalPINN(c_min, c_max, scales=scales, regime="compressible", hidden_dim=32, num_hidden_layers=2)
    out = model(coords)
    assert set(out.keys()) == {"u", "v", "w", "p", "T", "rho"}
    for v in out.values():
        assert torch.all(torch.isfinite(v))

    bc_res = adiabatic_wall_residual(coords, out["T"], normals, T_scale=scales.T_ref)
    assert bc_res.shape == (32,)
    assert torch.all(torch.isfinite(bc_res))
