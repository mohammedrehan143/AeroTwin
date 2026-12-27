"""Stage 5 verification tests: thermal expansion, constrained stress, von Mises & equilibrium."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.physics.thermoelasticity import (  # noqa: E402
    StructuralMaterialProperties,
    compute_thermoelastic_stress,
    equilibrium_residuals,
)


def test_structural_material_validation():
    mat = StructuralMaterialProperties()
    mat.validate()
    with pytest.raises(ValueError):
        StructuralMaterialProperties(nu=0.5).validate()
    with pytest.raises(ValueError):
        StructuralMaterialProperties(E=-1.0).validate()


def test_unconstrained_uniform_heating_zero_stress():
    """Uniform heating with free expansion u = alpha * dT * x produces zero stress everywhere."""
    mat = StructuralMaterialProperties(E=2.0e11, nu=0.30, alpha_cte=1.3e-5, T_ref=300.0)
    dT = 500.0
    coords = torch.rand(24, 4, dtype=torch.float64, requires_grad=True)
    eps = mat.alpha_cte * dT
    ux = eps * coords[:, 0]
    uy = eps * coords[:, 1]
    uz = eps * coords[:, 2]
    T = torch.full((24,), mat.T_ref + dT, dtype=torch.float64)

    s = compute_thermoelastic_stress(coords, ux, uy, uz, T, mat)
    assert float(s["von_mises"].abs().max().item()) < 1e-3  # ~0 Pa relative to ~1e9 Pa scale
    eq = equilibrium_residuals(coords, s, stress_scale=1e9, L_ref=1.0)
    for v in eq.values():
        assert float(v.abs().max().item()) < 1e-12


def test_fully_constrained_heating_exact_hydrostatic_compression():
    """Zero displacement under uniform dT gives sigma_ii = -E*alpha*dT/(1-2*nu), von Mises = 0."""
    mat = StructuralMaterialProperties(E=2.0e11, nu=0.30, alpha_cte=1.3e-5, T_ref=300.0)
    dT = 200.0
    coords = torch.rand(16, 4, dtype=torch.float64, requires_grad=True)
    ux = torch.zeros(16, dtype=torch.float64)
    uy = torch.zeros(16, dtype=torch.float64)
    uz = torch.zeros(16, dtype=torch.float64)
    T = torch.full((16,), mat.T_ref + dT, dtype=torch.float64)

    expected_sig = -mat.E * mat.alpha_cte * dT / (1.0 - 2.0 * mat.nu)
    s = compute_thermoelastic_stress(coords, ux, uy, uz, T, mat)
    assert float((s["sigma_xx"] - expected_sig).abs().max().item()) < 1e-3
    assert float((s["sigma_yy"] - expected_sig).abs().max().item()) < 1e-3
    assert float((s["sigma_zz"] - expected_sig).abs().max().item()) < 1e-3
    assert float(s["von_mises"].abs().max().item()) < 1e-3


def test_pure_uniaxial_tension_exact_von_mises():
    """Uniaxial strain matching sigma_xx = E * eps0, sigma_yy = sigma_zz = 0 -> von_mises = sigma_xx."""
    mat = StructuralMaterialProperties(E=2.0e11, nu=0.30, alpha_cte=1.3e-5, T_ref=300.0)
    eps0 = 1.0e-3
    coords = torch.rand(16, 4, dtype=torch.float64, requires_grad=True)
    ux = eps0 * coords[:, 0]
    uy = -mat.nu * eps0 * coords[:, 1]
    uz = -mat.nu * eps0 * coords[:, 2]
    T = torch.full((16,), mat.T_ref, dtype=torch.float64)

    expected_vm = mat.E * eps0
    s = compute_thermoelastic_stress(coords, ux, uy, uz, T, mat)
    assert float((s["sigma_xx"] - expected_vm).abs().max().item()) < 1e-3
    assert float(s["sigma_yy"].abs().max().item()) < 1e-3
    assert float((s["von_mises"] - expected_vm).abs().max().item()) < 1e-3
