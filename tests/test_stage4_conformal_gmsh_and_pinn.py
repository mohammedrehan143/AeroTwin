"""Regression tests for conformal Gmsh blade meshing, 3D P1 FEM, and Stage 4 separation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.geometry.gmsh_blade_mesher import (  # noqa: E402
    export_tet_mesh_msh,
    generate_gmsh_conformal_tet_mesh,
    load_tet_mesh_msh,
    solve_p1_fem_steady_conduction,
)
from src.geometry.solid_blade_mesh import load_blade_solid_shell  # noqa: E402
from src.geometry.volumetric_mesh import validate_tet_mesh  # noqa: E402


def test_all_four_rows_gmsh_conformal_zero_pinch_and_valid(tmp_path: Path):
    cache = ROOT / "data" / "processed" / "turbine_assembly_cache.json"
    if not cache.exists():
        pytest.skip("turbine_assembly_cache.json not present")

    for row in ("Stator_1", "Rotor_1", "Stator_2", "Rotor_2"):
        shell = load_blade_solid_shell(cache, row)
        tmesh = generate_gmsh_conformal_tet_mesh(
            shell, mesh_size_min_mm=1.8, mesh_size_max_mm=5.0, span_indices=(0, 8, 16), chord_step=2
        )
        rep = validate_tet_mesh(tmesh, reference_shell=shell)

        assert rep["is_valid_volumetric_mesh"] is True
        assert rep["orphan_nodes"] == 0
        assert rep["quality"]["inverted_tets"] == 0
        assert rep["quality"]["zero_or_near_zero_vol_tets"] == 0
        assert rep["boundary_manifold_open_edges"] == 0
        assert rep["boundary_nonmanifold_edges"] == 0
        assert rep["quality"]["mean_ratio_quality_min"] > 0.25
        assert rep["quality"]["mean_ratio_quality_mean"] > 0.70

        if row == "Rotor_1":
            msh_file = tmp_path / "Rotor_1.msh"
            export_tet_mesh_msh(tmesh, msh_file)
            reloaded = load_tet_mesh_msh(msh_file, blade_row=row)
            assert np.allclose(reloaded.nodes_m, tmesh.nodes_m, atol=1e-9)
            assert np.array_equal(reloaded.tetrahedra, tmesh.tetrahedra)
            assert abs(reloaded.volume_m3 - tmesh.volume_m3) < 1e-12


def test_p1_fem_exact_linear_temperature_reproduction_and_energy_balance():
    cache = ROOT / "data" / "processed" / "turbine_assembly_cache.json"
    if not cache.exists():
        pytest.skip("turbine_assembly_cache.json not present")

    shell = load_blade_solid_shell(cache, "Rotor_1")
    tmesh = generate_gmsh_conformal_tet_mesh(
        shell, mesh_size_min_mm=2.0, mesh_size_max_mm=5.5, span_indices=(0, 8, 16), chord_step=2
    )
    # Exact harmonic linear field T(x, y, z) = 1000 + 2500*(x - x0) + 1200*(z - z0)
    x0, _, z0 = tmesh.nodes_m.mean(axis=0)
    T_exact = 1000.0 + 2500.0 * (tmesh.nodes_m[:, 0] - x0) + 1200.0 * (tmesh.nodes_m[:, 2] - z0)
    bnd_idx = np.nonzero(tmesh.is_boundary_node)[0]

    fem = solve_p1_fem_steady_conduction(tmesh, bnd_idx, T_exact[bnd_idx], k_s=21.0)
    max_err = float(np.max(np.abs(fem["temperatures_K"] - T_exact)))
    assert max_err < 1e-8
    assert fem["energy_balance_error_pct"] < 1e-6


def test_stage4_completion_report_separates_scenarios_and_preserves_checkpoints():
    report_path = ROOT / "results" / "stage4_solid_thermal" / "stage4_completion_report.json"
    if not report_path.is_file():
        pytest.skip("stage4_completion_report.json not generated")
    rep = json.loads(report_path.read_text(encoding="utf-8"))

    assert rep["implementation_verdict"] == "PASS"
    assert rep["overall_verdict"] == "PARTIAL"
    assert rep["scientific_real_turbine_cht_verdict"] == "BLOCKED"
    assert rep["preserved_stage2_checkpoints"]["all_unchanged"] is True

    # All 4 conformal fine meshes strictly valid with 0 pinch edges
    for row in ("Stator_1", "Rotor_1", "Stator_2", "Rotor_2"):
        m = rep["volumetric_tet_meshes"][row]
        assert m["is_valid_volumetric_mesh"] is True
        assert m["boundary_nonmanifold_edges"] == 0
        assert len(rep["mesh_refinement_convergence_all_rows"][row]) == 3

    # Scenarios strictly separated
    sc = rep["operating_scenarios_strictly_separated"]
    assert "scenario_1_ads_cfd_adiabatic" in sc
    assert "scenario_2_nasa_cr167955_takeoff_design" in sc
    assert "scenario_3_illustrative_non_adiabatic_benchmark" in sc

    # Fixed Rotor_1 PINN validated tightly against independent 3D P1 FEM
    pinn = rep["rotor1_pinn_diagnosis_and_fem_validation"]
    assert pinn["ablation"]["fixed_smooth_bc_48x4_adam_lbfgs_boundary_mae_K"] < 2.0
    assert pinn["independent_3d_p1_fem_comparison"]["pinn_vs_fem_interior_mae_K"] < 2.0
    assert pinn["independent_3d_p1_fem_comparison"]["pinn_vs_fem_interior_r2"] > 0.999
