"""Stage 4 gap-closure tests: volumetric tet meshes, winding fix, materials & CHT."""

from __future__ import annotations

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
from src.geometry.volumetric_mesh import (  # noqa: E402
    export_tet_mesh_vtk,
    generate_tet_mesh_from_shell,
    load_tet_mesh_vtk,
    validate_tet_mesh,
)
from src.physics.material_properties import (  # noqa: E402
    EEE_HPT_BOUNDARY_CONDITIONS,
    EEE_HPT_VERIFIED_ALLOYS,
    TabulatedMaterialModel,
    celsius_to_kelvin,
    get_illustrative_superalloy_benchmark_model,
    kelvin_to_celsius,
    mm3_to_m3,
    mpa_to_pa,
)
from src.physics.solid_thermal import (  # noqa: E402
    SolidMaterialProperties,
    cht_interface_residuals,
    convective_robin_bc_residual,
    solid_conduction_residual,
)


def test_shell_winding_repair_zero_inconsistent_and_volume_matches_mc():
    cache = ROOT / "data" / "processed" / "turbine_assembly_cache.json"
    if not cache.exists():
        pytest.skip("turbine_assembly_cache.json not present")
    for row in ("Stator_1", "Rotor_1", "Stator_2", "Rotor_2"):
        shell = load_blade_solid_shell(cache, row)
        assert shell.is_watertight is True
        assert shell.inconsistent_half_edges == 0
        assert shell.flipped_triangles_repaired == 96
        # Verify orientation-independent Monte Carlo fill ratio agrees with exact signed volume
        _, stats = sample_interior_solid_points(shell, n_target=1000, seed=42, max_candidates=6000)
        verts_mm = shell.vertices_m * 1e3
        bbox_vol_mm3 = float(np.prod(verts_mm.max(axis=0) - verts_mm.min(axis=0)))
        mc_vol = bbox_vol_mm3 * stats["fill_ratio_est"]
        rel_diff = abs(shell.volume_mm3 - mc_vol) / shell.volume_mm3
        assert rel_diff < 0.15, f"{row}: signed={shell.volume_mm3:.1f} vs MC={mc_vol:.1f}"


def test_volumetric_tet_mesh_generation_validity_and_vtk_roundtrip(tmp_path: Path):
    cache = ROOT / "data" / "processed" / "turbine_assembly_cache.json"
    if not cache.exists():
        pytest.skip("turbine_assembly_cache.json not present")
    shell = load_blade_solid_shell(cache, "Rotor_1")
    tmesh = generate_tet_mesh_from_shell(shell, n_interior_target=150, seed=42, max_candidates=6000)
    rep = validate_tet_mesh(tmesh, reference_shell=shell)

    assert rep["is_positive_closed_tet_complex"] is True
    assert rep["orphan_nodes"] == 0
    assert rep["quality"]["inverted_tets"] == 0
    assert rep["quality"]["zero_or_near_zero_vol_tets"] == 0
    assert rep["boundary_manifold_open_edges"] == 0
    assert abs(rep["shell_comparison"]["volume_error_pct"]) < 2.0
    assert rep["shell_comparison"]["bbox_max_diff_mm"] < 1e-3
    # Strict flag must stay honest: False iff unconstrained Delaunay introduces pinch edges
    assert rep["is_valid_volumetric_mesh"] == (rep["boundary_nonmanifold_edges"] == 0)

    # VTK roundtrip preserves geometry, connectivity, and volume
    vtk_file = tmp_path / "Rotor_1_tet.vtk"
    export_tet_mesh_vtk(tmesh, vtk_file)
    reloaded = load_tet_mesh_vtk(vtk_file, blade_row="Rotor_1")
    assert np.allclose(reloaded.nodes_m, tmesh.nodes_m, atol=1e-9)
    assert np.array_equal(reloaded.tetrahedra, tmesh.tetrahedra)
    assert abs(reloaded.volume_m3 - tmesh.volume_m3) < 1e-12


def test_unit_conversions_and_nasa_provenance_registry():
    assert math_close(celsius_to_kelvin(597.0), 870.15)
    assert math_close(kelvin_to_celsius(870.15), 597.0)
    assert math_close(mpa_to_pa(2.66), 2.66e6)
    assert math_close(mm3_to_m3(9161.1), 9.1611e-6)

    # Verified NASA CR-167955 alloy identities
    assert EEE_HPT_VERIFIED_ALLOYS["Stator_1"]["airfoil_alloy"] == "MA754"
    assert EEE_HPT_VERIFIED_ALLOYS["Stator_1"]["isotropy"] == "orthotropic"
    assert EEE_HPT_VERIFIED_ALLOYS["Rotor_1"]["airfoil_alloy"] == "Rene 150"
    assert EEE_HPT_VERIFIED_ALLOYS["Stator_2"]["airfoil_alloy"] == "Rene 150"
    assert EEE_HPT_VERIFIED_ALLOYS["Stator_2"]["band_alloy"] == "Rene 80"
    assert EEE_HPT_VERIFIED_ALLOYS["Rotor_2"]["airfoil_alloy"] == "Rene 150"
    assert EEE_HPT_VERIFIED_ALLOYS["Stage_1_Shroud_TBC"]["verified_k_W_mK"] == 1.04
    for r in ("Stator_1", "Rotor_1", "Stator_2", "Rotor_2"):
        assert EEE_HPT_VERIFIED_ALLOYS[r]["full_temp_property_table_in_nasa_archive"] is False

    # Verified operating BCs
    assert EEE_HPT_BOUNDARY_CONDITIONS["ads_cfd_simulation_bcs"]["rpm_by_row"]["Rotor_1"] == 12400.0
    assert EEE_HPT_BOUNDARY_CONDITIONS["ads_cfd_simulation_bcs"]["PTIN_Pa"] == 1257514.0


def test_tabulated_material_interpolation_differentiability_and_validation():
    mat = get_illustrative_superalloy_benchmark_model()
    assert "NOT_nasa_alloy_table" in mat.provenance
    assert math_close(float(mat.interpolate_numpy("k_W_mK", 600.0)), 16.0)
    assert math_close(float(mat.interpolate_numpy("k_W_mK", 750.0)), 18.25)
    assert mat.is_out_of_range(200.0) is True
    assert mat.is_out_of_range(900.0) is False

    T_t = torch.tensor([450.0, 1050.0], dtype=torch.float64, requires_grad=True)
    k_t = mat.interpolate_torch("k_W_mK", T_t)
    assert torch.allclose(k_t, torch.tensor([13.75, 22.75], dtype=torch.float64))
    k_t.sum().backward()
    assert torch.all(torch.isfinite(T_t.grad)) and torch.all(T_t.grad > 0)

    bad = TabulatedMaterialModel(
        name="bad",
        provenance="test",
        source="test",
        temperatures_K=(300.0, 600.0),
        k_W_mK=(-5.0, 10.0),
        rho_kg_m3=(8000.0, 8000.0),
        cp_J_kgK=(400.0, 400.0),
    )
    with pytest.raises(ValueError):
        bad.validate()


def test_robin_bc_and_cht_continuity_exact_and_mesh_refinement():
    # Exact Robin BC + steady conduction check
    L, k_s, h, T_cold, T_gas = 0.02, 21.0, 1500.0, 900.0, 1500.0
    q = (T_gas - T_cold) / (L / k_s + 1.0 / h)
    c_int = torch.tensor([[0.01, 0.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    T_int = T_cold + (q / k_s) * c_int[:, 0]
    mat = SolidMaterialProperties(rho_s=8190.0, cp_s=435.0, k_s=k_s)
    r_pde = solid_conduction_residual(c_int, T_int, mat, L_ref=L, T_ref=250.0, transient=False)
    assert float(r_pde.abs().max().item()) < 1e-12

    c_hot = torch.tensor([[L, 0.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    T_hot = T_cold + (q / k_s) * c_hot[:, 0]
    n_out = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    r_rob = convective_robin_bc_residual(c_hot, T_hot, n_out, h_conv=h, T_gas=T_gas, k_s=k_s, q_ref=q)
    assert float(r_rob.abs().max().item()) < 1e-12

    # Exact composite-slab CHT continuity check
    k_f = 0.05
    q_c = (1500.0 - 1000.0) / (0.01 / k_f + 0.01 / k_s)
    T_if = 1000.0 + q_c * 0.01 / k_s
    cf = torch.tensor([[0.0, 0.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    cs = torch.tensor([[0.0, 0.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    Tf = T_if - (q_c / k_f) * cf[:, 0]
    Ts = T_if - (q_c / k_s) * cs[:, 0]
    cr = cht_interface_residuals(cf, Tf, cs, Ts, n_out, k_f=k_f, k_s=k_s, T_ref=100.0, q_ref=q_c)
    assert float(cr["temperature_continuity"].abs().max().item()) < 1e-12
    assert float(cr["flux_continuity"].abs().max().item()) < 1e-12

    # Quick refinement monotonicity check on Rotor_1 tet mesh
    cache = ROOT / "data" / "processed" / "turbine_assembly_cache.json"
    if cache.exists():
        shell = load_blade_solid_shell(cache, "Rotor_1")
        m_coarse = generate_tet_mesh_from_shell(shell, n_interior_target=80, seed=42, max_candidates=4000)
        m_fine = generate_tet_mesh_from_shell(shell, n_interior_target=300, seed=42, max_candidates=10000)
        rc = validate_tet_mesh(m_coarse, reference_shell=shell)
        rf = validate_tet_mesh(m_fine, reference_shell=shell)
        assert rf["quality"]["element_count"] > rc["quality"]["element_count"]
        assert rf["quality"]["mean_edge_len_mm"] < rc["quality"]["mean_edge_len_mm"]


def math_close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol
