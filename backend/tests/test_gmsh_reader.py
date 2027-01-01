"""Stage 5.2 tests: Gmsh mesh reader, validation, FEM integration & convergence."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.geometry.gmsh_reader import (  # noqa: E402
    STAGE4_BLADE_ROWS,
    load_stage4_blade_mesh,
    parse_gmsh_bytes,
    read_gmsh_tetrahedral_mesh,
    validate_tetrahedral_mesh,
)
from app.physics.structural_fem import (  # noqa: E402
    build_radial_band_fixed_dofs,
    solve_thermoelastic_mesh,
)
from app.physics.structural_mechanics import IsotropicMaterial  # noqa: E402
from app.physics.structural_validation import (  # noqa: E402
    generate_structured_bar_tet_mesh,
    run_pure_bending_refinement_study,
    run_thermoelastic_gradient_refinement_study,
    run_uniaxial_tension_benchmark,
    serialize_bar_mesh_to_gmsh_ascii,
)

# Synthetic isotropic fixture ONLY — NOT verified NASA alloy properties.
SYNTHETIC_MATERIAL = IsotropicMaterial(
    youngs_modulus_pa=200.0e9,
    poisson_ratio=0.30,
    thermal_expansion_per_k=12.0e-6,
)

UNIT_TET_GMSH22_SPARSE = """$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
4
10 0.0 0.0 0.0
20 1.0 0.0 0.0
30 0.0 1.0 0.0
40 0.0 0.0 1.0
$EndNodes
$Elements
1
99 4 2 0 1 10 20 30 40
$EndElements
"""

UNIT_TET_GMSH41_MULTI_BLOCK = """$MeshFormat
4.1 0 8
$EndMeshFormat
$Entities
0 0 0 1
1 0 0 0 1 1 1 0 0
$EndEntities
$Nodes
2 4 10 40
3 1 0 2
10
20
0.0 0.0 0.0
1.0 0.0 0.0
3 1 0 2
30
40
0.0 1.0 0.0
0.0 0.0 1.0
$EndNodes
$Elements
1 1 500 500
3 1 4 1
500 10 20 30 40
$EndElements
"""


def test_parse_gmsh22_ascii_and_zero_based_sparse_indexing(tmp_path: Path):
    msh = tmp_path / "unit_v22.msh"
    msh.write_text(UNIT_TET_GMSH22_SPARSE, encoding="ascii")
    mesh = read_gmsh_tetrahedral_mesh(msh, allow_binary_v2=False)

    assert mesh.gmsh_version == "2.2"
    assert mesh.file_format == "ascii"
    assert mesh.source_unit == "m"
    assert mesh.nodes_m.shape == (4, 3)
    assert mesh.tetrahedra.tolist() == [[0, 1, 2, 3]]
    assert mesh.node_tags.tolist() == [10, 20, 30, 40]
    assert mesh.element_tags.tolist() == [99]
    assert mesh.validation.is_valid
    assert mesh.validation.orientation_status == "all_positive"
    assert mesh.validation.total_signed_volume_m3 == pytest.approx(1.0 / 6.0)
    assert mesh.validation.boundary_closed_watertight


def test_parse_gmsh41_ascii_multi_block_and_zero_based_indexing(tmp_path: Path):
    msh = tmp_path / "unit_v41.msh"
    msh.write_text(UNIT_TET_GMSH41_MULTI_BLOCK, encoding="ascii")
    mesh = read_gmsh_tetrahedral_mesh(msh, allow_binary_v2=False)

    assert mesh.gmsh_version == "4.1"
    assert mesh.file_format == "ascii"
    assert mesh.tetrahedra.tolist() == [[0, 1, 2, 3]]
    assert mesh.node_tags.tolist() == [10, 20, 30, 40]
    assert mesh.element_tags.tolist() == [500]
    assert mesh.validation.is_valid
    assert mesh.validation.total_signed_volume_m3 == pytest.approx(1.0 / 6.0)


def test_unit_conversion_mm_cm_in_to_si_metres():
    mesh_m = parse_gmsh_bytes(UNIT_TET_GMSH22_SPARSE.encode("ascii"), source_unit="m")
    mesh_mm = parse_gmsh_bytes(UNIT_TET_GMSH22_SPARSE.encode("ascii"), source_unit="mm")
    mesh_cm = parse_gmsh_bytes(UNIT_TET_GMSH22_SPARSE.encode("ascii"), source_unit="cm")
    mesh_in = parse_gmsh_bytes(UNIT_TET_GMSH22_SPARSE.encode("ascii"), source_unit="in")

    np.testing.assert_allclose(mesh_mm.nodes_m, mesh_m.nodes_m * 1e-3)
    np.testing.assert_allclose(mesh_cm.nodes_m, mesh_m.nodes_m * 1e-2)
    np.testing.assert_allclose(mesh_in.nodes_m, mesh_m.nodes_m * 0.0254)
    assert mesh_mm.validation.total_signed_volume_m3 == pytest.approx((1.0 / 6.0) * 1e-9)

    with pytest.raises(ValueError, match="Unsupported coordinate unit"):
        parse_gmsh_bytes(UNIT_TET_GMSH22_SPARSE.encode("ascii"), source_unit="ft")


def test_degenerate_tetrahedron_is_rejected():
    coplanar = """$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
4
1 0.0 0.0 0.0
2 1.0 0.0 0.0
3 0.0 1.0 0.0
4 1.0 1.0 0.0
$EndNodes
$Elements
1
1 4 0 1 2 3 4
$EndElements
"""
    with pytest.raises(ValueError, match="degenerate"):
        parse_gmsh_bytes(coplanar.encode("ascii"))

    # Even with reject_degenerate=False, validation report must record it and never drop it.
    mesh = parse_gmsh_bytes(coplanar.encode("ascii"), reject_degenerate=False)
    assert mesh.tetrahedra.shape == (1, 4)
    assert mesh.validation.degenerate_element_count == 1
    assert not mesh.validation.is_valid


def test_invalid_connectivity_and_unsupported_elements_are_rejected():
    missing_node = UNIT_TET_GMSH22_SPARSE.replace("10 20 30 40", "10 20 30 999")
    with pytest.raises(ValueError, match="undefined node tag 999"):
        parse_gmsh_bytes(missing_node.encode("ascii"))

    duplicate_node = UNIT_TET_GMSH22_SPARSE.replace("10 20 30 40", "10 20 20 40")
    with pytest.raises(ValueError, match="duplicate node indices"):
        parse_gmsh_bytes(duplicate_node.encode("ascii"))

    non_tet_element = """$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
4
1 0 0 0
2 1 0 0
3 0 1 0
4 0 0 1
$EndNodes
$Elements
2
1 4 0 1 2 3 4
2 2 0 1 2 3
$EndElements
"""
    with pytest.raises(ValueError, match="Unsupported Gmsh element type 2"):
        parse_gmsh_bytes(non_tet_element.encode("ascii"))

    # Direct validator check on out-of-range zero-based index.
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    report = validate_tetrahedral_mesh(pts, np.array([[0, 1, 2, 4]], dtype=int))
    assert not report.is_valid
    assert report.invalid_index_element_count == 1


def test_inverted_tetrahedron_orientation_is_detected_and_rejected():
    inverted = UNIT_TET_GMSH22_SPARSE.replace("10 20 30 40", "10 20 40 30")
    with pytest.raises(ValueError, match="inverted"):
        parse_gmsh_bytes(inverted.encode("ascii"))

    mesh = parse_gmsh_bytes(inverted.encode("ascii"), reject_negative_volume=False)
    assert mesh.validation.negative_volume_element_count == 1
    assert mesh.validation.orientation_status == "all_negative"
    assert mesh.validation.orientation_consistent is True
    assert mesh.validation.total_signed_volume_m3 == pytest.approx(-1.0 / 6.0)
    assert not mesh.validation.is_valid

    # Mixed orientation inside a 2-tet mesh must be flagged as non-consistent.
    pts = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]],
        dtype=float,
    )
    mixed = validate_tetrahedral_mesh(pts, np.array([[0, 1, 2, 3], [1, 2, 4, 3]], dtype=int))
    assert mixed.orientation_status == "mixed"
    assert not mixed.orientation_consistent
    assert not mixed.is_valid


def test_malformed_incomplete_and_unsupported_gmsh_files_rejected():
    bad_version = UNIT_TET_GMSH22_SPARSE.replace("2.2 0 8", "3.0 0 8")
    with pytest.raises(ValueError, match="Unsupported Gmsh format version"):
        parse_gmsh_bytes(bad_version.encode("ascii"))

    binary_v4 = "$MeshFormat\n4.1 1 8\n\x01\x00\x00\x00\n$EndMeshFormat\n".encode("latin1")
    with pytest.raises(ValueError, match="Binary Gmsh 4.1 format is unsupported"):
        parse_gmsh_bytes(binary_v4)

    missing_elements = """$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
4
1 0 0 0
2 1 0 0
3 0 1 0
4 0 0 1
$EndNodes
"""
    with pytest.raises(ValueError, match="missing \\$Elements"):
        parse_gmsh_bytes(missing_elements.encode("ascii"))

    truncated_nodes = UNIT_TET_GMSH22_SPARSE.replace("40 0.0 0.0 1.0\n", "")
    with pytest.raises(ValueError, match="Malformed Gmsh2 node line"):
        parse_gmsh_bytes(truncated_nodes.encode("ascii"))

    nan_coord = UNIT_TET_GMSH22_SPARSE.replace("1.0 0.0 0.0", "nan 0.0 0.0")
    with pytest.raises(ValueError, match="Non-finite"):
        parse_gmsh_bytes(nan_coord.encode("ascii"))

    dup_node_tag = UNIT_TET_GMSH22_SPARSE.replace("40 0.0 0.0 1.0", "10 0.0 0.0 1.0")
    with pytest.raises(ValueError, match="Duplicate node tags"):
        parse_gmsh_bytes(dup_node_tag.encode("ascii"))


def test_real_gmsh_ascii_41_roundtrip_if_gmsh_available():
    bar = generate_structured_bar_tet_mesh(0.04, 0.02, 0.02, 2, 1, 1)
    raw_v22 = serialize_bar_mesh_to_gmsh_ascii(bar, version="2.2")
    raw_v41 = serialize_bar_mesh_to_gmsh_ascii(bar, version="4.1")

    m22 = parse_gmsh_bytes(raw_v22, allow_binary_v2=False)
    m41 = parse_gmsh_bytes(raw_v41, allow_binary_v2=False)
    assert m22.validation.is_valid and m41.validation.is_valid
    np.testing.assert_allclose(m22.nodes_m, m41.nodes_m)
    np.testing.assert_array_equal(m22.tetrahedra, m41.tetrahedra)

    # Also cross-check against a real file written by gmsh if installed.
    gmsh_mod = pytest.importorskip("gmsh")
    tmp_path = REPO_ROOT / ".pytest_cache" / "_gmsh41_roundtrip_test.msh"
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    gmsh_mod.initialize()
    try:
        gmsh_mod.option.setNumber("General.Terminal", 0)
        gmsh_mod.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh_mod.option.setNumber("Mesh.Binary", 0)
        gmsh_mod.option.setNumber("Mesh.SaveAll", 0)
        gmsh_mod.model.occ.addBox(0.0, 0.0, 0.0, 0.05, 0.02, 0.02)
        gmsh_mod.model.occ.synchronize()
        gmsh_mod.model.mesh.generate(3)
        # Keep only 3D volume elements via Physical Group so output is pure type-4 tets.
        vols = gmsh_mod.model.getEntities(3)
        gmsh_mod.model.addPhysicalGroup(3, [v[1] for v in vols], tag=1)
        gmsh_mod.write(str(tmp_path))
    finally:
        gmsh_mod.finalize()
    try:
        parsed = read_gmsh_tetrahedral_mesh(tmp_path, allow_binary_v2=False)
        assert parsed.gmsh_version == "4.1"
        assert parsed.file_format == "ascii"
        assert parsed.validation.is_valid
        assert parsed.validation.total_signed_volume_m3 == pytest.approx(0.05 * 0.02 * 0.02, rel=1e-6)
    finally:
        tmp_path.unlink(missing_ok=True)


def test_stage4_conformal_blade_meshes_load_and_validate():
    expected_counts = {
        "Stator_1": (1237, 4314),
        "Rotor_1": (626, 1947),
        "Stator_2": (1929, 7090),
        "Rotor_2": (988, 3065),
    }
    for row in STAGE4_BLADE_ROWS:
        mesh = load_stage4_blade_mesh(row)
        exp_n, exp_m = expected_counts[row]
        assert mesh.gmsh_version == "2.2"
        assert mesh.file_format == "binary"
        assert mesh.source_unit == "m"
        assert mesh.nodes_m.shape == (exp_n, 3)
        assert mesh.tetrahedra.shape == (exp_m, 4)
        assert mesh.tetrahedra.min() == 0
        assert mesh.tetrahedra.max() == exp_n - 1
        assert mesh.is_boundary_node is not None
        assert mesh.validation.is_valid
        assert mesh.validation.orphan_node_count == 0
        assert mesh.validation.negative_volume_element_count == 0
        assert mesh.validation.degenerate_element_count == 0
        assert mesh.validation.boundary_open_edges == 0
        assert mesh.validation.boundary_nonmanifold_edges == 0
        assert int(mesh.is_boundary_node.sum()) == mesh.validation.boundary_node_count

    # Confirm strict binary rejection toggle works on real binary Stage 4 file.
    with pytest.raises(ValueError, match="allow_binary_v2=False"):
        load_stage4_blade_mesh("Rotor_1", allow_binary_v2=False)


def test_fem_integration_on_blade_mesh_uniform_and_radial_thermal():
    mesh = load_stage4_blade_mesh("Rotor_1")

    # 1) Unconstrained uniform heating check via exact free-expansion anchor DOFs on 3 non-collinear nodes.
    t_ref = 300.0
    t_hot = 500.0
    delta_t = t_hot - t_ref
    anchor_nodes = [0, 1, 2]
    # Pick 3 well-separated non-collinear nodes deterministically.
    p0 = mesh.nodes_m[0]
    d0 = np.linalg.norm(mesh.nodes_m - p0, axis=1)
    n1 = int(np.argmax(d0))
    p1 = mesh.nodes_m[n1]
    e1 = (p1 - p0) / np.linalg.norm(p1 - p0)
    perp = np.linalg.norm(np.cross(mesh.nodes_m - p0, e1), axis=1)
    n2 = int(np.argmax(perp))
    anchor_nodes = [0, n1, n2]
    eps = SYNTHETIC_MATERIAL.thermal_expansion_per_k * delta_t
    fixed_free = {
        3 * idx + ax: float(eps * (mesh.nodes_m[idx, ax] - p0[ax]))
        for idx in anchor_nodes
        for ax in (0, 1, 2)
    }

    sim_free = solve_thermoelastic_mesh(
        mesh,
        material=SYNTHETIC_MATERIAL,
        temperature_k=t_hot,
        reference_temperature_k=t_ref,
        fixed_dofs=fixed_free,
        material_label="synthetic_test_fixture",
        boundary_condition_label="exact_free_expansion_3_node_anchor",
        thermal_case_label="uniform_heating_200K",
    )
    expected_disp = eps * (mesh.nodes_m - p0)
    np.testing.assert_allclose(sim_free.fem_result.displacement_m, expected_disp, atol=1e-12)
    assert sim_free.summary.max_von_mises_pa < 1e-1  # ~0 Pa relative to ~1e9 Pa thermal scale
    assert sim_free.summary.free_dof_residual_n < 1e-4

    # 2) Configurable hub-band clamp with illustrative radial temperature gradient.
    fixed_hub, hub_nodes = build_radial_band_fixed_dofs(
        mesh.nodes_m, radial_fraction=0.05, end="hub", dof_axes=(0, 1, 2), prescribed_displacement_m=0.0
    )
    assert len(hub_nodes) > 0
    radii = np.sqrt(mesh.nodes_m[:, 1] ** 2 + mesh.nodes_m[:, 2] ** 2)
    eta = (radii - radii.min()) / (radii.max() - radii.min())
    temp_radial = 870.15 + (1490.0 - 870.15) * eta

    sim_hub = solve_thermoelastic_mesh(
        mesh,
        material=SYNTHETIC_MATERIAL,
        temperature_k=temp_radial,
        reference_temperature_k=t_ref,
        fixed_dofs=fixed_hub,
        material_label="synthetic_test_fixture",
        boundary_condition_label="illustrative_hub_5pct_clamp",
        thermal_case_label="illustrative_stage4_radial_870_to_1490K",
    )
    assert sim_hub.provenance["is_validated_turbine_prediction"] is False
    assert sim_hub.summary.max_displacement_m > 0.0
    assert sim_hub.summary.avg_displacement_m > 0.0
    assert sim_hub.summary.max_von_mises_pa > sim_hub.summary.avg_von_mises_pa > 0.0
    assert sim_hub.summary.relative_equilibrium_residual < 1e-11
    assert sim_hub.summary.normal_stress_pa.shape == (mesh.validation.element_count, 3)
    assert sim_hub.summary.shear_stress_pa.shape == (mesh.validation.element_count, 3)


def test_independent_analytical_uniaxial_patch_test():
    res = run_uniaxial_tension_benchmark(
        material=SYNTHETIC_MATERIAL,
        applied_stress_pa=100.0e6,
        gmsh_version="2.2",
    )
    assert res["displacement_relative_l2_error"] < 1e-11
    assert res["stress_relative_l2_error"] < 1e-11
    assert res["von_mises_relative_l2_error"] < 1e-11
    assert res["relative_equilibrium_residual"] < 1e-11


def test_mesh_refinement_thermoelastic_gradient_and_pure_bending():
    thermo = run_thermoelastic_gradient_refinement_study(
        material=SYNTHETIC_MATERIAL,
        levels=(("coarse", 5, 1, 1), ("medium", 10, 2, 2), ("fine", 20, 4, 4)),
        gmsh_version="4.1",
    )
    tl = thermo["levels"]
    # On uniform 1D meshes, P1 nodal displacement is superconvergent (~1e-15).
    assert all(lvl["displacement_relative_l2_error"] < 1e-12 for lvl in tl)
    # Continuous interior L2 displacement error converges at O(h^2) and stress at O(h).
    assert (
        tl[0]["displacement_continuous_relative_l2_error"]
        > tl[1]["displacement_continuous_relative_l2_error"]
        > tl[2]["displacement_continuous_relative_l2_error"]
    )
    assert tl[0]["stress_relative_l2_error"] > tl[1]["stress_relative_l2_error"] > tl[2]["stress_relative_l2_error"]
    assert tl[2]["displacement_continuous_relative_l2_error"] < 2e-2
    assert tl[2]["stress_relative_l2_error"] < 5e-2
    assert all(lvl["relative_equilibrium_residual"] < 1e-11 for lvl in tl)
    fine_rate = thermo["observed_convergence_rates"][-1]
    assert fine_rate["displacement_continuous_l2_order"] > 1.8
    assert fine_rate["stress_l2_order"] > 0.9

    bend = run_pure_bending_refinement_study(
        material=SYNTHETIC_MATERIAL,
        levels=(("coarse", 5, 1, 1), ("medium", 10, 2, 2), ("fine", 20, 4, 4)),
        gmsh_version="2.2",
    )
    bl = bend["levels"]
    assert bl[0]["displacement_relative_l2_error"] > bl[1]["displacement_relative_l2_error"] > bl[2]["displacement_relative_l2_error"]
    assert (
        bl[0]["displacement_continuous_relative_l2_error"]
        > bl[1]["displacement_continuous_relative_l2_error"]
        > bl[2]["displacement_continuous_relative_l2_error"]
    )
    assert bl[0]["stress_relative_l2_error"] > bl[1]["stress_relative_l2_error"] > bl[2]["stress_relative_l2_error"]
    assert all(lvl["relative_equilibrium_residual"] < 1e-11 for lvl in bl)
    # P1 tetrahedra exhibit classic shear locking in slender bending (L/W=5);
    # verify convergence accelerates monotonically toward O(h^2) / O(h).
    b_rates = bend["observed_convergence_rates"]
    assert b_rates[1]["displacement_continuous_l2_order"] > b_rates[0]["displacement_continuous_l2_order"]
    assert b_rates[1]["displacement_continuous_l2_order"] > 1.1
    assert b_rates[1]["stress_l2_order"] > b_rates[0]["stress_l2_order"]
    assert b_rates[1]["stress_l2_order"] > 0.4
