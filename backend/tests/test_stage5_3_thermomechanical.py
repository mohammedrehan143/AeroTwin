"""Stage 5.3 tests: centrifugal, pressure, T-dependent materials & superposition."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.geometry.gmsh_reader import STAGE4_BLADE_ROWS, load_stage4_blade_mesh  # noqa: E402
from app.physics.structural_fem import (  # noqa: E402
    build_radial_band_fixed_dofs,
    solve_thermoelastic_mesh,
)
from app.physics.structural_loads import (  # noqa: E402
    CentrifugalLoadSpec,
    PressureLoadSpec,
    assemble_centrifugal_nodal_forces,
    assemble_pressure_nodal_forces,
    compute_centrifugal_acceleration,
    extract_outward_boundary_triangles,
)
from app.physics.structural_mechanics import (  # noqa: E402
    IsotropicMaterial,
    TemperatureDependentIsotropicMaterial,
)
from app.physics.structural_validation import (  # noqa: E402
    generate_structured_bar_tet_mesh,
    run_centrifugal_bar_refinement_study,
    run_pressure_validation_benchmarks,
    run_temperature_dependent_material_benchmark,
)

# Synthetic fixtures ONLY — NOT verified NASA alloy properties or operating speeds.
SYNTHETIC_MATERIAL = IsotropicMaterial(200.0e9, 0.30, 12.0e-6)


def test_centrifugal_acceleration_and_arbitrary_axis_total_force():
    pts = np.array([[0.0, 0.3, 0.4], [1.0, 0.3, 0.4], [0.0, 0.0, 0.0]], dtype=float)
    # Rotation around x-axis through (0, 0, 0): axial x component has zero effect.
    acc = compute_centrifugal_acceleration(
        pts, angular_velocity_rad_s=100.0, axis_direction=(2.0, 0.0, 0.0), axis_origin_m=(0.0, 0.0, 0.0)
    )
    np.testing.assert_allclose(acc[0], [0.0, 3000.0, 4000.0])
    np.testing.assert_allclose(acc[1], [0.0, 3000.0, 4000.0])
    np.testing.assert_allclose(acc[2], [0.0, 0.0, 0.0])

    # Exact total force = rho * V * omega^2 * r_perp(centroid) for arbitrary tilted axis & origin.
    bar = generate_structured_bar_tet_mesh(0.10, 0.02, 0.03, 3, 2, 2)
    rho = 7800.0
    omega = 400.0
    axis = np.array([1.0, 1.0, 0.5])
    origin = np.array([-0.1, 0.05, -0.2])
    spec = CentrifugalLoadSpec(
        angular_velocity_rad_s=omega,
        axis_direction=tuple(axis.tolist()),
        axis_origin_m=tuple(origin.tolist()),
        density_kg_m3=rho,
    )
    forces, meta = assemble_centrifugal_nodal_forces(bar.nodes_m, bar.tetrahedra, spec)
    a_unit = axis / np.linalg.norm(axis)
    centroid = np.array([0.05, 0.01, 0.015])
    r = centroid - origin
    r_perp = r - np.dot(r, a_unit) * a_unit
    exact_total = rho * (0.10 * 0.02 * 0.03) * (omega ** 2) * r_perp

    np.testing.assert_allclose(np.sum(forces, axis=0), exact_total, rtol=1e-13, atol=1e-10)
    assert meta["total_mass_kg"] == pytest.approx(rho * 0.10 * 0.02 * 0.03, rel=1e-13)

    # Nodal-varying density matching a constant scalar must match identically.
    nodal_rho = np.full(len(bar.nodes_m), rho)
    forces_n, _ = assemble_centrifugal_nodal_forces(
        bar.nodes_m, bar.tetrahedra, spec, nodal_density_kg_m3=nodal_rho
    )
    np.testing.assert_allclose(forces_n, forces, rtol=1e-13, atol=1e-10)

    # Zero angular velocity produces exact zero forces.
    zero_spec = CentrifugalLoadSpec(0.0, (1.0, 0.0, 0.0), (0.0, 0.0, 0.0), density_kg_m3=rho)
    f_zero, _ = assemble_centrifugal_nodal_forces(bar.nodes_m, bar.tetrahedra, zero_spec)
    np.testing.assert_array_equal(f_zero, 0.0)


def test_centrifugal_analytical_spinning_bar_and_refinement():
    study = run_centrifugal_bar_refinement_study(
        youngs_modulus_pa=200.0e9,
        density_kg_m3=8000.0,
        angular_velocity_rad_s=500.0,
        levels=(("coarse", 4, 2, 1), ("medium", 8, 4, 2), ("fine", 16, 8, 4)),
        gmsh_version="4.1",
    )
    assert all(c["relative_total_force_error"] < 1e-13 for c in study["total_force_checks"])
    assert all(c["transverse_force_residual_n"] < 1e-11 for c in study["total_force_checks"])

    levels = study["levels"]
    assert (
        levels[0]["displacement_continuous_relative_l2_error"]
        > levels[1]["displacement_continuous_relative_l2_error"]
        > levels[2]["displacement_continuous_relative_l2_error"]
    )
    assert (
        levels[0]["stress_relative_l2_error"]
        > levels[1]["stress_relative_l2_error"]
        > levels[2]["stress_relative_l2_error"]
    )
    assert all(lvl["relative_equilibrium_residual"] < 1e-11 for lvl in levels)
    fine_rate = study["observed_convergence_rates"][-1]
    assert fine_rate["displacement_continuous_l2_order"] > 1.85
    assert fine_rate["stress_l2_order"] > 0.95


def test_pressure_extraction_excludes_internal_faces_and_validates_analytical():
    bar = generate_structured_bar_tet_mesh(0.08, 0.02, 0.02, 4, 2, 2)
    b_faces, normals, areas = extract_outward_boundary_triangles(bar.nodes_m, bar.tetrahedra)
    # Surface area of 0.08 x 0.02 x 0.02 prism: 2*(0.0016 + 0.0016 + 0.0004) = 0.0072 m^2.
    assert np.sum(areas) == pytest.approx(0.0072, rel=1e-13)
    # Exterior boundary faces of 4x2x2 surface grid: 2*(4*2*2 + 4*2*2 + 2*2*2) = 80 tris.
    assert len(b_faces) == 80
    assert normals.shape == (80, 3)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-14)

    # Inward vs outward direction must flip nodal forces identically.
    p_in = PressureLoadSpec(1.5e6, direction="inward_normal", face_selector="coordinate_band", coord_axis=0, coord_min_m=0.079)
    p_out = PressureLoadSpec(1.5e6, direction="outward_normal", face_selector="coordinate_band", coord_axis=0, coord_min_m=0.079)
    f_in, m_in = assemble_pressure_nodal_forces(bar.nodes_m, bar.tetrahedra, p_in)
    f_out, _ = assemble_pressure_nodal_forces(bar.nodes_m, bar.tetrahedra, p_out)
    np.testing.assert_allclose(f_in, -f_out, atol=1e-12)
    assert m_in["internal_faces_loaded"] == 0

    # Independent closed-form analytical benchmarks: hydrostatic + one-sided compression.
    bench = run_pressure_validation_benchmarks(material=SYNTHETIC_MATERIAL, pressure_pa=2.0e6)
    hydro = bench["hydrostatic_all_boundary"]
    assert hydro["closed_surface_force_balance_rel"] < 1e-13
    assert hydro["divergence_theorem_volume_rel_error"] < 1e-13
    assert hydro["displacement_relative_l2_error"] < 1e-11
    assert hydro["stress_relative_l2_error"] < 1e-11
    assert hydro["max_von_mises_pa"] < 1e-3
    assert hydro["relative_equilibrium_residual"] < 1e-11

    comp = bench["one_sided_end_compression"]
    assert comp["internal_faces_loaded"] == 0
    assert comp["net_force_rel_error"] < 1e-13
    assert comp["displacement_relative_l2_error"] < 1e-11
    assert comp["stress_relative_l2_error"] < 1e-11
    assert comp["von_mises_relative_l2_error"] < 1e-11
    assert comp["relative_equilibrium_residual"] < 1e-11


def test_temperature_dependent_material_interpolation_and_guards():
    mat = TemperatureDependentIsotropicMaterial(
        temperatures_k=np.array([300.0, 700.0, 1100.0]),
        youngs_modulus_pa=np.array([210.0e9, 180.0e9, 150.0e9]),
        poisson_ratio=np.array([0.28, 0.30, 0.32]),
        thermal_expansion_per_k=np.array([10.0e-6, 14.0e-6, 18.0e-6]),
        density_kg_m3=np.array([8200.0, 8100.0, 8000.0]),
        name="synthetic_table",
        provenance="SYNTHETIC_TEST_FIXTURE",
        is_validated_alloy_data=False,
    )
    snap = mat.evaluate(500.0)
    assert snap.youngs_modulus_pa == pytest.approx(195.0e9)
    assert snap.poisson_ratio == pytest.approx(0.29)
    assert snap.thermal_expansion_per_k == pytest.approx(12.0e-6)
    assert float(mat.density_at(500.0)) == pytest.approx(8150.0)

    # Integrated thermal strain reverses sign cleanly when T < T_ref.
    e_pos = mat.integrated_thermal_strain_scalar(900.0, 300.0)
    e_neg = mat.integrated_thermal_strain_scalar(300.0, 900.0)
    assert e_pos == pytest.approx(7.8e-3)
    assert e_neg == pytest.approx(-7.8e-3)

    # Out-of-range raises by default; clamp mode explicitly clamps.
    with pytest.raises(ValueError, match="outside material table range"):
        mat.evaluate(1200.0)
    mat_clamp = TemperatureDependentIsotropicMaterial(
        temperatures_k=np.array([300.0, 700.0]),
        youngs_modulus_pa=np.array([200.0e9, 180.0e9]),
        poisson_ratio=np.array([0.30, 0.31]),
        thermal_expansion_per_k=np.array([12.0e-6, 14.0e-6]),
        density_kg_m3=np.array([8000.0, 7900.0]),
        extrapolation_policy="clamp",
    )
    assert mat_clamp.evaluate(1200.0).youngs_modulus_pa == pytest.approx(180.0e9)

    # MA754 guard prevents claiming validated isotropic status.
    with pytest.raises(ValueError, match="orthotropic"):
        TemperatureDependentIsotropicMaterial(
            temperatures_k=np.array([300.0, 700.0]),
            youngs_modulus_pa=np.array([200.0e9, 180.0e9]),
            poisson_ratio=np.array([0.30, 0.30]),
            thermal_expansion_per_k=np.array([12.0e-6, 13.0e-6]),
            density_kg_m3=np.array([8000.0, 7900.0]),
            name="MA754",
            is_validated_alloy_data=True,
        )

    # Analytical FEM benchmark for T-dependent material.
    res = run_temperature_dependent_material_benchmark()
    assert res["constrained_relative_stress_error"] < 1e-13
    assert res["constrained_max_shear_stress_pa"] < 1e-3
    assert res["constrained_max_von_mises_pa"] < 1e-3
    assert res["free_expansion_max_disp_error_m"] < 1e-13
    assert res["free_expansion_max_von_mises_pa"] < 1e-2


def test_linear_load_superposition_on_stage4_blade_mesh():
    mesh = load_stage4_blade_mesh("Rotor_1")
    assert mesh.validation.is_valid
    fixed, _ = build_radial_band_fixed_dofs(mesh.nodes_m, radial_fraction=0.05, end="hub")
    radii = np.sqrt(mesh.nodes_m[:, 1] ** 2 + mesh.nodes_m[:, 2] ** 2)
    eta = (radii - radii.min()) / (radii.max() - radii.min())
    temp_radial = 870.15 + (1490.0 - 870.15) * eta
    t_ref = 300.0

    cf = CentrifugalLoadSpec(
        angular_velocity_rad_s=500.0,
        axis_direction=(1.0, 0.0, 0.0),
        axis_origin_m=(0.0, 0.0, 0.0),
        density_kg_m3=8000.0,
        label="synthetic_superposition_cf",
    )
    pr = PressureLoadSpec(
        pressure_pa=100.0e3,
        direction="inward_normal",
        face_selector="normal_alignment",
        radial_axis_exclude=0,
        max_abs_radial_normal=0.7,
        label="synthetic_superposition_pressure",
    )

    sim_th = solve_thermoelastic_mesh(
        mesh, material=SYNTHETIC_MATERIAL, temperature_k=temp_radial, reference_temperature_k=t_ref, fixed_dofs=fixed
    )
    sim_cf = solve_thermoelastic_mesh(
        mesh, material=SYNTHETIC_MATERIAL, temperature_k=t_ref, reference_temperature_k=t_ref, fixed_dofs=fixed, centrifugal_load=cf
    )
    sim_pr = solve_thermoelastic_mesh(
        mesh, material=SYNTHETIC_MATERIAL, temperature_k=t_ref, reference_temperature_k=t_ref, fixed_dofs=fixed, pressure_load=pr
    )
    sim_comb = solve_thermoelastic_mesh(
        mesh,
        material=SYNTHETIC_MATERIAL,
        temperature_k=temp_radial,
        reference_temperature_k=t_ref,
        fixed_dofs=fixed,
        centrifugal_load=cf,
        pressure_load=pr,
    )

    u_sum = sim_th.fem_result.displacement_m + sim_cf.fem_result.displacement_m + sim_pr.fem_result.displacement_m
    s_sum = sim_th.fem_result.element_stress_pa + sim_cf.fem_result.element_stress_pa + sim_pr.fem_result.element_stress_pa

    u_rel_err = np.linalg.norm(sim_comb.fem_result.displacement_m - u_sum) / np.linalg.norm(sim_comb.fem_result.displacement_m)
    s_rel_err = np.linalg.norm(sim_comb.fem_result.element_stress_pa - s_sum) / np.linalg.norm(sim_comb.fem_result.element_stress_pa)
    assert u_rel_err < 1e-12
    assert s_rel_err < 1e-12
    for sim in (sim_th, sim_cf, sim_pr, sim_comb):
        assert sim.summary.relative_equilibrium_residual < 1e-11
        assert sim.provenance["is_validated_turbine_prediction"] is False


def test_invalid_material_and_loading_inputs_rejected():
    # Unsorted temperatures.
    with pytest.raises(ValueError, match="strictly increasing"):
        TemperatureDependentIsotropicMaterial(
            temperatures_k=np.array([700.0, 300.0]),
            youngs_modulus_pa=np.array([180.0e9, 200.0e9]),
            poisson_ratio=np.array([0.30, 0.30]),
            thermal_expansion_per_k=np.array([12.0e-6, 12.0e-6]),
            density_kg_m3=np.array([8000.0, 8000.0]),
        )
    # Negative density.
    with pytest.raises(ValueError, match="density_kg_m3"):
        CentrifugalLoadSpec(100.0, (1.0, 0.0, 0.0), (0.0, 0.0, 0.0), density_kg_m3=-100.0)
    # Zero axis direction.
    with pytest.raises(ValueError, match="non-zero"):
        CentrifugalLoadSpec(100.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), density_kg_m3=8000.0)
    # Missing density with constant IsotropicMaterial.
    mesh = load_stage4_blade_mesh("Rotor_1")
    fixed, _ = build_radial_band_fixed_dofs(mesh.nodes_m, radial_fraction=0.05, end="hub")
    with pytest.raises(ValueError, match="Density must be explicitly supplied"):
        solve_thermoelastic_mesh(
            mesh,
            material=SYNTHETIC_MATERIAL,
            temperature_k=300.0,
            reference_temperature_k=300.0,
            fixed_dofs=fixed,
            centrifugal_load=CentrifugalLoadSpec(100.0, (1.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        )
    # Out-of-range explicit boundary face index.
    bar = generate_structured_bar_tet_mesh(0.05, 0.02, 0.02, 2, 1, 1)
    with pytest.raises(ValueError, match="out of range"):
        assemble_pressure_nodal_forces(
            bar.nodes_m,
            bar.tetrahedra,
            PressureLoadSpec(1e5, face_selector="explicit_face_indices", face_indices=(9999,)),
        )
    # Verify all four Stage 4 blade meshes remain intact.
    for row in STAGE4_BLADE_ROWS:
        assert load_stage4_blade_mesh(row).validation.is_valid
