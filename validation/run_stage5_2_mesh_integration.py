"""Stage 5.2 runner: conformal Gmsh mesh validation, FEM integration & benchmarks.

Generates reproducible artifacts under ``results/stage5_structural/`` without
modifying any Stage 4 or earlier Stage 5 files, checkpoints, or dashboards.

IMPORTANT SCIENTIFIC DISCLOSURE:
  - The structural runs on Stator_1, Rotor_1, Stator_2, and Rotor_2 use an
    EXPLICIT SYNTHETIC ISOTROPIC test material (E=200 GPa, nu=0.30,
    alpha=12e-6 /K) and an ILLUSTRATIVE configurable hub-band clamp with the
    Stage 4 Scenario 3 illustrative radial temperature profile (870.15 -> 1490 K).
  - These are integration-verification results ONLY — NOT validated NASA EEE
    rotating-blade stress predictions.
  - MA754 (Stator_1) requires an orthotropic material model.
  - René 150 (Rotor_1, Stator_2, Rotor_2) requires traceable temperature-
    dependent properties for realistic high-temperature predictions.
  - NASA adiabatic CFD temperatures (WallTemperature=0) are NOT mixed into
    this illustrative non-adiabatic thermal benchmark.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.geometry.gmsh_reader import (  # noqa: E402
    STAGE4_BLADE_ROWS,
    load_stage4_blade_mesh,
)
from app.physics.structural_fem import (  # noqa: E402
    build_radial_band_fixed_dofs,
    solve_thermoelastic_mesh,
)
from app.physics.structural_mechanics import IsotropicMaterial  # noqa: E402
from app.physics.structural_validation import (  # noqa: E402
    run_pure_bending_refinement_study,
    run_thermoelastic_gradient_refinement_study,
    run_uniaxial_tension_benchmark,
)

# Authoritative alloy identities from NASA-CR-167955 (recorded in Stage 4 report).
NASA_CR167955_ALLOY_NOTES: dict[str, dict[str, str]] = {
    "Stator_1": {
        "documented_alloy": "MA754 (extruded ODS)",
        "required_constitutive_model": "orthotropic",
        "status": "NOT_MODELED_BY_CURRENT_ISOTROPIC_SOLVER",
    },
    "Rotor_1": {
        "documented_alloy": "René 150 (cast DS)",
        "required_constitutive_model": "temperature_dependent_anisotropic_or_DS",
        "status": "TRACEABLE_T_DEPENDENT_TABLES_ABSENT",
    },
    "Stator_2": {
        "documented_alloy": "René 150 airfoils brazed to René 80 bands",
        "required_constitutive_model": "temperature_dependent_multi_alloy_DS",
        "status": "TRACEABLE_T_DEPENDENT_TABLES_ABSENT",
    },
    "Rotor_2": {
        "documented_alloy": "René 150 (cast DS)",
        "required_constitutive_model": "temperature_dependent_anisotropic_or_DS",
        "status": "TRACEABLE_T_DEPENDENT_TABLES_ABSENT",
    },
}

# Explicit synthetic isotropic test fixture (NOT verified NASA alloy data).
ILLUSTRATIVE_MATERIAL = IsotropicMaterial(
    youngs_modulus_pa=200.0e9,
    poisson_ratio=0.30,
    thermal_expansion_per_k=12.0e-6,
)
REFERENCE_TEMPERATURE_K = 300.0
FREE_EXPANSION_TEMP_K = 500.0
ILLUSTRATIVE_RADIAL_T_ROOT_K = 870.15
ILLUSTRATIVE_RADIAL_T_TIP_K = 1490.0
HUB_BAND_FRACTION = 0.05


def _sha256_prefix(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _pick_non_collinear_anchors(nodes_m: np.ndarray) -> list[int]:
    n0 = 0
    p0 = nodes_m[n0]
    n1 = int(np.argmax(np.linalg.norm(nodes_m - p0, axis=1)))
    p1 = nodes_m[n1]
    e1 = (p1 - p0) / np.linalg.norm(p1 - p0)
    n2 = int(np.argmax(np.linalg.norm(np.cross(nodes_m - p0, e1), axis=1)))
    return [n0, n1, n2]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _generate_convergence_plot(
    thermo: dict[str, Any],
    bending: dict[str, Any],
    out_path: Path,
) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)
    for ax, study, title in (
        (axes[0], thermo, "Thermoelastic Linear-Gradient Bar\n(Gmsh 4.1 ASCII round-trip)"),
        (axes[1], bending, "Saint-Venant Pure Bending\n(Gmsh 2.2 ASCII round-trip)"),
    ):
        hs = np.array([lvl["characteristic_h_m"] for lvl in study["levels"]], dtype=float)
        du = np.array([lvl["displacement_continuous_relative_l2_error"] for lvl in study["levels"]], dtype=float)
        ds = np.array([lvl["stress_relative_l2_error"] for lvl in study["levels"]], dtype=float)
        dvm = np.array([lvl["von_mises_relative_l2_error"] for lvl in study["levels"]], dtype=float)

        ax.loglog(hs, du, "o-", linewidth=2.0, markersize=7, label="Displacement cont. L2 rel. error")
        ax.loglog(hs, ds, "s-", linewidth=2.0, markersize=7, label="Stress rel. L2 error (vol-wt)")
        ax.loglog(hs, dvm, "^--", linewidth=1.6, markersize=6, label="von Mises rel. L2 error")

        # Reference slope lines anchored to finest point.
        h_ref = np.array([hs.min(), hs.max()])
        ax.loglog(h_ref, du[-1] * (h_ref / hs[-1]) ** 2, ":", color="#555555", label="Slope 2 (O(h²))")
        ax.loglog(h_ref, ds[-1] * (h_ref / hs[-1]) ** 1, "-.", color="#888888", label="Slope 1 (O(h))")

        ax.set_xlabel("Characteristic mesh size h [m]")
        ax.set_ylabel("Relative L2 error [-]")
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
        ax.invert_xaxis()

    fig.suptitle(
        "AeroTwin Stage 5.2 — Independent Analytical FEM Mesh-Refinement Study",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return True


def main() -> None:
    out_dir = REPO_ROOT / "results" / "stage5_structural"
    fields_dir = out_dir / "fields"
    plots_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    fields_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    stage4_dir = REPO_ROOT / "results" / "stage4_solid_thermal" / "meshes_conformal"
    stage4_hashes_before = {
        p.name: _sha256_prefix(p) for p in sorted(stage4_dir.iterdir()) if p.is_file()
    }

    timestamp = datetime.now(timezone.utc).isoformat()
    mesh_reports: dict[str, Any] = {}
    blade_results: dict[str, Any] = {}

    for blade_row in STAGE4_BLADE_ROWS:
        mesh = load_stage4_blade_mesh(blade_row)
        mesh_reports[blade_row] = {
            "blade_row": blade_row,
            "source_path": f"results/stage4_solid_thermal/meshes_conformal/{blade_row}_conformal.msh",
            "gmsh_version": mesh.gmsh_version,
            "file_format": mesh.file_format,
            "source_unit": mesh.source_unit,
            "unit_scale_to_m": mesh.unit_scale_to_m,
            "zero_based_index_min": int(mesh.tetrahedra.min()),
            "zero_based_index_max": int(mesh.tetrahedra.max()),
            "has_boundary_node_data": mesh.is_boundary_node is not None,
            "boundary_node_data_matches_topology": (
                bool(int(mesh.is_boundary_node.sum()) == mesh.validation.boundary_node_count)
                if mesh.is_boundary_node is not None
                else None
            ),
            "validation": mesh.validation.to_dict(),
        }

        # Check 1: Unconstrained uniform heating (exact free-expansion anchor DOFs).
        delta_t_free = FREE_EXPANSION_TEMP_K - REFERENCE_TEMPERATURE_K
        anchors = _pick_non_collinear_anchors(mesh.nodes_m)
        p0 = mesh.nodes_m[anchors[0]]
        eps_free = ILLUSTRATIVE_MATERIAL.thermal_expansion_per_k * delta_t_free
        fixed_free = {
            3 * idx + ax: float(eps_free * (mesh.nodes_m[idx, ax] - p0[ax]))
            for idx in anchors
            for ax in (0, 1, 2)
        }
        sim_free = solve_thermoelastic_mesh(
            mesh,
            material=ILLUSTRATIVE_MATERIAL,
            temperature_k=FREE_EXPANSION_TEMP_K,
            reference_temperature_k=REFERENCE_TEMPERATURE_K,
            fixed_dofs=fixed_free,
            material_label="SYNTHETIC_ILLUSTRATIVE_ISOTROPIC_FIXTURE_NOT_NASA_ALLOY",
            boundary_condition_label=f"exact_free_expansion_anchor_nodes_{anchors}",
            thermal_case_label=f"uniform_heating_{FREE_EXPANSION_TEMP_K}K_ref_{REFERENCE_TEMPERATURE_K}K",
        )
        exact_disp_free = eps_free * (mesh.nodes_m - p0)
        free_disp_max_err_m = float(np.linalg.norm(sim_free.fem_result.displacement_m - exact_disp_free, axis=1).max())

        # Check 2: Configurable illustrative hub-band clamp + Stage 4 Scenario 3 radial profile.
        fixed_hub, hub_nodes = build_radial_band_fixed_dofs(
            mesh.nodes_m,
            radial_fraction=HUB_BAND_FRACTION,
            end="hub",
            dof_axes=(0, 1, 2),
            prescribed_displacement_m=0.0,
        )
        radii = np.sqrt(mesh.nodes_m[:, 1] ** 2 + mesh.nodes_m[:, 2] ** 2)
        eta = (radii - radii.min()) / (radii.max() - radii.min())
        temp_radial = (
            ILLUSTRATIVE_RADIAL_T_ROOT_K
            + (ILLUSTRATIVE_RADIAL_T_TIP_K - ILLUSTRATIVE_RADIAL_T_ROOT_K) * eta
        )
        sim_hub = solve_thermoelastic_mesh(
            mesh,
            material=ILLUSTRATIVE_MATERIAL,
            temperature_k=temp_radial,
            reference_temperature_k=REFERENCE_TEMPERATURE_K,
            fixed_dofs=fixed_hub,
            material_label="SYNTHETIC_ILLUSTRATIVE_ISOTROPIC_FIXTURE_NOT_NASA_ALLOY",
            boundary_condition_label=f"illustrative_hub_clamp_bottom_{int(HUB_BAND_FRACTION * 100)}pct_radial_span",
            thermal_case_label=(
                f"illustrative_stage4_scenario3_radial_{ILLUSTRATIVE_RADIAL_T_ROOT_K}K_to_{ILLUSTRATIVE_RADIAL_T_TIP_K}K"
            ),
        )

        # Persist full nodal/element fields as compressed NPZ for inspection/reproducibility.
        npz_path = fields_dir / f"{blade_row}_illustrative_hub_clamp.npz"
        np.savez_compressed(
            npz_path,
            nodes_m=mesh.nodes_m,
            tetrahedra=mesh.tetrahedra,
            temperature_k=temp_radial,
            displacement_m=sim_hub.fem_result.displacement_m,
            displacement_magnitude_m=sim_hub.summary.displacement_magnitude_m,
            element_strain=sim_hub.fem_result.element_strain,
            element_stress_pa=sim_hub.fem_result.element_stress_pa,
            element_von_mises_pa=sim_hub.fem_result.element_von_mises_pa,
            element_volume_m3=sim_hub.fem_result.element_volume_m3,
            hub_constrained_nodes=hub_nodes,
        )

        blade_results[blade_row] = {
            "blade_row": blade_row,
            "nasa_cr167955_alloy_status": NASA_CR167955_ALLOY_NOTES[blade_row],
            "is_validated_turbine_prediction": False,
            "material_fixture_si": {
                "youngs_modulus_pa": ILLUSTRATIVE_MATERIAL.youngs_modulus_pa,
                "poisson_ratio": ILLUSTRATIVE_MATERIAL.poisson_ratio,
                "thermal_expansion_per_k": ILLUSTRATIVE_MATERIAL.thermal_expansion_per_k,
                "provenance": "SYNTHETIC_ILLUSTRATIVE_ISOTROPIC_TEST_FIXTURE_NOT_MA754_OR_RENE150",
            },
            "reference_temperature_k": REFERENCE_TEMPERATURE_K,
            "free_expansion_sanity_check": {
                "temperature_k": FREE_EXPANSION_TEMP_K,
                "anchor_nodes": anchors,
                "max_displacement_error_vs_exact_m": free_disp_max_err_m,
                "max_von_mises_pa": sim_free.summary.max_von_mises_pa,
                "free_dof_residual_n": sim_free.summary.free_dof_residual_n,
                "independent_internal_force_residual_n": sim_free.summary.independent_internal_force_residual_n,
            },
            "illustrative_hub_clamp_radial_thermal_case": {
                "thermal_case_provenance": "STAGE4_SCENARIO3_ILLUSTRATIVE_NON_ADIABATIC_BENCHMARK_NOT_NASA_CFD_ADIABATIC_DATA",
                "boundary_condition_provenance": "ILLUSTRATIVE_CONFIGURABLE_HUB_BAND_CLAMP_NOT_VERIFIED_TURBINE_MOUNT",
                "hub_band_fraction": HUB_BAND_FRACTION,
                "hub_constrained_node_count": int(len(hub_nodes)),
                "radial_span_m": [float(radii.min()), float(radii.max())],
                "temperature_stats_k": sim_hub.temperature_stats_k,
                "field_archive": f"results/stage5_structural/fields/{blade_row}_illustrative_hub_clamp.npz",
                "summary": sim_hub.summary.to_metrics_dict(),
            },
        }

    # Independent closed-form analytical validation & coarse/medium/fine mesh refinement.
    uniaxial = run_uniaxial_tension_benchmark(
        material=ILLUSTRATIVE_MATERIAL,
        applied_stress_pa=100.0e6,
        gmsh_version="2.2",
    )
    thermo_refinement = run_thermoelastic_gradient_refinement_study(
        material=ILLUSTRATIVE_MATERIAL,
        delta_t_k=200.0,
        reference_temperature_k=REFERENCE_TEMPERATURE_K,
        levels=(("coarse", 5, 1, 1), ("medium", 10, 2, 2), ("fine", 20, 4, 4)),
        gmsh_version="4.1",
    )
    bending_refinement = run_pure_bending_refinement_study(
        material=ILLUSTRATIVE_MATERIAL,
        curvature_per_m=0.01,
        levels=(("coarse", 5, 1, 1), ("medium", 10, 2, 2), ("fine", 20, 4, 4)),
        gmsh_version="2.2",
    )

    plot_path = plots_dir / "stage5_2_mesh_refinement_convergence.png"
    plot_created = _generate_convergence_plot(thermo_refinement, bending_refinement, plot_path)

    stage4_hashes_after = {
        p.name: _sha256_prefix(p) for p in sorted(stage4_dir.iterdir()) if p.is_file()
    }
    if stage4_hashes_before != stage4_hashes_after:
        raise RuntimeError("Stage 4 conformal mesh files changed unexpectedly!")

    _write_json(
        out_dir / "mesh_validation_report.json",
        {
            "timestamp_utc": timestamp,
            "stage": "Stage 5.2 — Conformal Gmsh Mesh Validation",
            "all_four_meshes_valid": all(r["validation"]["is_valid"] for r in mesh_reports.values()),
            "stage4_meshes_preserved_sha256": stage4_hashes_after,
            "stage4_meshes_unchanged": stage4_hashes_before == stage4_hashes_after,
            "meshes": mesh_reports,
        },
    )

    _write_json(
        out_dir / "blade_structural_results.json",
        {
            "timestamp_utc": timestamp,
            "stage": "Stage 5.2 — Conformal Blade Mesh Structural FEM Integration",
            "validation_scope": "INTEGRATION_VERIFICATION_ONLY_NOT_VALIDATED_TURBINE_STRESS",
            "scientific_restrictions": [
                "Illustrative synthetic isotropic material properties are NOT verified NASA alloy properties.",
                "MA754 (Stator_1) requires an orthotropic material model.",
                "René 150 (Rotor_1, Stator_2, Rotor_2) requires traceable temperature-dependent properties.",
                "NASA adiabatic CFD temperatures (WallTemperature=0) are NOT mixed with the illustrative thermal benchmark.",
                "Hub-band clamp BC is an illustrative configurable constraint, not a verified turbine mount.",
            ],
            "blades": blade_results,
        },
    )

    _write_json(
        out_dir / "analytical_validation_report.json",
        {
            "timestamp_utc": timestamp,
            "stage": "Stage 5.2 — Independent Analytical FEM Validation",
            "reference_type": "closed_form_3d_continuum_linear_elasticity_and_thermoelasticity_zero_fem_reuse",
            "uniaxial_tension_patch_test": uniaxial,
            "thermoelastic_linear_gradient_bar": {
                "parameters": thermo_refinement["parameters"],
                "fine_level": thermo_refinement["levels"][-1],
            },
            "saint_venant_pure_bending": {
                "parameters": bending_refinement["parameters"],
                "fine_level": bending_refinement["levels"][-1],
            },
        },
    )

    _write_json(
        out_dir / "mesh_convergence_report.json",
        {
            "timestamp_utc": timestamp,
            "stage": "Stage 5.2 — Coarse/Medium/Fine Mesh Refinement Study",
            "convergence_plot": str(plot_path.relative_to(REPO_ROOT)).replace("\\", "/") if plot_created else None,
            "studies": {
                "thermoelastic_linear_gradient_bar": thermo_refinement,
                "saint_venant_pure_bending": bending_refinement,
            },
        },
    )

    print("Stage 5.2 reports written to:", out_dir)
    print("  All 4 Stage 4 meshes valid:", all(r["validation"]["is_valid"] for r in mesh_reports.values()))
    print("  Stage 4 SHA-256 unchanged:", stage4_hashes_before == stage4_hashes_after)
    print("  Convergence plot created:", plot_created)
    print("  Uniaxial disp rel L2 err:", f"{uniaxial['displacement_relative_l2_error']:.3e}")
    print("  Uniaxial stress rel L2 err:", f"{uniaxial['stress_relative_l2_error']:.3e}")
    print("  Thermo-grad fine disp/stress rel L2 err:",
          f"{thermo_refinement['levels'][-1]['displacement_relative_l2_error']:.3e} / "
          f"{thermo_refinement['levels'][-1]['stress_relative_l2_error']:.3e}")
    print("  Thermo-grad fine rates (u, sig):",
          thermo_refinement["observed_convergence_rates"][-1]["displacement_l2_order"],
          thermo_refinement["observed_convergence_rates"][-1]["stress_l2_order"])
    print("  Pure-bending fine disp/stress rel L2 err:",
          f"{bending_refinement['levels'][-1]['displacement_relative_l2_error']:.3e} / "
          f"{bending_refinement['levels'][-1]['stress_relative_l2_error']:.3e}")
    print("  Pure-bending fine rates (u, sig):",
          bending_refinement["observed_convergence_rates"][-1]["displacement_l2_order"],
          bending_refinement["observed_convergence_rates"][-1]["stress_l2_order"])


if __name__ == "__main__":
    main()
