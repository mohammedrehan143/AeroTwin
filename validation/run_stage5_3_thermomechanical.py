"""Stage 5.3 runner: advanced thermo-mechanical loading & validation artifacts.

Writes all reports, compressed NPZ fields, and plots under
``results/stage5_3_thermomechanical/`` without modifying any Stage 4 or
Stage 5.2 artifacts, checkpoints, or dashboards.

IMPORTANT SCIENTIFIC DISCLOSURE:
  - Material constants (E=200 GPa, nu=0.30, alpha=12e-6 /K, rho=8000 kg/m^3),
    angular velocity for rotors (500 rad/s), and uniform inward airfoil pressure
    (100 kPa) are EXPLICIT SYNTHETIC ILLUSTRATIVE TEST INPUTS — NOT verified
    MA754/René 150 properties, NOT NASA operating RPMs, and NOT NASA CFD gas
    pressures.
  - Stator_1 and Stator_2 are stationary vanes (omega = 0.0 rad/s).
  - NASA adiabatic CFD temperatures (WallTemperature=0) are NOT mixed with the
    Stage 4 Scenario 3 illustrative radial temperature profile.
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

from app.geometry.gmsh_reader import STAGE4_BLADE_ROWS, load_stage4_blade_mesh  # noqa: E402
from app.physics.structural_fem import (  # noqa: E402
    build_radial_band_fixed_dofs,
    solve_thermoelastic_mesh,
)
from app.physics.structural_loads import (  # noqa: E402
    CentrifugalLoadSpec,
    PressureLoadSpec,
    assemble_pressure_nodal_forces,
)
from app.physics.structural_mechanics import (  # noqa: E402
    IsotropicMaterial,
    TemperatureDependentIsotropicMaterial,
)
from app.physics.structural_validation import (  # noqa: E402
    run_centrifugal_bar_refinement_study,
    run_pressure_validation_benchmarks,
    run_temperature_dependent_material_benchmark,
)

NASA_CR167955_ALLOY_NOTES: dict[str, dict[str, str]] = {
    "Stator_1": {
        "documented_alloy": "MA754 (extruded ODS)",
        "required_constitutive_model": "orthotropic",
        "is_isotropic_valid": "false",
    },
    "Rotor_1": {
        "documented_alloy": "René 150 (cast DS)",
        "required_constitutive_model": "temperature_dependent_anisotropic_or_DS",
        "is_isotropic_valid": "unverified",
    },
    "Stator_2": {
        "documented_alloy": "René 150 airfoils brazed to René 80 bands",
        "required_constitutive_model": "temperature_dependent_multi_alloy_DS",
        "is_isotropic_valid": "unverified",
    },
    "Rotor_2": {
        "documented_alloy": "René 150 (cast DS)",
        "required_constitutive_model": "temperature_dependent_anisotropic_or_DS",
        "is_isotropic_valid": "unverified",
    },
}

# Explicit synthetic illustrative parameters (NOT verified NASA data).
ILLUSTRATIVE_MATERIAL = IsotropicMaterial(
    youngs_modulus_pa=200.0e9,
    poisson_ratio=0.30,
    thermal_expansion_per_k=12.0e-6,
)
ILLUSTRATIVE_DENSITY_KG_M3 = 8000.0
ILLUSTRATIVE_ROTOR_OMEGA_RAD_S = 500.0  # Synthetic round test value (~4,775 RPM), NOT NASA RPM.
ILLUSTRATIVE_AIRFOIL_PRESSURE_PA = 100.0e3  # Synthetic uniform test pressure, NOT CFD pressure.
REFERENCE_TEMPERATURE_K = 300.0
ILLUSTRATIVE_T_ROOT_K = 870.15
ILLUSTRATIVE_T_TIP_K = 1490.0
HUB_BAND_FRACTION = 0.05

# Synthetic T-dependent table used solely to exercise interpolation & solver plumbing.
SYNTHETIC_T_DEP_TABLE = TemperatureDependentIsotropicMaterial(
    temperatures_k=np.array([300.0, 700.0, 1100.0, 1500.0]),
    youngs_modulus_pa=np.array([210.0e9, 185.0e9, 160.0e9, 130.0e9]),
    poisson_ratio=np.array([0.28, 0.30, 0.32, 0.34]),
    thermal_expansion_per_k=np.array([10.0e-6, 12.5e-6, 15.0e-6, 17.5e-6]),
    density_kg_m3=np.array([8200.0, 8100.0, 8000.0, 7900.0]),
    name="SYNTHETIC_ILLUSTRATIVE_T_DEP_ISOTROPIC_DEMO",
    provenance="SYNTHETIC_ILLUSTRATIVE_DEMO_TABLE_NOT_RENE150_OR_MA754",
    is_validated_alloy_data=False,
    extrapolation_policy="raise",
)


def _sha256_prefix(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _snapshot_hashes(paths: list[Path]) -> dict[str, str]:
    return {
        str(p.relative_to(REPO_ROOT)).replace("\\", "/"): _sha256_prefix(p)
        for p in sorted(paths)
        if p.is_file()
    }


def _generate_summary_plot(
    cf_study: dict[str, Any],
    blade_cases: dict[str, Any],
    out_path: Path,
) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=160)

    # Left: Centrifugal spinning bar analytical convergence.
    ax = axes[0]
    hs = np.array([lvl["characteristic_h_m"] for lvl in cf_study["levels"]], dtype=float)
    du = np.array([lvl["displacement_continuous_relative_l2_error"] for lvl in cf_study["levels"]], dtype=float)
    ds = np.array([lvl["stress_relative_l2_error"] for lvl in cf_study["levels"]], dtype=float)
    ax.loglog(hs, du, "o-", linewidth=2.0, markersize=7, label="Displacement cont. L2 rel. error")
    ax.loglog(hs, ds, "s-", linewidth=2.0, markersize=7, label="Stress rel. L2 error (vol-wt)")
    h_ref = np.array([hs.min(), hs.max()])
    ax.loglog(h_ref, du[-1] * (h_ref / hs[-1]) ** 2, ":", color="#555555", label="Slope 2 (O(h²))")
    ax.loglog(h_ref, ds[-1] * (h_ref / hs[-1]) ** 1, "-.", color="#888888", label="Slope 1 (O(h))")
    ax.set_xlabel("Characteristic mesh size h [m]")
    ax.set_ylabel("Relative L2 error [-]")
    ax.set_title("Analytical Centrifugal Bar Convergence\n(nu = 0, Gmsh 4.1 ASCII round-trip)", fontsize=10.5)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    ax.invert_xaxis()

    # Right: Load-case avg von Mises stress [MPa] across the 4 blade meshes (illustrative!).
    ax2 = axes[1]
    rows = list(STAGE4_BLADE_ROWS)
    x = np.arange(len(rows))
    width = 0.2
    case_keys = [
        ("thermal_only", "Thermal only"),
        ("centrifugal_only", "Centrifugal only"),
        ("pressure_only", "Pressure only"),
        ("combined_thermal_mechanical", "Combined"),
    ]
    for idx, (ckey, label) in enumerate(case_keys):
        vals = [
            blade_cases[r]["load_cases"][ckey]["summary"]["avg_von_mises_pa"] * 1e-6
            for r in rows
        ]
        ax2.bar(x + (idx - 1.5) * width, vals, width=width, label=label)
    ax2.set_xticks(x)
    ax2.set_xticklabels(rows)
    ax2.set_ylabel("Avg element von Mises stress [MPa]")
    ax2.set_title("Illustrative Load Cases (Avg von Mises)\nSYNTHETIC inputs — NOT validated NASA stress", fontsize=10.0)
    ax2.set_yscale("log")
    ax2.grid(True, axis="y", which="both", alpha=0.3)
    ax2.legend(fontsize=8)

    fig.suptitle(
        "AeroTwin Stage 5.3 — Advanced Thermo-Mechanical Loading Validation",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return True


def main() -> None:
    out_dir = REPO_ROOT / "results" / "stage5_3_thermomechanical"
    fields_dir = out_dir / "fields"
    plots_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    fields_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    protected_paths = [
        *sorted((REPO_ROOT / "results" / "stage4_solid_thermal" / "meshes_conformal").iterdir()),
        *sorted((REPO_ROOT / "results" / "stage5_structural").glob("*.json")),
    ]
    hashes_before = _snapshot_hashes(protected_paths)
    timestamp = datetime.now(timezone.utc).isoformat()

    blade_outputs: dict[str, Any] = {}
    for blade_row in STAGE4_BLADE_ROWS:
        mesh = load_stage4_blade_mesh(blade_row)
        fixed_hub, hub_nodes = build_radial_band_fixed_dofs(
            mesh.nodes_m,
            radial_fraction=HUB_BAND_FRACTION,
            end="hub",
            dof_axes=(0, 1, 2),
            prescribed_displacement_m=0.0,
        )
        radii = np.sqrt(mesh.nodes_m[:, 1] ** 2 + mesh.nodes_m[:, 2] ** 2)
        eta = (radii - radii.min()) / (radii.max() - radii.min())
        temp_radial = ILLUSTRATIVE_T_ROOT_K + (ILLUSTRATIVE_T_TIP_K - ILLUSTRATIVE_T_ROOT_K) * eta

        is_rotor = blade_row.startswith("Rotor_")
        omega = ILLUSTRATIVE_ROTOR_OMEGA_RAD_S if is_rotor else 0.0
        cf_label = (
            f"SYNTHETIC_ROTOR_TEST_OMEGA_{omega}rad_s_NOT_NASA_RPM"
            if is_rotor
            else "STATIONARY_STATOR_VANE_OMEGA_0"
        )
        cf_spec = CentrifugalLoadSpec(
            angular_velocity_rad_s=omega,
            axis_direction=(1.0, 0.0, 0.0),
            axis_origin_m=(0.0, 0.0, 0.0),
            density_kg_m3=ILLUSTRATIVE_DENSITY_KG_M3,
            label=cf_label,
            is_validated_operating_condition=False,
        )
        p_spec = PressureLoadSpec(
            pressure_pa=ILLUSTRATIVE_AIRFOIL_PRESSURE_PA,
            direction="inward_normal",
            face_selector="normal_alignment",
            radial_axis_exclude=0,
            max_abs_radial_normal=0.7,
            label="SYNTHETIC_UNIFORM_AIRFOIL_PRESSURE_100kPa_NOT_CFD_PRESSURE",
            is_validated_operating_condition=False,
        )
        # Also run a separate closed-surface hydrostatic net-force check on each blade mesh.
        _, p_all_meta = assemble_pressure_nodal_forces(
            mesh.nodes_m,
            mesh.tetrahedra,
            PressureLoadSpec(
                pressure_pa=ILLUSTRATIVE_AIRFOIL_PRESSURE_PA,
                direction="inward_normal",
                face_selector="all_boundary",
                label="closed_surface_hydrostatic_check",
            ),
        )

        sim_th = solve_thermoelastic_mesh(
            mesh,
            material=ILLUSTRATIVE_MATERIAL,
            temperature_k=temp_radial,
            reference_temperature_k=REFERENCE_TEMPERATURE_K,
            fixed_dofs=fixed_hub,
            material_label="SYNTHETIC_ILLUSTRATIVE_ISOTROPIC_FIXTURE_NOT_NASA_ALLOY",
            boundary_condition_label="illustrative_hub_clamp_bottom_5pct_radial_span",
            thermal_case_label="stage4_scenario3_illustrative_radial_870.15_to_1490K",
            load_case_name="thermal_only",
        )
        sim_cf = solve_thermoelastic_mesh(
            mesh,
            material=ILLUSTRATIVE_MATERIAL,
            temperature_k=REFERENCE_TEMPERATURE_K,
            reference_temperature_k=REFERENCE_TEMPERATURE_K,
            fixed_dofs=fixed_hub,
            centrifugal_load=cf_spec,
            material_label="SYNTHETIC_ILLUSTRATIVE_ISOTROPIC_FIXTURE_NOT_NASA_ALLOY",
            boundary_condition_label="illustrative_hub_clamp_bottom_5pct_radial_span",
            thermal_case_label="isothermal_T_eq_T_ref_300K",
            load_case_name="centrifugal_only",
        )
        sim_pr = solve_thermoelastic_mesh(
            mesh,
            material=ILLUSTRATIVE_MATERIAL,
            temperature_k=REFERENCE_TEMPERATURE_K,
            reference_temperature_k=REFERENCE_TEMPERATURE_K,
            fixed_dofs=fixed_hub,
            pressure_load=p_spec,
            material_label="SYNTHETIC_ILLUSTRATIVE_ISOTROPIC_FIXTURE_NOT_NASA_ALLOY",
            boundary_condition_label="illustrative_hub_clamp_bottom_5pct_radial_span",
            thermal_case_label="isothermal_T_eq_T_ref_300K",
            load_case_name="pressure_only",
        )
        sim_comb = solve_thermoelastic_mesh(
            mesh,
            material=ILLUSTRATIVE_MATERIAL,
            temperature_k=temp_radial,
            reference_temperature_k=REFERENCE_TEMPERATURE_K,
            fixed_dofs=fixed_hub,
            centrifugal_load=cf_spec,
            pressure_load=p_spec,
            material_label="SYNTHETIC_ILLUSTRATIVE_ISOTROPIC_FIXTURE_NOT_NASA_ALLOY",
            boundary_condition_label="illustrative_hub_clamp_bottom_5pct_radial_span",
            thermal_case_label="stage4_scenario3_illustrative_radial_870.15_to_1490K",
            load_case_name="combined_thermal_mechanical",
        )

        # Verify exact linear superposition across thermal + centrifugal + pressure.
        u_sum = (
            sim_th.fem_result.displacement_m
            + sim_cf.fem_result.displacement_m
            + sim_pr.fem_result.displacement_m
        )
        s_sum = (
            sim_th.fem_result.element_stress_pa
            + sim_cf.fem_result.element_stress_pa
            + sim_pr.fem_result.element_stress_pa
        )
        sup_disp_rel = float(
            np.linalg.norm(sim_comb.fem_result.displacement_m - u_sum)
            / max(np.linalg.norm(sim_comb.fem_result.displacement_m), 1e-30)
        )
        sup_stress_rel = float(
            np.linalg.norm(sim_comb.fem_result.element_stress_pa - s_sum)
            / max(np.linalg.norm(sim_comb.fem_result.element_stress_pa), 1e-30)
        )

        load_case_entries: dict[str, Any] = {}
        for case_key, sim in (
            ("thermal_only", sim_th),
            ("centrifugal_only", sim_cf),
            ("pressure_only", sim_pr),
            ("combined_thermal_mechanical", sim_comb),
        ):
            npz_path = fields_dir / f"{blade_row}_{case_key}.npz"
            np.savez_compressed(
                npz_path,
                nodes_m=mesh.nodes_m,
                tetrahedra=mesh.tetrahedra,
                displacement_m=sim.fem_result.displacement_m,
                displacement_magnitude_m=sim.summary.displacement_magnitude_m,
                element_strain=sim.fem_result.element_strain,
                element_stress_pa=sim.fem_result.element_stress_pa,
                element_von_mises_pa=sim.fem_result.element_von_mises_pa,
                element_volume_m3=sim.fem_result.element_volume_m3,
                hub_constrained_nodes=hub_nodes,
            )
            load_case_entries[case_key] = {
                "field_archive": str(npz_path.relative_to(REPO_ROOT)).replace("\\", "/"),
                "temperature_stats_k": sim.temperature_stats_k,
                "load_metadata": sim.load_metadata,
                "summary": sim.summary.to_metrics_dict(),
                "is_validated_turbine_prediction": False,
            }

        blade_outputs[blade_row] = {
            "blade_row": blade_row,
            "is_rotor": is_rotor,
            "nasa_cr167955_alloy_status": NASA_CR167955_ALLOY_NOTES[blade_row],
            "mesh_valid": mesh.validation.is_valid,
            "node_count": mesh.validation.node_count,
            "element_count": mesh.validation.element_count,
            "hub_constrained_node_count": int(len(hub_nodes)),
            "closed_surface_hydrostatic_check": {
                "net_force_magnitude_n": p_all_meta["net_force_magnitude_n"],
                "relative_force_balance": float(
                    p_all_meta["net_force_magnitude_n"] / max(p_all_meta["sum_abs_face_force_n"], 1e-30)
                ),
                "divergence_theorem_volume_rel_error": p_all_meta["divergence_theorem_volume_rel_error"],
                "internal_faces_loaded": p_all_meta["internal_faces_loaded"],
            },
            "linear_superposition_check": {
                "displacement_relative_l2_diff": sup_disp_rel,
                "stress_relative_l2_diff": sup_stress_rel,
            },
            "load_cases": load_case_entries,
        }

    # Separate synthetic temperature-dependent isotropic material demonstration on Rotor_1.
    r1_mesh = load_stage4_blade_mesh("Rotor_1")
    r1_fixed, _ = build_radial_band_fixed_dofs(r1_mesh.nodes_m, radial_fraction=HUB_BAND_FRACTION, end="hub")
    r1_rad = np.sqrt(r1_mesh.nodes_m[:, 1] ** 2 + r1_mesh.nodes_m[:, 2] ** 2)
    r1_temp = ILLUSTRATIVE_T_ROOT_K + (ILLUSTRATIVE_T_TIP_K - ILLUSTRATIVE_T_ROOT_K) * (
        (r1_rad - r1_rad.min()) / (r1_rad.max() - r1_rad.min())
    )
    r1_tdep_sim = solve_thermoelastic_mesh(
        r1_mesh,
        material=SYNTHETIC_T_DEP_TABLE,
        temperature_k=r1_temp,
        reference_temperature_k=REFERENCE_TEMPERATURE_K,
        fixed_dofs=r1_fixed,
        centrifugal_load=CentrifugalLoadSpec(
            angular_velocity_rad_s=ILLUSTRATIVE_ROTOR_OMEGA_RAD_S,
            axis_direction=(1.0, 0.0, 0.0),
            axis_origin_m=(0.0, 0.0, 0.0),
            density_kg_m3=None,  # Automatically evaluated from rho(T)!
            label="SYNTHETIC_T_DEP_ROTOR1_DEMO",
        ),
        pressure_load=PressureLoadSpec(
            pressure_pa=ILLUSTRATIVE_AIRFOIL_PRESSURE_PA,
            direction="inward_normal",
            face_selector="normal_alignment",
            radial_axis_exclude=0,
            max_abs_radial_normal=0.7,
            label="SYNTHETIC_T_DEP_ROTOR1_PRESSURE_DEMO",
        ),
        material_label=SYNTHETIC_T_DEP_TABLE.name,
        boundary_condition_label="illustrative_hub_clamp_bottom_5pct_radial_span",
        thermal_case_label="stage4_scenario3_illustrative_radial_870.15_to_1490K",
        load_case_name="rotor1_synthetic_t_dependent_combined_demo",
    )

    # Independent closed-form analytical validation & convergence studies.
    cf_study = run_centrifugal_bar_refinement_study(
        youngs_modulus_pa=200.0e9,
        density_kg_m3=ILLUSTRATIVE_DENSITY_KG_M3,
        angular_velocity_rad_s=ILLUSTRATIVE_ROTOR_OMEGA_RAD_S,
        levels=(("coarse", 4, 2, 1), ("medium", 8, 4, 2), ("fine", 16, 8, 4)),
        gmsh_version="4.1",
    )
    pressure_bench = run_pressure_validation_benchmarks(
        material=ILLUSTRATIVE_MATERIAL,
        pressure_pa=2.0e6,
    )
    tdep_bench = run_temperature_dependent_material_benchmark()

    plot_path = plots_dir / "stage5_3_validation_and_load_cases.png"
    plot_created = _generate_summary_plot(cf_study, blade_outputs, plot_path)

    hashes_after = _snapshot_hashes(protected_paths)
    if hashes_before != hashes_after:
        raise RuntimeError("Protected Stage 4 or Stage 5.2 artifact changed unexpectedly!")

    _write_json(
        out_dir / "load_case_results.json",
        {
            "timestamp_utc": timestamp,
            "stage": "Stage 5.3 — Advanced Thermo-Mechanical Loading (Blade Load Cases)",
            "validation_scope": "SYNTHETIC_LOAD_CASE_VERIFICATION_ONLY_NOT_VALIDATED_TURBINE_STRESS",
            "material_provenance": {
                "constant_fixture": {
                    "youngs_modulus_pa": ILLUSTRATIVE_MATERIAL.youngs_modulus_pa,
                    "poisson_ratio": ILLUSTRATIVE_MATERIAL.poisson_ratio,
                    "thermal_expansion_per_k": ILLUSTRATIVE_MATERIAL.thermal_expansion_per_k,
                    "density_kg_m3": ILLUSTRATIVE_DENSITY_KG_M3,
                    "provenance": "SYNTHETIC_ILLUSTRATIVE_ISOTROPIC_FIXTURE_NOT_MA754_OR_RENE150",
                    "is_validated_alloy_data": False,
                },
                "rotor_omega_rad_s": ILLUSTRATIVE_ROTOR_OMEGA_RAD_S,
                "rotor_omega_provenance": "SYNTHETIC_ROUND_TEST_SPEED_NOT_NASA_OPERATING_RPM",
                "airfoil_pressure_pa": ILLUSTRATIVE_AIRFOIL_PRESSURE_PA,
                "pressure_provenance": "SYNTHETIC_UNIFORM_TEST_PRESSURE_NOT_NASA_CFD_PRESSURE",
                "thermal_provenance": "STAGE4_SCENARIO3_ILLUSTRATIVE_RADIAL_PROFILE_NOT_NASA_ADIABATIC_CFD",
            },
            "scientific_restrictions": [
                "No René 150 or MA754 material properties were invented.",
                "MA754 (Stator_1) requires an orthotropic material model and is NOT validated as isotropic.",
                "No NASA turbine operating speeds or CFD pressures were fabricated.",
                "NASA adiabatic CFD temperatures (WallTemperature=0) are NOT mixed with illustrative non-adiabatic temperatures.",
                "P1 tetrahedral elements exhibit shear locking in slender bending-dominated regions.",
            ],
            "protected_stage4_and_stage5_2_unchanged": True,
            "protected_sha256_prefixes": hashes_after,
            "blades": blade_outputs,
            "synthetic_t_dependent_material_demo_rotor1": {
                "provenance": r1_tdep_sim.provenance,
                "load_metadata": r1_tdep_sim.load_metadata,
                "temperature_stats_k": r1_tdep_sim.temperature_stats_k,
                "summary": r1_tdep_sim.summary.to_metrics_dict(),
                "is_validated_turbine_prediction": False,
            },
        },
    )

    _write_json(
        out_dir / "validation_and_convergence_report.json",
        {
            "timestamp_utc": timestamp,
            "stage": "Stage 5.3 — Analytical Validation & Mesh Convergence",
            "summary_plot": str(plot_path.relative_to(REPO_ROOT)).replace("\\", "/") if plot_created else None,
            "centrifugal_spinning_bar_refinement": cf_study,
            "pressure_traction_benchmarks": pressure_bench,
            "temperature_dependent_material_benchmark": tdep_bench,
        },
    )

    print("Stage 5.3 artifacts written to:", out_dir)
    print("  Protected Stage 4 & 5.2 unchanged:", hashes_before == hashes_after)
    print("  Summary plot created:", plot_created)
    print("  Centrifugal fine rel L2 (u_cont, sig):",
          f"{cf_study['levels'][-1]['displacement_continuous_relative_l2_error']:.3e} / "
          f"{cf_study['levels'][-1]['stress_relative_l2_error']:.3e}")
    print("  Centrifugal fine orders (u_cont, sig):",
          cf_study["observed_convergence_rates"][-1]["displacement_continuous_l2_order"],
          cf_study["observed_convergence_rates"][-1]["stress_l2_order"])
    print("  Hydrostatic stress rel err / net F rel:",
          f"{pressure_bench['hydrostatic_all_boundary']['stress_relative_l2_error']:.3e} / "
          f"{pressure_bench['hydrostatic_all_boundary']['closed_surface_force_balance_rel']:.3e}")
    print("  T-dep constrained rel stress err:",
          f"{tdep_bench['constrained_relative_stress_error']:.3e}")
    for row in STAGE4_BLADE_ROWS:
        sup = blade_outputs[row]["linear_superposition_check"]
        print(f"  {row} superposition rel diff (u, sig): {sup['displacement_relative_l2_diff']:.3e} / {sup['stress_relative_l2_diff']:.3e}")


if __name__ == "__main__":
    main()
