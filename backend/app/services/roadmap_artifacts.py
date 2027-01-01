"""Read-only artifact loaders for Stage 4, Stage 5.2/5.3, and Stage 7 dashboard APIs.

Zero absolute filesystem paths are returned in API payloads. All Stage 4/5.2/5.3
blade-level thermal/structural outputs are explicitly tagged with their
synthetic/illustrative verification scope — never presented as validated NASA
operating turbine predictions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

VALID_BLADE_ROWS = ("Stator_1", "Rotor_1", "Stator_2", "Rotor_2")
VALID_LOAD_CASES = (
    "thermal_only",
    "centrifugal_only",
    "pressure_only",
    "combined_thermal_mechanical",
)

_FIELD_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} artifact not found.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in {label}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be a JSON object.")
    return data


def load_stage4_summary(project_root: Path) -> dict[str, Any]:
    """Return frontend-safe Stage 4 conformal mesh, FEM/PINN & CHT summary."""
    raw = _read_json(
        project_root / "results" / "stage4_solid_thermal" / "stage4_completion_report.json",
        "Stage 4 completion report",
    )
    meshes_out: dict[str, Any] = {}
    for row, info in raw.get("volumetric_tet_meshes", {}).items():
        meshes_out[row] = {
            "blade_row": row,
            "mesh_method": info.get("mesh_method"),
            "node_count": info.get("node_count"),
            "interior_node_count": info.get("interior_node_count"),
            "boundary_node_count": info.get("boundary_node_count"),
            "element_count": info.get("quality", {}).get("element_count"),
            "orphan_nodes": info.get("orphan_nodes"),
            "inverted_tets": info.get("quality", {}).get("inverted_tets"),
            "open_edges": info.get("boundary_manifold_open_edges"),
            "nonmanifold_edges": info.get("boundary_nonmanifold_edges"),
            "is_valid_volumetric_mesh": info.get("is_valid_volumetric_mesh"),
            "volume_mm3": info.get("volume_mm3"),
            "q_min": info.get("quality", {}).get("mean_ratio_quality_min"),
            "q_mean": info.get("quality", {}).get("mean_ratio_quality_mean"),
            "volume_error_pct": info.get("shell_comparison", {}).get("volume_error_pct"),
            "surface_dev_mean_mm": info.get("surface_deviation_mm", {}).get("ref_to_mesh_mean_mm"),
        }

    return {
        "stage": raw.get("stage"),
        "overall_verdict": raw.get("overall_verdict"),
        "implementation_verdict": raw.get("implementation_verdict"),
        "scientific_real_turbine_cht_verdict": raw.get("scientific_real_turbine_cht_verdict"),
        "dependencies": raw.get("dependencies"),
        "volumetric_tet_meshes": meshes_out,
        "rotor1_pinn_diagnosis_and_fem_validation": raw.get("rotor1_pinn_diagnosis_and_fem_validation"),
        "operating_scenarios_strictly_separated": raw.get("operating_scenarios_strictly_separated"),
        "material_provenance": raw.get("material_provenance"),
        "analytical_benchmarks": raw.get("analytical_benchmarks"),
        "scientific_scope": (
            "Implementation and analytical/illustrative benchmarks PASS. Real rotating-blade CHT "
            "remains BLOCKED on internal cooling-channel CAD, full temperature-dependent MA754/René 150 "
            "tables, spatial h_conv(x,y,z), and non-adiabatic experimental/FEA reference fields."
        ),
    }


def load_stage5_summary(project_root: Path) -> dict[str, Any]:
    """Return frontend-safe Stage 5.2 & 5.3 structural FEM verification summary."""
    mesh_val = _read_json(
        project_root / "results" / "stage5_structural" / "mesh_validation_report.json",
        "Stage 5.2 mesh validation report",
    )
    conv_52 = _read_json(
        project_root / "results" / "stage5_structural" / "mesh_convergence_report.json",
        "Stage 5.2 mesh convergence report",
    )
    loads_53 = _read_json(
        project_root / "results" / "stage5_3_thermomechanical" / "load_case_results.json",
        "Stage 5.3 load-case results",
    )
    val_53 = _read_json(
        project_root / "results" / "stage5_3_thermomechanical" / "validation_and_convergence_report.json",
        "Stage 5.3 validation report",
    )

    blades_out: dict[str, Any] = {}
    for row in VALID_BLADE_ROWS:
        b = loads_53.get("blades", {}).get(row)
        if not b:
            continue
        cases_out: dict[str, Any] = {}
        for ck, cv in b.get("load_cases", {}).items():
            cases_out[ck] = {
                "summary": cv.get("summary"),
                "load_metadata": cv.get("load_metadata"),
                "temperature_stats_k": cv.get("temperature_stats_k"),
                "is_validated_turbine_prediction": False,
            }
        blades_out[row] = {
            "blade_row": row,
            "is_rotor": b.get("is_rotor"),
            "nasa_cr167955_alloy_status": b.get("nasa_cr167955_alloy_status"),
            "mesh_valid": b.get("mesh_valid"),
            "node_count": b.get("node_count"),
            "element_count": b.get("element_count"),
            "hub_constrained_node_count": b.get("hub_constrained_node_count"),
            "closed_surface_hydrostatic_check": b.get("closed_surface_hydrostatic_check"),
            "linear_superposition_check": b.get("linear_superposition_check"),
            "load_cases": cases_out,
        }

    return {
        "validation_scope": "SYNTHETIC_VERIFICATION_ONLY_NOT_NASA_BLADE_STRESS",
        "scientific_restrictions": loads_53.get("scientific_restrictions", []),
        "material_provenance": loads_53.get("material_provenance"),
        "stage5_2_all_four_meshes_valid": mesh_val.get("all_four_meshes_valid"),
        "stage5_2_convergence": conv_52.get("studies"),
        "stage5_3_validation": {
            "centrifugal_spinning_bar_refinement": val_53.get("centrifugal_spinning_bar_refinement"),
            "pressure_traction_benchmarks": val_53.get("pressure_traction_benchmarks"),
            "temperature_dependent_material_benchmark": val_53.get("temperature_dependent_material_benchmark"),
        },
        "blades": blades_out,
        "synthetic_t_dependent_material_demo_rotor1": {
            "summary": loads_53.get("synthetic_t_dependent_material_demo_rotor1", {}).get("summary"),
            "temperature_stats_k": loads_53.get("synthetic_t_dependent_material_demo_rotor1", {}).get("temperature_stats_k"),
            "is_validated_turbine_prediction": False,
        },
    }


def load_stage5_field_surface(
    project_root: Path,
    blade_row: str,
    load_case: str,
) -> dict[str, Any]:
    """Extract exterior boundary surface + displacement & von Mises fields from Stage 5.3 NPZ."""
    if blade_row not in VALID_BLADE_ROWS:
        raise ValueError(f"Unknown blade_row {blade_row!r}; expected one of {VALID_BLADE_ROWS}.")
    if load_case not in VALID_LOAD_CASES:
        raise ValueError(f"Unknown load_case {load_case!r}; expected one of {VALID_LOAD_CASES}.")

    cache_key = (blade_row, load_case)
    if cache_key in _FIELD_CACHE:
        return _FIELD_CACHE[cache_key]

    npz_path = (
        project_root
        / "results"
        / "stage5_3_thermomechanical"
        / "fields"
        / f"{blade_row}_{load_case}.npz"
    )
    if not npz_path.is_file():
        raise FileNotFoundError(f"Stage 5.3 field archive unavailable for {blade_row}/{load_case}.")

    data = np.load(str(npz_path))
    nodes_m = np.asarray(data["nodes_m"], dtype=np.float64)
    tets = np.asarray(data["tetrahedra"], dtype=np.int64)
    disp_m = np.asarray(data["displacement_m"], dtype=np.float64)
    disp_mag_mm = np.asarray(data["displacement_magnitude_m"], dtype=np.float64) * 1e3
    elem_vm_mpa = np.asarray(data["element_von_mises_pa"], dtype=np.float64) * 1e-6
    elem_vols = np.asarray(data["element_volume_m3"], dtype=np.float64)
    hub_nodes = set(int(i) for i in np.asarray(data["hub_constrained_nodes"]).tolist())

    # Volume-weighted nodal averaging of element von Mises stress for smooth exterior display.
    node_vm_num = np.zeros(len(nodes_m), dtype=np.float64)
    node_vm_den = np.zeros(len(nodes_m), dtype=np.float64)
    for local_idx in range(4):
        np.add.at(node_vm_num, tets[:, local_idx], elem_vm_mpa * elem_vols)
        np.add.at(node_vm_den, tets[:, local_idx], elem_vols)
    node_vm_mpa = np.where(node_vm_den > 0.0, node_vm_num / np.maximum(node_vm_den, 1e-30), 0.0)

    # Extract strictly exterior boundary triangles oriented outward.
    face_records: dict[tuple[int, int, int], list[tuple[tuple[int, int, int], int]]] = {}
    for row in tets:
        a, b, c, d = int(row[0]), int(row[1]), int(row[2]), int(row[3])
        for face, opp in (
            ((a, b, c), d),
            ((a, b, d), c),
            ((a, c, d), b),
            ((b, c, d), a),
        ):
            face_records.setdefault(tuple(sorted(face)), []).append((face, opp))

    b_faces: list[tuple[int, int, int]] = []
    used_nodes_set: set[int] = set()
    for entries in face_records.values():
        if len(entries) != 1:
            continue
        (i0, i1, i2), opp = entries[0]
        p0, p1, p2, p_opp = nodes_m[i0], nodes_m[i1], nodes_m[i2], nodes_m[opp]
        normal = np.cross(p1 - p0, p2 - p0)
        centroid = (p0 + p1 + p2) / 3.0
        if float(np.dot(normal, centroid - p_opp)) < 0.0:
            i1, i2 = i2, i1
        b_faces.append((i0, i1, i2))
        used_nodes_set.update((i0, i1, i2))

    # Compact to boundary vertices only for lightweight WebGL payload.
    used_nodes = sorted(used_nodes_set)
    remap = {old: new for new, old in enumerate(used_nodes)}
    pts_mm = nodes_m[used_nodes] * 1e3
    disp_bnd_mm = disp_m[used_nodes] * 1e3
    center_mm = pts_mm.mean(axis=0)
    pts_centered_mm = pts_mm - center_mm

    indices_flat: list[int] = []
    for i0, i1, i2 in b_faces:
        indices_flat.extend((remap[i0], remap[i1], remap[i2]))

    hub_bnd_indices = [remap[n] for n in used_nodes if n in hub_nodes]

    payload: dict[str, Any] = {
        "blade_row": blade_row,
        "load_case": load_case,
        "scope": "SYNTHETIC_VERIFICATION_ONLY_NOT_NASA_BLADE_STRESS",
        "units": {"coordinates": "mm", "displacement": "mm", "stress": "MPa"},
        "node_count_total": int(len(nodes_m)),
        "element_count_total": int(len(tets)),
        "boundary_vertex_count": int(len(used_nodes)),
        "boundary_triangle_count": int(len(b_faces)),
        "center_offset_mm": [round(float(v), 4) for v in center_mm],
        "positions_mm": np.round(pts_centered_mm, 4).ravel().tolist(),
        "displacement_vec_mm": np.round(disp_bnd_mm, 6).ravel().tolist(),
        "displacement_mag_mm": np.round(disp_mag_mm[used_nodes], 6).tolist(),
        "von_mises_mpa": np.round(node_vm_mpa[used_nodes], 4).tolist(),
        "indices": indices_flat,
        "hub_constrained_vertex_indices": hub_bnd_indices,
        "stats": {
            "max_displacement_mm": float(disp_mag_mm.max()),
            "avg_displacement_mm": float(disp_mag_mm.mean()),
            "max_element_von_mises_mpa": float(elem_vm_mpa.max()),
            "avg_element_von_mises_mpa": float(elem_vm_mpa.mean()),
            "max_nodal_von_mises_mpa": float(node_vm_mpa[used_nodes].max()),
        },
        "disclaimer": (
            "Computed on Stage 4 conformal tetrahedral mesh using synthetic isotropic "
            "verification inputs (E=200 GPa, nu=0.30, alpha=12e-6/K, rho=8000 kg/m³, "
            "rotor omega=500 rad/s, pressure=100 kPa, illustrative radial T=870.15->1490 K). "
            "NOT validated NASA MA754/René 150 blade stress."
        ),
    }
    _FIELD_CACHE[cache_key] = payload
    return payload


def load_stage7_performance(project_root: Path) -> dict[str, Any]:
    """Return Stage 7 CPU/RAM/HTTP/WebSocket latency benchmark reports."""
    cpu_path = project_root / "results" / "validation" / "inference_performance_benchmark.json"
    stream_path = project_root / "results" / "validation" / "stage7_streaming_and_latency.json"
    cpu_report = _read_json(cpu_path, "Stage 7 CPU inference benchmark") if cpu_path.is_file() else None
    stream_report = _read_json(stream_path, "Stage 7 streaming benchmark") if stream_path.is_file() else None
    if cpu_report is None and stream_report is None:
        raise FileNotFoundError("No Stage 7 performance benchmark artifacts found.")
    return {
        "cpu_inference_benchmark": cpu_report,
        "streaming_and_http_benchmark": stream_report,
        "cfd_speedup_note": (
            "No conventional CFD solver runtime was executed or measured in this environment; "
            "therefore no CFD-vs-surrogate speedup ratio is claimed."
        ),
    }
