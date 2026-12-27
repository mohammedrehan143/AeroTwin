"""Read-only verified component geometry metadata service for the 4 NASA EEE-HPT blade rows."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_BLADE_ROWS = ("Stator_1", "Rotor_1", "Stator_2", "Rotor_2")


def _ensure_project_root_on_path(project_root: Path) -> None:
    root_str = str(project_root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def _load_tet_mesh_summary(project_root: Path) -> dict[str, dict[str, Any]]:
    report_path = project_root / "results" / "stage4_solid_thermal" / "stage4_completion_report.json"
    if not report_path.is_file():
        return {}
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        meshes = data.get("volumetric_tet_meshes", {})
        if not isinstance(meshes, dict):
            return {}
        return meshes
    except (OSError, json.JSONDecodeError):
        return {}


def build_component_geometry_metadata(
    project_root: Path,
    assembly_cache_path: Path,
    assembly: dict[str, Any],
) -> dict[str, Any]:
    """Assemble verified surface area, enclosed volume, alloy identity, and CFD stats per row."""
    _ensure_project_root_on_path(project_root)
    from src.geometry.solid_blade_mesh import load_blade_solid_shell
    from src.physics.material_properties import (
        EEE_HPT_BOUNDARY_CONDITIONS,
        EEE_HPT_VERIFIED_ALLOYS,
    )

    if not assembly_cache_path.is_file():
        raise FileNotFoundError("Assembly geometry cache is unavailable for component inspection.")

    tet_summary = _load_tet_mesh_summary(project_root)
    ads_bcs = EEE_HPT_BOUNDARY_CONDITIONS["ads_cfd_simulation_bcs"]
    components: dict[str, dict[str, Any]] = {}

    total_surface_area_mm2 = 0.0
    total_volume_mm3 = 0.0
    total_blades = 0

    for row in _BLADE_ROWS:
        if row not in assembly.get("rows", {}):
            continue
        shell = load_blade_solid_shell(assembly_cache_path, row)
        rd = assembly["rows"][row]
        alloy = EEE_HPT_VERIFIED_ALLOYS.get(row, {})
        tet = tet_summary.get(row)

        blade_count = int(rd["blade_count"])
        total_surface_area_mm2 += shell.surface_area_mm2
        total_volume_mm3 += shell.volume_mm3
        total_blades += blade_count

        components[row] = {
            "blade_row": row,
            "stage": int(rd["stage"]),
            "row_type": str(rd["row_type"]),
            "blade_count": blade_count,
            "rpm": float(ads_bcs["rpm_by_row"].get(row, rd.get("rpm", 0.0))),
            "source_vertex_count": int(len(shell.vertices_m)),
            "source_triangle_count": int(len(shell.triangles)),
            "source_node_count": int(rd["source_node_count"]),
            "surface_area_mm2": round(float(shell.surface_area_mm2), 2),
            "enclosed_volume_mm3": round(float(shell.volume_mm3), 2),
            "enclosed_volume_m3": float(shell.volume_mm3 * 1e-9),
            "is_watertight": bool(shell.is_watertight),
            "boundary_edges": int(shell.boundary_edges),
            "nonmanifold_edges": int(shell.nonmanifold_edges),
            "inconsistent_half_edges": int(shell.inconsistent_half_edges),
            "flipped_triangles_repaired": int(shell.flipped_triangles_repaired),
            "x_range_mm": [float(v) for v in rd["x_range_mm"]],
            "r_range_mm": [float(v) for v in rd["r_range_mm"]],
            "gas_surface_temp_range_K": [float(v) for v in rd["temp_range_K"]],
            "temp_data_provenance": "nasa_eee_hpt_steady_adiabatic_cfd_gas_phase_surface",
            "blade_mounted_sensor_data_available": False,
            "alloy": {
                "airfoil_alloy": alloy.get("airfoil_alloy"),
                "band_alloy": alloy.get("band_alloy"),
                "processing_form": alloy.get("processing_form"),
                "isotropy": alloy.get("isotropy"),
                "source": alloy.get("source"),
                "full_temp_property_table_in_nasa_archive": bool(
                    alloy.get("full_temp_property_table_in_nasa_archive", False)
                ),
            },
            "volumetric_tet_mesh": (
                {
                    "element_count": int(tet["quality"]["element_count"]),
                    "volume_mm3": round(float(tet["volume_mm3"]), 2),
                    "volume_error_pct": round(float(tet["shell_comparison"]["volume_error_pct"]), 3),
                    "inverted_tets": int(tet["quality"]["inverted_tets"]),
                    "nonmanifold_pinch_edges": int(tet["boundary_nonmanifold_edges"]),
                    "is_positive_closed_tet_complex": bool(tet["is_positive_closed_tet_complex"]),
                    "is_valid_volumetric_mesh": bool(tet["is_valid_volumetric_mesh"]),
                    "mesh_method": str(tet["mesh_method"]),
                }
                if tet and "quality" in tet and "shell_comparison" in tet
                else None
            ),
        }

    return {
        "source": "NASA EEE-HPT 2-Stage Turbine (repaired closed 2-manifold blade shells + NASA-CR-167955)",
        "provenance": "verified_nasa_eee_hpt_geometry_and_cr167955_alloy_identity",
        "units": {
            "length": "mm (scene) / m (SI)",
            "surface_area": "mm^2 (single source blade)",
            "enclosed_volume": "mm^3 / m^3 (single source blade)",
            "temperature": "K (steady-state adiabatic gas-phase CFD surface)",
        },
        "total_blades": total_blades,
        "total_source_surface_area_mm2": round(total_surface_area_mm2, 2),
        "total_source_volume_mm3": round(total_volume_mm3, 2),
        "blade_mounted_sensor_data_available": False,
        "sensor_compatibility_note": (
            "Stage 3 NASA Anemometry measurements come from a flat-plate 3-hole film-cooling rig "
            "(dimensionless X/D, Y/D, Z/D) and are NOT overlaid onto this rotating EEE-HPT geometry."
        ),
        "components": components,
    }
