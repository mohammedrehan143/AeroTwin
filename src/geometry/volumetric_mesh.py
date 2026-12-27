"""Stage 4 — 3D Volumetric Tetrahedral Solid Mesh Generation, Validation & VTK I/O.

Builds genuine 4-node 3D tetrahedral solid meshes (VTK_TETRA, cell type 10) from
watertight NASA EEE-HPT blade shells using parity-filtered Delaunay tetrahedralization
(scipy.spatial.Delaunay — zero external meshing dependency required).

SCIENTIFIC TRANSPARENCY:
  - These are real 3D volumetric tetrahedral elements with positive signed Jacobians,
    validated connectivity, closed boundary surfaces, and exact element-quality metrics.
  - Because scipy.spatial.Delaunay is unconstrained (not Gmsh/TetGen CDT), boundary
    triangles along concave pressure-side regions may be re-triangulated rather than
    preserved 1:1. We measure and report `orig_surface_face_match_ratio` and
    `volume_error_pct` explicitly — never hiding discretization differences.
  - Internal cooling channels are absent from the NASA surface CAD archives and are
    NOT fabricated here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import Delaunay

from src.geometry.solid_blade_mesh import (
    BladeSurfaceMesh,
    _edge_manifold_counts,
    _ray_triangle_hits_count,
    sample_interior_solid_points,
)


@dataclass
class TetrahedralVolumeMesh:
    """Validated 3D 4-node tetrahedral volume mesh in global SI metres."""

    blade_row: str
    nodes_m: np.ndarray              # (N, 3) float64 in global SI metres
    tetrahedra: np.ndarray           # (M, 4) int32, positively oriented
    boundary_triangles: np.ndarray   # (B, 3) int32 exterior boundary surface
    is_boundary_node: np.ndarray     # (N,) bool
    volume_m3: float
    mesh_method: str
    orig_surface_face_match_ratio: float
    orig_surface_face_count: int


def _tet_signed_volumes(nodes: np.ndarray, tets: np.ndarray) -> np.ndarray:
    p0 = nodes[tets[:, 0]]
    p1 = nodes[tets[:, 1]]
    p2 = nodes[tets[:, 2]]
    p3 = nodes[tets[:, 3]]
    return np.einsum("ij,ij->i", p1 - p0, np.cross(p2 - p0, p3 - p0)) / 6.0


def _tet_quality_metrics(nodes: np.ndarray, tets: np.ndarray) -> dict[str, Any]:
    """Compute element volumes, edge lengths, and normalized radius/aspect metrics."""
    p0, p1, p2, p3 = nodes[tets[:, 0]], nodes[tets[:, 1]], nodes[tets[:, 2]], nodes[tets[:, 3]]
    sv = _tet_signed_volumes(nodes, tets)
    vols = np.abs(sv)

    # All 6 edges per tetrahedron
    edges = np.stack([
        np.linalg.norm(p1 - p0, axis=1),
        np.linalg.norm(p2 - p0, axis=1),
        np.linalg.norm(p3 - p0, axis=1),
        np.linalg.norm(p2 - p1, axis=1),
        np.linalg.norm(p3 - p1, axis=1),
        np.linalg.norm(p3 - p2, axis=1),
    ], axis=1)
    l_min = edges.min(axis=1)
    l_max = edges.max(axis=1)
    l_rms = np.sqrt(np.mean(edges ** 2, axis=1))

    # Mean-ratio shape quality metric in (0, 1]; 1.0 = regular equilateral tet
    # q = 12 * (3*V)^(2/3) / sum(l_i^2)
    sum_l2 = np.maximum(np.sum(edges ** 2, axis=1), 1e-24)
    mean_ratio = 12.0 * np.power(3.0 * np.maximum(vols, 0.0), 2.0 / 3.0) / sum_l2
    edge_ratio = l_max / np.maximum(l_min, 1e-18)

    # Face areas for inradius r = 3V / A_total
    a0 = 0.5 * np.linalg.norm(np.cross(p2 - p1, p3 - p1), axis=1)
    a1 = 0.5 * np.linalg.norm(np.cross(p2 - p0, p3 - p0), axis=1)
    a2 = 0.5 * np.linalg.norm(np.cross(p1 - p0, p3 - p0), axis=1)
    a3 = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    area_tot = np.maximum(a0 + a1 + a2 + a3, 1e-24)
    inradius = 3.0 * vols / area_tot
    aspect_ratio = l_max / np.maximum(2.0 * np.sqrt(6.0) * inradius, 1e-18)

    return {
        "element_count": int(len(tets)),
        "inverted_tets": int(np.sum(sv <= 0.0)),
        "zero_or_near_zero_vol_tets": int(np.sum(vols <= 1e-18)),
        "min_vol_m3": float(vols.min()),
        "max_vol_m3": float(vols.max()),
        "mean_edge_len_mm": float(edges.mean() * 1e3),
        "p95_edge_len_mm": float(np.percentile(l_max, 95) * 1e3),
        "mean_rms_edge_mm": float(l_rms.mean() * 1e3),
        "mean_ratio_quality_min": float(mean_ratio.min()),
        "mean_ratio_quality_p05": float(np.percentile(mean_ratio, 5)),
        "mean_ratio_quality_mean": float(mean_ratio.mean()),
        "edge_ratio_p95": float(np.percentile(edge_ratio, 95)),
        "aspect_ratio_mean": float(aspect_ratio.mean()),
        "aspect_ratio_p95": float(np.percentile(aspect_ratio, 95)),
        "aspect_ratio_max": float(aspect_ratio.max()),
    }


def _extract_boundary_triangles(tets: np.ndarray) -> np.ndarray:
    """Return all triangular faces belonging to exactly one tetrahedron."""
    face_map: dict[tuple[int, int, int], tuple[int, tuple[int, int, int]]] = {}
    for a, b, c, d in tets:
        # Outward-oriented candidate faces for a positively oriented tet (a, b, c, d)
        for tri in ((a, c, b), (a, b, d), (b, c, d), (a, d, c)):
            t_int = (int(tri[0]), int(tri[1]), int(tri[2]))
            key = tuple(sorted(t_int))
            if key in face_map:
                cnt, orig = face_map[key]
                face_map[key] = (cnt + 1, orig)
            else:
                face_map[key] = (1, t_int)
    b_tris = [orig for cnt, orig in face_map.values() if cnt == 1]
    return np.asarray(b_tris, dtype=np.int32) if b_tris else np.empty((0, 3), dtype=np.int32)


def generate_tet_mesh_from_shell(
    shell: BladeSurfaceMesh,
    n_interior_target: int = 400,
    seed: int = 42,
    max_candidates: int = 12000,
    min_tet_vol_m3: float = 1e-16,
) -> TetrahedralVolumeMesh:
    """Generate a positive-Jacobian 3D tetrahedral mesh from a watertight blade shell."""
    if not shell.is_watertight:
        raise ValueError(f"Cannot tetrahedralize non-watertight shell '{shell.blade_row}'.")

    interior_pts, _ = sample_interior_solid_points(
        shell, n_target=n_interior_target, seed=seed, max_candidates=max_candidates
    )
    all_pts = np.vstack([shell.vertices_m, interior_pts]) if len(interior_pts) > 0 else shell.vertices_m.copy()
    n_shell_verts = len(shell.vertices_m)

    # Compute Delaunay in centered mm-scale coordinates for optimal numerical conditioning
    centroid = all_pts.mean(axis=0)
    pts_scaled = (all_pts - centroid) * 1e3
    tri = Delaunay(pts_scaled)
    simps = tri.simplices.astype(np.int32)

    # Filter tetrahedra whose centroids lie strictly inside the watertight surface shell
    centroids = all_pts[simps].mean(axis=1)
    direction = np.array([0.81347, 0.41291, 0.40961], dtype=np.float64)
    direction /= np.linalg.norm(direction)
    v0 = shell.vertices_m[shell.triangles[:, 0]]
    v1 = shell.vertices_m[shell.triangles[:, 1]]
    v2 = shell.vertices_m[shell.triangles[:, 2]]
    hits = _ray_triangle_hits_count(centroids, direction, v0, v1, v2)
    kept = simps[(hits % 2) == 1].copy()

    # Enforce strictly positive signed volume (right-handed orientation) and drop slivers below min_tet_vol_m3
    sv = _tet_signed_volumes(all_pts, kept)
    neg = sv < 0.0
    kept[neg] = kept[neg][:, [0, 1, 3, 2]]
    sv = np.abs(sv)
    kept = kept[sv > min_tet_vol_m3]

    if len(kept) == 0:
        raise RuntimeError(f"No valid interior tetrahedra generated for '{shell.blade_row}'.")

    # Compact node array (remove any unused orphan vertices) and preserve original face match check
    orig_faces_global = set(
        tuple(sorted((int(a), int(b), int(c)))) for a, b, c in shell.triangles
    )
    raw_bfaces = _extract_boundary_triangles(kept)
    matched_faces = sum(
        1
        for a, b, c in raw_bfaces
        if a < n_shell_verts and b < n_shell_verts and c < n_shell_verts
        and tuple(sorted((int(a), int(b), int(c)))) in orig_faces_global
    )
    face_match_ratio = float(matched_faces / max(len(orig_faces_global), 1))

    used_nodes = np.unique(kept.ravel())
    remap = np.full(len(all_pts), -1, dtype=np.int32)
    remap[used_nodes] = np.arange(len(used_nodes), dtype=np.int32)
    nodes_compact = all_pts[used_nodes]
    tets_compact = remap[kept]
    bfaces_compact = remap[raw_bfaces]

    is_bnode = np.zeros(len(nodes_compact), dtype=bool)
    if len(bfaces_compact) > 0:
        is_bnode[np.unique(bfaces_compact.ravel())] = True

    total_vol_m3 = float(np.abs(_tet_signed_volumes(nodes_compact, tets_compact)).sum())

    return TetrahedralVolumeMesh(
        blade_row=shell.blade_row,
        nodes_m=nodes_compact,
        tetrahedra=tets_compact,
        boundary_triangles=bfaces_compact,
        is_boundary_node=is_bnode,
        volume_m3=total_vol_m3,
        mesh_method="shell_filtered_delaunay_tet_NOT_constrained_gmsh_tetgen",
        orig_surface_face_match_ratio=face_match_ratio,
        orig_surface_face_count=int(len(shell.triangles)),
    )


def validate_tet_mesh(
    mesh: TetrahedralVolumeMesh,
    reference_shell: BladeSurfaceMesh | None = None,
) -> dict[str, Any]:
    """Validate connectivity, positive Jacobians, boundary closure, and shell consistency."""
    if not np.all(np.isfinite(mesh.nodes_m)):
        raise ValueError(f"{mesh.blade_row}: non-finite node coordinates in tet mesh.")
    if mesh.tetrahedra.ndim != 2 or mesh.tetrahedra.shape[1] != 4:
        raise ValueError(f"{mesh.blade_row}: tetrahedra must have shape (M, 4).")
    if mesh.tetrahedra.min() < 0 or mesh.tetrahedra.max() >= len(mesh.nodes_m):
        raise ValueError(f"{mesh.blade_row}: out-of-range node index in tetrahedra.")

    used_count = int(len(np.unique(mesh.tetrahedra.ravel())))
    orphan_nodes = int(len(mesh.nodes_m) - used_count)
    b_edges, nm_edges = _edge_manifold_counts(mesh.boundary_triangles)
    qual = _tet_quality_metrics(mesh.nodes_m, mesh.tetrahedra)

    bbox_min = mesh.nodes_m.min(axis=0)
    bbox_max = mesh.nodes_m.max(axis=0)

    report: dict[str, Any] = {
        "blade_row": mesh.blade_row,
        "mesh_method": mesh.mesh_method,
        "node_count": int(len(mesh.nodes_m)),
        "interior_node_count": int(np.sum(~mesh.is_boundary_node)),
        "boundary_node_count": int(np.sum(mesh.is_boundary_node)),
        "orphan_nodes": orphan_nodes,
        "boundary_triangle_count": int(len(mesh.boundary_triangles)),
        "boundary_manifold_open_edges": int(b_edges),
        "boundary_nonmanifold_edges": int(nm_edges),
        "boundary_closed_watertight": bool(b_edges == 0 and nm_edges == 0),
        "volume_m3": float(mesh.volume_m3),
        "volume_mm3": float(mesh.volume_m3 * 1e9),
        "bbox_min_m": [float(v) for v in bbox_min],
        "bbox_max_m": [float(v) for v in bbox_max],
        "orig_surface_face_match_ratio": round(mesh.orig_surface_face_match_ratio, 4),
        "quality": qual,
        "is_positive_closed_tet_complex": bool(
            orphan_nodes == 0
            and qual["inverted_tets"] == 0
            and qual["zero_or_near_zero_vol_tets"] == 0
            and b_edges == 0
            and mesh.volume_m3 > 0.0
        ),
        "is_valid_volumetric_mesh": bool(
            orphan_nodes == 0
            and qual["inverted_tets"] == 0
            and qual["zero_or_near_zero_vol_tets"] == 0
            and b_edges == 0
            and nm_edges == 0
            and mesh.volume_m3 > 0.0
        ),
        "internal_cooling_channels": "absent_in_nasa_surface_cad",
    }

    if reference_shell is not None:
        shell_vol_m3 = reference_shell.volume_mm3 * 1e-9
        vol_err_pct = 100.0 * (mesh.volume_m3 - shell_vol_m3) / max(shell_vol_m3, 1e-18)
        shell_min = reference_shell.vertices_m.min(axis=0)
        shell_max = reference_shell.vertices_m.max(axis=0)
        bbox_max_diff_mm = float(
            max(np.max(np.abs(bbox_min - shell_min)), np.max(np.abs(bbox_max - shell_max))) * 1e3
        )
        report["shell_comparison"] = {
            "shell_volume_mm3": round(reference_shell.volume_mm3, 2),
            "tet_volume_mm3": round(mesh.volume_m3 * 1e9, 2),
            "volume_error_pct": round(vol_err_pct, 3),
            "bbox_max_diff_mm": round(bbox_max_diff_mm, 5),
            "shell_inconsistent_half_edges": int(reference_shell.inconsistent_half_edges),
            "shell_flipped_triangles_repaired": int(reference_shell.flipped_triangles_repaired),
        }

    return report


def export_tet_mesh_vtk(mesh: TetrahedralVolumeMesh, out_path: Path) -> Path:
    """Write legacy ASCII VTK UNSTRUCTURED_GRID (cell type 10 = VTK_TETRA) in SI metres."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_pts = len(mesh.nodes_m)
    n_tets = len(mesh.tetrahedra)

    lines = [
        "# vtk DataFile Version 3.0",
        f"AeroTwin {mesh.blade_row} volumetric tet mesh [SI metres] ({mesh.mesh_method})",
        "ASCII",
        "DATASET UNSTRUCTURED_GRID",
        f"POINTS {n_pts} double",
    ]
    for x, y, z in mesh.nodes_m:
        lines.append(f"{x:.10f} {y:.10f} {z:.10f}")
    lines.append(f"CELLS {n_tets} {n_tets * 5}")
    for a, b, c, d in mesh.tetrahedra:
        lines.append(f"4 {int(a)} {int(b)} {int(c)} {int(d)}")
    lines.append(f"CELL_TYPES {n_tets}")
    lines.extend(["10"] * n_tets)
    lines.append(f"POINT_DATA {n_pts}")
    lines.append("SCALARS is_boundary_node int 1")
    lines.append("LOOKUP_TABLE default")
    lines.extend(str(int(v)) for v in mesh.is_boundary_node)

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def load_tet_mesh_vtk(vtk_path: Path, blade_row: str = "Unknown") -> TetrahedralVolumeMesh:
    """Read back a legacy ASCII VTK UNSTRUCTURED_GRID of VTK_TETRA cells in SI metres."""
    if not vtk_path.is_file():
        raise FileNotFoundError(f"VTK mesh file not found: {vtk_path}")
    tokens = vtk_path.read_text(encoding="utf-8").splitlines()
    idx = 0
    nodes: np.ndarray | None = None
    tets: list[list[int]] = []
    cell_types: list[int] = []
    is_bnode: np.ndarray | None = None

    while idx < len(tokens):
        line = tokens[idx].strip()
        if line.startswith("POINTS "):
            n_pts = int(line.split()[1])
            pts = [list(map(float, tokens[idx + 1 + i].split()[:3])) for i in range(n_pts)]
            nodes = np.asarray(pts, dtype=np.float64)
            idx += 1 + n_pts
            continue
        if line.startswith("CELLS "):
            n_cells = int(line.split()[1])
            for i in range(n_cells):
                parts = list(map(int, tokens[idx + 1 + i].split()))
                if parts[0] != 4:
                    raise ValueError(f"Expected 4-node tetrahedron cell, got {parts[0]}.")
                tets.append(parts[1:5])
            idx += 1 + n_cells
            continue
        if line.startswith("CELL_TYPES "):
            n_ct = int(line.split()[1])
            cell_types = [int(tokens[idx + 1 + i].strip()) for i in range(n_ct)]
            if any(ct != 10 for ct in cell_types):
                raise ValueError("VTK mesh contains non-VTK_TETRA (type != 10) cells.")
            idx += 1 + n_ct
            continue
        if line.startswith("SCALARS is_boundary_node"):
            idx += 2  # skip LOOKUP_TABLE default
            if nodes is None:
                raise ValueError("Encountered POINT_DATA before POINTS.")
            flags = [bool(int(tokens[idx + i].strip())) for i in range(len(nodes))]
            is_bnode = np.asarray(flags, dtype=bool)
            idx += len(nodes)
            continue
        idx += 1

    if nodes is None or not tets:
        raise ValueError(f"Invalid or empty VTK tetrahedral mesh: {vtk_path}")
    tet_arr = np.asarray(tets, dtype=np.int32)
    bfaces = _extract_boundary_triangles(tet_arr)
    if is_bnode is None:
        is_bnode = np.zeros(len(nodes), dtype=bool)
        if len(bfaces) > 0:
            is_bnode[np.unique(bfaces.ravel())] = True
    vol_m3 = float(np.abs(_tet_signed_volumes(nodes, tet_arr)).sum())

    return TetrahedralVolumeMesh(
        blade_row=blade_row,
        nodes_m=nodes,
        tetrahedra=tet_arr,
        boundary_triangles=bfaces,
        is_boundary_node=is_bnode,
        volume_m3=vol_m3,
        mesh_method="loaded_from_vtk_unstructured_grid",
        orig_surface_face_match_ratio=0.0,
        orig_surface_face_count=0,
    )
