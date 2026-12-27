"""Stage 4 — Watertight Turbine Blade Surface Mesh Validation & Interior Point Sampler.

Loads the verified NASA EEE-HPT closed 2-manifold blade surface shells from
data/processed/turbine_assembly_cache.json, validates watertightness, computes
signed volume, surface area, outward vertex/face normals, transforms engine-relative
mm -> global SI metres, and samples interior solid points via ray casting.

NOTE: These interior points define the GEOMETRIC solid envelope of the blade.
They do NOT carry real internal solid temperature measurements or alloy labels.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class BladeSurfaceMesh:
    """Validated closed 2-manifold blade surface mesh in global SI metres."""

    blade_row: str
    vertices_m: np.ndarray        # (V, 3) float64 in global SI metres
    triangles: np.ndarray         # (F, 3) int32
    surface_temps_K: np.ndarray   # (V,) float64 gas-phase surface StaticTemperature[K]
    face_normals: np.ndarray      # (F, 3) unit outward normals
    volume_mm3: float
    surface_area_mm2: float
    boundary_edges: int
    nonmanifold_edges: int
    is_watertight: bool
    inconsistent_half_edges: int = 0
    flipped_triangles_repaired: int = 0


def _edge_manifold_counts(triangles: np.ndarray) -> tuple[int, int]:
    counts: dict[tuple[int, int], int] = {}
    for a, b, c in triangles:
        for u, v in ((a, b), (b, c), (c, a)):
            key = (int(u), int(v)) if u < v else (int(v), int(u))
            counts[key] = counts.get(key, 0) + 1
    boundary = sum(1 for k in counts.values() if k == 1)
    nonmanifold = sum(1 for k in counts.values() if k > 2)
    return boundary, nonmanifold


def _orient_manifold_consistently(
    triangles: np.ndarray, verts_mm: np.ndarray
) -> tuple[np.ndarray, int, int]:
    """BFS-orient adjacent triangles so shared edges have opposite half-edge directions.

    Fixes mixed winding on closed 2-manifold blade caps (e.g., 96 cap faces per
    NASA EEE-HPT blade shell) so divergence-theorem signed volume is exact.
    """
    tris = triangles.copy()
    edge_to_faces: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for fi, (a, b, c) in enumerate(tris):
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            key = (u, v) if u < v else (v, u)
            edge_to_faces.setdefault(key, []).append((fi, u, v))

    visited = np.zeros(len(tris), dtype=bool)
    flipped = 0
    for start in range(len(tris)):
        if visited[start]:
            continue
        visited[start] = True
        q: deque[int] = deque([start])
        while q:
            fi = q.popleft()
            a, b, c = int(tris[fi, 0]), int(tris[fi, 1]), int(tris[fi, 2])
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                for fj, nu, nv in edge_to_faces[key]:
                    if fj == fi or visited[fj]:
                        continue
                    if (nu, nv) == (u, v):
                        tris[fj] = tris[fj, [0, 2, 1]]
                        flipped += 1
                    visited[fj] = True
                    q.append(fj)

    dir_edges: dict[tuple[int, int], int] = {}
    for a, b, c in tris:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            dir_edges[(u, v)] = dir_edges.get((u, v), 0) + 1
    inconsistent = sum(
        1 for (u, v), cnt in dir_edges.items() if cnt != 1 or dir_edges.get((v, u), 0) != 1
    )
    return tris, flipped, inconsistent


def load_blade_solid_shell(cache_json: Path, blade_row: str) -> BladeSurfaceMesh:
    """Load, convert to SI metres, and strictly validate a closed blade surface mesh."""
    if not cache_json.exists():
        raise FileNotFoundError(f"Assembly cache not found: {cache_json}")
    asm = json.loads(cache_json.read_text(encoding="utf-8"))
    if blade_row not in asm["rows"]:
        raise ValueError(f"Unknown blade_row '{blade_row}'. Available: {list(asm['rows'].keys())}")

    x_origin_mm = float(asm["x_origin_mm"])
    rd = asm["rows"][blade_row]
    pos_rel_mm = np.asarray(rd["positions_mm"], dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(rd["indices"], dtype=np.int32).reshape(-1, 3)
    temps = np.asarray(rd["temps_K"], dtype=np.float64)

    assert np.all(np.isfinite(pos_rel_mm)), f"{blade_row}: non-finite vertices"
    assert tris.min() >= 0 and tris.max() < len(pos_rel_mm), f"{blade_row}: invalid triangle index"
    assert len(temps) == len(pos_rel_mm), f"{blade_row}: temp/vertex count mismatch"

    b_edges, nm_edges = _edge_manifold_counts(tris)
    flipped_repaired = 0
    inconsistent_he = 0
    if b_edges == 0 and nm_edges == 0:
        tris, flipped_repaired, inconsistent_he = _orient_manifold_consistently(tris, pos_rel_mm)

    # Compute exact signed volume in mm^3 relative to blade centroid
    c_rel = pos_rel_mm.mean(axis=0)
    p = pos_rel_mm - c_rel
    v0, v1, v2 = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
    signed_vol_mm3 = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if signed_vol_mm3 < 0:
        tris = tris[:, [0, 2, 1]].copy()
        v0, v1, v2 = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
        signed_vol_mm3 = -signed_vol_mm3
        flipped_repaired = len(tris) - flipped_repaired

    cross = np.cross(v1 - v0, v2 - v0)
    areas2 = np.linalg.norm(cross, axis=1)
    area_mm2 = float(0.5 * np.sum(areas2))
    normals = cross / np.maximum(areas2[:, None], 1e-18)

    verts_m = np.empty_like(pos_rel_mm)
    verts_m[:, 0] = (pos_rel_mm[:, 0] + x_origin_mm) * 1e-3
    verts_m[:, 1] = pos_rel_mm[:, 1] * 1e-3
    verts_m[:, 2] = pos_rel_mm[:, 2] * 1e-3

    return BladeSurfaceMesh(
        blade_row=blade_row,
        vertices_m=verts_m,
        triangles=tris,
        surface_temps_K=temps,
        face_normals=normals,
        volume_mm3=signed_vol_mm3,
        surface_area_mm2=area_mm2,
        boundary_edges=b_edges,
        nonmanifold_edges=nm_edges,
        is_watertight=(b_edges == 0 and nm_edges == 0 and inconsistent_he == 0 and signed_vol_mm3 > 0),
        inconsistent_half_edges=inconsistent_he,
        flipped_triangles_repaired=flipped_repaired,
    )


def _ray_triangle_hits_count(origins: np.ndarray, direction: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """Vectorized Moller-Trumbore ray-triangle hit counter for closed-shell parity test."""
    eps = 1e-12
    e1 = v1 - v0  # (F, 3)
    e2 = v2 - v0
    h = np.cross(direction, e2)        # (F, 3)
    a = np.einsum("ij,ij->i", e1, h)   # (F,)
    valid_tri = np.abs(a) > eps
    e1, e2, h, a, v0 = e1[valid_tri], e2[valid_tri], h[valid_tri], a[valid_tri], v0[valid_tri]
    inv_a = 1.0 / a
    q_dir_e1 = None

    counts = np.zeros(len(origins), dtype=np.int32)
    # Process in moderate batches to keep memory tiny
    for i, orig in enumerate(origins):
        s = orig - v0
        u = np.einsum("ij,ij->i", s, h) * inv_a
        m = (u >= 0.0) & (u <= 1.0)
        if not np.any(m):
            continue
        q = np.cross(s[m], e1[m])
        v = np.dot(q, direction) * inv_a[m]
        m2 = (v >= 0.0) & ((u[m] + v) <= 1.0)
        if not np.any(m2):
            continue
        t = np.einsum("ij,ij->i", e2[m][m2], q[m2]) * inv_a[m][m2]
        counts[i] = int(np.sum(t > eps))
    return counts


def sample_interior_solid_points(
    mesh: BladeSurfaceMesh,
    n_target: int = 200,
    seed: int = 42,
    max_candidates: int = 12000,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Sample strictly interior 3D points (SI metres) inside a watertight blade shell."""
    if not mesh.is_watertight:
        raise ValueError(f"Blade mesh '{mesh.blade_row}' is not watertight.")
    rng = np.random.default_rng(seed)
    lo = mesh.vertices_m.min(axis=0)
    hi = mesh.vertices_m.max(axis=0)
    v0 = mesh.vertices_m[mesh.triangles[:, 0]]
    v1 = mesh.vertices_m[mesh.triangles[:, 1]]
    v2 = mesh.vertices_m[mesh.triangles[:, 2]]
    # Slight irrational ray direction avoids hitting triangle edges/vertices degenerately
    direction = np.array([0.81347, 0.41291, 0.40961], dtype=np.float64)
    direction /= np.linalg.norm(direction)

    inside_list: list[np.ndarray] = []
    tested = 0
    while sum(len(x) for x in inside_list) < n_target and tested < max_candidates:
        batch = rng.uniform(lo, hi, size=(min(1000, max_candidates - tested), 3))
        tested += len(batch)
        hits = _ray_triangle_hits_count(batch, direction, v0, v1, v2)
        ins = batch[(hits % 2) == 1]
        if len(ins) > 0:
            inside_list.append(ins)

    pts = np.vstack(inside_list)[:n_target] if inside_list else np.empty((0, 3), dtype=np.float64)
    stats = {
        "blade_row": mesh.blade_row,
        "tested_candidates": int(tested),
        "accepted_interior_points": int(len(pts)),
        "fill_ratio_est": float(sum(len(x) for x in inside_list) / max(tested, 1)),
    }
    return pts, stats
