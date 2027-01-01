"""Advanced thermo-mechanical loading builders for P1 tetrahedral FEM (SI units).

Provides:
  - Centrifugal rotational body-force assembly around an arbitrary axis/origin
    using exact linear-element polynomial integration.
  - Exterior-only boundary triangular face extraction with verified outward
    unit normals and consistent P1 surface-pressure traction integration.

No turbine operating speeds, alloy densities, or gas pressures are defaulted or
invented inside this module; callers must supply all physical inputs explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class CentrifugalLoadSpec:
    """Explicit specification for rotational centrifugal body-force loading."""

    angular_velocity_rad_s: float
    axis_direction: tuple[float, float, float]
    axis_origin_m: tuple[float, float, float]
    density_kg_m3: float | NDArray[np.float64] | None = None
    label: str = "unspecified_centrifugal_load"
    is_validated_operating_condition: bool = False

    def __post_init__(self) -> None:
        if not np.isfinite(self.angular_velocity_rad_s):
            raise ValueError("angular_velocity_rad_s must be finite.")
        axis = np.asarray(self.axis_direction, dtype=np.float64)
        if axis.shape != (3,) or not np.all(np.isfinite(axis)):
            raise ValueError("axis_direction must be a finite 3-vector.")
        if float(np.linalg.norm(axis)) <= 0.0:
            raise ValueError("axis_direction must be non-zero.")
        origin = np.asarray(self.axis_origin_m, dtype=np.float64)
        if origin.shape != (3,) or not np.all(np.isfinite(origin)):
            raise ValueError("axis_origin_m must be a finite 3-vector.")
        if self.density_kg_m3 is not None:
            rho = np.asarray(self.density_kg_m3, dtype=np.float64)
            if not np.all(np.isfinite(rho)) or np.any(rho <= 0.0):
                raise ValueError("density_kg_m3 must be finite and strictly positive.")


@dataclass(frozen=True)
class PressureLoadSpec:
    """Explicit specification for surface pressure traction on exterior faces."""

    pressure_pa: float | NDArray[np.float64]
    direction: Literal["inward_normal", "outward_normal"] = "inward_normal"
    face_selector: Literal[
        "all_boundary",
        "normal_alignment",
        "coordinate_band",
        "explicit_face_indices",
    ] = "all_boundary"
    normal_axis: int | None = None
    min_abs_normal_component: float | None = None
    max_abs_normal_component: float | None = None
    radial_axis_exclude: int | None = None
    max_abs_radial_normal: float | None = None
    coord_axis: int | None = None
    coord_min_m: float | None = None
    coord_max_m: float | None = None
    face_indices: tuple[int, ...] | None = None
    label: str = "unspecified_pressure_load"
    is_validated_operating_condition: bool = False

    def __post_init__(self) -> None:
        p = np.asarray(self.pressure_pa, dtype=np.float64)
        if not np.all(np.isfinite(p)):
            raise ValueError("pressure_pa must be finite.")
        if self.direction not in ("inward_normal", "outward_normal"):
            raise ValueError("direction must be 'inward_normal' or 'outward_normal'.")
        valid_selectors = (
            "all_boundary",
            "normal_alignment",
            "coordinate_band",
            "explicit_face_indices",
        )
        if self.face_selector not in valid_selectors:
            raise ValueError(f"face_selector must be one of {valid_selectors}.")


def _normalize_axis(axis_direction: ArrayLike) -> NDArray[np.float64]:
    axis = np.asarray(axis_direction, dtype=np.float64)
    if axis.shape != (3,) or not np.all(np.isfinite(axis)):
        raise ValueError("axis_direction must be a finite 3-vector.")
    norm = float(np.linalg.norm(axis))
    if norm <= 0.0:
        raise ValueError("axis_direction must be non-zero.")
    return axis / norm


def compute_centrifugal_acceleration(
    points_m: ArrayLike,
    *,
    angular_velocity_rad_s: float,
    axis_direction: ArrayLike,
    axis_origin_m: ArrayLike,
) -> NDArray[np.float64]:
    """Compute centrifugal acceleration ``omega^2 * r_perp`` [m/s^2] at 3D points."""
    pts = np.asarray(points_m, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or not np.all(np.isfinite(pts)):
        raise ValueError("points_m must be finite with shape (N, 3).")
    if not np.isfinite(angular_velocity_rad_s):
        raise ValueError("angular_velocity_rad_s must be finite.")
    axis_unit = _normalize_axis(axis_direction)
    origin = np.asarray(axis_origin_m, dtype=np.float64)
    if origin.shape != (3,) or not np.all(np.isfinite(origin)):
        raise ValueError("axis_origin_m must be a finite 3-vector.")

    rel = pts - origin[np.newaxis, :]
    axial_proj = np.einsum("ij,j->i", rel, axis_unit)[:, np.newaxis] * axis_unit[np.newaxis, :]
    r_perp = rel - axial_proj
    return (float(angular_velocity_rad_s) ** 2) * r_perp


def _tet_volumes(nodes: NDArray[np.float64], elements: NDArray[np.int64]) -> NDArray[np.float64]:
    p0 = nodes[elements[:, 0]]
    p1 = nodes[elements[:, 1]]
    p2 = nodes[elements[:, 2]]
    p3 = nodes[elements[:, 3]]
    vols = np.abs(np.einsum("ij,ij->i", p1 - p0, np.cross(p2 - p0, p3 - p0))) / 6.0
    if not np.all(np.isfinite(vols)) or np.any(vols <= 1e-18):
        raise ValueError("Mesh contains a degenerate or near-zero-volume tetrahedron.")
    return vols


def assemble_centrifugal_nodal_forces(
    nodes_m: ArrayLike,
    tetrahedra: ArrayLike,
    spec: CentrifugalLoadSpec,
    *,
    element_density_kg_m3: ArrayLike | None = None,
    nodal_density_kg_m3: ArrayLike | None = None,
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Assemble exact consistent P1 tetrahedral centrifugal nodal forces [N].

    Density precedence:
      1. ``element_density_kg_m3`` if provided (shape ``(M,)``)
      2. ``nodal_density_kg_m3`` if provided (shape ``(N,)``)
      3. ``spec.density_kg_m3`` (scalar, ``(N,)``, or ``(M,)``)
    Raises ``ValueError`` if no density source is supplied.
    """
    nodes = np.asarray(nodes_m, dtype=np.float64)
    elements = np.asarray(tetrahedra, dtype=np.int64)
    if nodes.ndim != 2 or nodes.shape[1] != 3 or len(nodes) < 4:
        raise ValueError("nodes_m must have shape (N, 3) with N >= 4.")
    if elements.ndim != 2 or elements.shape[1] != 4 or len(elements) == 0:
        raise ValueError("tetrahedra must have shape (M, 4) with M >= 1.")
    if np.any(elements < 0) or np.any(elements >= len(nodes)):
        raise ValueError("tetrahedra contains out-of-range node indices.")

    n_nodes = len(nodes)
    n_elems = len(elements)

    elem_rho: NDArray[np.float64] | None = None
    node_rho: NDArray[np.float64] | None = None

    if element_density_kg_m3 is not None:
        arr = np.asarray(element_density_kg_m3, dtype=np.float64)
        if arr.shape != (n_elems,) or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
            raise ValueError("element_density_kg_m3 must be finite positive shape (M,).")
        elem_rho = arr
    elif nodal_density_kg_m3 is not None:
        arr = np.asarray(nodal_density_kg_m3, dtype=np.float64)
        if arr.shape != (n_nodes,) or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
            raise ValueError("nodal_density_kg_m3 must be finite positive shape (N,).")
        node_rho = arr
    elif spec.density_kg_m3 is not None:
        arr = np.asarray(spec.density_kg_m3, dtype=np.float64)
        if arr.ndim == 0:
            elem_rho = np.full(n_elems, float(arr), dtype=np.float64)
        elif arr.shape == (n_elems,):
            elem_rho = arr
        elif arr.shape == (n_nodes,):
            node_rho = arr
        else:
            raise ValueError(
                f"spec.density_kg_m3 must be scalar, shape ({n_elems},) [element], "
                f"or shape ({n_nodes},) [nodal]; got {arr.shape}."
            )
    else:
        raise ValueError(
            "Density must be explicitly supplied via CentrifugalLoadSpec.density_kg_m3 "
            "or a temperature-dependent material model."
        )

    axis_unit = _normalize_axis(spec.axis_direction)
    origin = np.asarray(spec.axis_origin_m, dtype=np.float64)
    accel = compute_centrifugal_acceleration(
        nodes,
        angular_velocity_rad_s=spec.angular_velocity_rad_s,
        axis_direction=axis_unit,
        axis_origin_m=origin,
    )

    rel = nodes - origin[np.newaxis, :]
    r_perp = rel - np.einsum("ij,j->i", rel, axis_unit)[:, np.newaxis] * axis_unit[np.newaxis, :]
    radii = np.linalg.norm(r_perp, axis=1)

    vols = _tet_volumes(nodes, elements)
    forces = np.zeros((n_nodes, 3), dtype=np.float64)
    total_mass = 0.0

    if elem_rho is not None:
        # Exact linear body-force integral: int_Ve N_a (rho_e * a_c(x)) dV
        # = (rho_e * V_e / 20) * (a_a + sum_{b=0..3} a_b) = (rho_e * V_e / 20) * (a_a + 4 * a_mean)
        elem_accel = accel[elements]  # (M, 4, 3)
        sum_accel = np.sum(elem_accel, axis=1, keepdims=True)  # (M, 1, 3)
        f_elem = (elem_rho * vols / 20.0)[:, np.newaxis, np.newaxis] * (elem_accel + sum_accel)
        for local_idx in range(4):
            np.add.at(forces, elements[:, local_idx], f_elem[:, local_idx, :])
        total_mass = float(np.sum(elem_rho * vols))
        rho_summary = {
            "mode": "per_element_or_constant",
            "min_kg_m3": float(elem_rho.min()),
            "max_kg_m3": float(elem_rho.max()),
            "mean_kg_m3": float(elem_rho.mean()),
        }
    else:
        assert node_rho is not None
        # Exact polynomial integral of int_Ve N_a * (sum_b N_b rho_b) * (sum_c N_c a_c) dV
        # using symmetric simplex identity int_Ve N_a N_b N_c dV = (V_e / 120) * W_{abc}.
        w_abc = np.ones((4, 4, 4), dtype=np.float64)
        for a in range(4):
            for b in range(4):
                for c in range(4):
                    n_distinct = len({a, b, c})
                    if n_distinct == 1:
                        w_abc[a, b, c] = 6.0
                    elif n_distinct == 2:
                        w_abc[a, b, c] = 2.0
                    else:
                        w_abc[a, b, c] = 1.0
        w_abc /= 120.0
        elem_rho_n = node_rho[elements]       # (M, 4)
        elem_accel = accel[elements]          # (M, 4, 3)
        f_elem = vols[:, np.newaxis, np.newaxis] * np.einsum(
            "abc,mb,mcd->mad", w_abc, elem_rho_n, elem_accel
        )
        for local_idx in range(4):
            np.add.at(forces, elements[:, local_idx], f_elem[:, local_idx, :])
        total_mass = float(np.sum(np.mean(elem_rho_n, axis=1) * vols))
        rho_summary = {
            "mode": "nodal_interpolated",
            "min_kg_m3": float(node_rho.min()),
            "max_kg_m3": float(node_rho.max()),
            "mean_kg_m3": float(node_rho.mean()),
        }

    net_force = np.sum(forces, axis=0)
    metadata: dict[str, Any] = {
        "load_type": "centrifugal_body_force",
        "label": spec.label,
        "is_validated_operating_condition": spec.is_validated_operating_condition,
        "angular_velocity_rad_s": float(spec.angular_velocity_rad_s),
        "rpm_equivalent": float(spec.angular_velocity_rad_s * 60.0 / (2.0 * np.pi)),
        "axis_direction_unit": axis_unit.tolist(),
        "axis_origin_m": origin.tolist(),
        "density_kg_m3": rho_summary,
        "total_mass_kg": total_mass,
        "total_volume_m3": float(np.sum(vols)),
        "min_radius_from_axis_m": float(radii.min()),
        "max_radius_from_axis_m": float(radii.max()),
        "max_centrifugal_accel_m_s2": float(np.linalg.norm(accel, axis=1).max()),
        "total_force_vector_n": net_force.tolist(),
        "total_force_magnitude_n": float(np.linalg.norm(net_force)),
    }
    return forces, metadata


def extract_outward_boundary_triangles(
    nodes_m: ArrayLike,
    tetrahedra: ArrayLike,
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """Extract strictly exterior boundary faces with verified outward unit normals.

    Internal shared faces (belonging to 2 tetrahedra) are strictly excluded.
    Raises ``ValueError`` on non-manifold faces belonging to > 2 tetrahedra or
    zero-area boundary triangles.
    """
    nodes = np.asarray(nodes_m, dtype=np.float64)
    elements = np.asarray(tetrahedra, dtype=np.int64)
    if nodes.ndim != 2 or nodes.shape[1] != 3 or len(nodes) < 4:
        raise ValueError("nodes_m must have shape (N, 3) with N >= 4.")
    if elements.ndim != 2 or elements.shape[1] != 4 or len(elements) == 0:
        raise ValueError("tetrahedra must have shape (M, 4) with M >= 1.")

    # Map sorted face tuple -> list of (face_nodes, opposite_node)
    face_records: dict[tuple[int, int, int], list[tuple[tuple[int, int, int], int]]] = {}
    for row in elements:
        a, b, c, d = int(row[0]), int(row[1]), int(row[2]), int(row[3])
        for face, opp in (
            ((a, b, c), d),
            ((a, b, d), c),
            ((a, c, d), b),
            ((b, c, d), a),
        ):
            key = tuple(sorted(face))
            face_records.setdefault(key, []).append((face, opp))

    boundary_faces: list[tuple[int, int, int]] = []
    outward_normals: list[NDArray[np.float64]] = []
    face_areas: list[float] = []

    for key, entries in face_records.items():
        if len(entries) == 2:
            # Shared interior face — strictly skip.
            continue
        if len(entries) > 2:
            raise ValueError(
                f"Non-manifold face {key} shared by {len(entries)} tetrahedra; "
                "cannot reliably assign exterior pressure traction."
            )
        (i0, i1, i2), opp = entries[0]
        p0, p1, p2 = nodes[i0], nodes[i1], nodes[i2]
        p_opp = nodes[opp]
        cross = np.cross(p1 - p0, p2 - p0)
        area2 = float(np.linalg.norm(cross))
        if not np.isfinite(area2) or area2 <= 1e-18:
            raise ValueError(f"Degenerate zero-area boundary triangle {(i0, i1, i2)}.")
        normal = cross / area2
        centroid = (p0 + p1 + p2) / 3.0
        # Orient strictly outward away from the owning tetrahedron's opposite vertex.
        if float(np.dot(normal, centroid - p_opp)) < 0.0:
            i1, i2 = i2, i1
            normal = -normal
        boundary_faces.append((i0, i1, i2))
        outward_normals.append(normal)
        face_areas.append(0.5 * area2)

    if not boundary_faces:
        raise ValueError("No exterior boundary faces found in tetrahedral mesh.")

    return (
        np.asarray(boundary_faces, dtype=np.int64),
        np.asarray(outward_normals, dtype=np.float64),
        np.asarray(face_areas, dtype=np.float64),
    )


def select_boundary_faces(
    nodes_m: NDArray[np.float64],
    boundary_faces: NDArray[np.int64],
    outward_normals: NDArray[np.float64],
    spec: PressureLoadSpec,
) -> NDArray[np.int64]:
    """Select exterior boundary face indices matching ``spec.face_selector``."""
    n_b = len(boundary_faces)
    centroids = nodes_m[boundary_faces].mean(axis=1)

    if spec.face_selector == "all_boundary":
        return np.arange(n_b, dtype=np.int64)

    if spec.face_selector == "explicit_face_indices":
        if spec.face_indices is None or len(spec.face_indices) == 0:
            raise ValueError("explicit_face_indices selector requires non-empty face_indices.")
        idx = np.asarray(spec.face_indices, dtype=np.int64)
        if np.any(idx < 0) or np.any(idx >= n_b):
            raise ValueError(
                f"Explicit boundary face index out of range [0, {n_b})."
            )
        if len(np.unique(idx)) != len(idx):
            raise ValueError("Duplicate face indices in explicit_face_indices.")
        return idx

    if spec.face_selector == "normal_alignment":
        mask = np.ones(n_b, dtype=bool)
        if spec.normal_axis is not None:
            if spec.normal_axis not in (0, 1, 2):
                raise ValueError("normal_axis must be 0, 1, or 2.")
            comp = np.abs(outward_normals[:, spec.normal_axis])
            if spec.min_abs_normal_component is not None:
                mask &= comp >= float(spec.min_abs_normal_component)
            if spec.max_abs_normal_component is not None:
                mask &= comp <= float(spec.max_abs_normal_component)
        if spec.radial_axis_exclude is not None:
            # Exclude faces aligned with the radial direction perpendicular to spin axis.
            if spec.radial_axis_exclude not in (0, 1, 2):
                raise ValueError("radial_axis_exclude must be 0, 1, or 2.")
            if spec.max_abs_radial_normal is None:
                raise ValueError("max_abs_radial_normal must be supplied with radial_axis_exclude.")
            axes = [ax for ax in (0, 1, 2) if ax != spec.radial_axis_exclude]
            r_xy = centroids[:, axes]
            r_norm = np.linalg.norm(r_xy, axis=1, keepdims=True)
            if np.any(r_norm <= 1e-15):
                raise ValueError("Cannot compute radial unit vector at axis origin.")
            e_r = r_xy / r_norm
            n_r = np.abs(np.einsum("ij,ij->i", outward_normals[:, axes], e_r))
            mask &= n_r <= float(spec.max_abs_radial_normal)
        selected = np.nonzero(mask)[0].astype(np.int64)
        if selected.size == 0:
            raise ValueError("normal_alignment selector matched zero boundary faces.")
        return selected

    if spec.face_selector == "coordinate_band":
        if spec.coord_axis not in (0, 1, 2):
            raise ValueError("coordinate_band selector requires coord_axis in {0, 1, 2}.")
        coord = centroids[:, spec.coord_axis]
        mask = np.ones(n_b, dtype=bool)
        if spec.coord_min_m is not None:
            mask &= coord >= float(spec.coord_min_m)
        if spec.coord_max_m is not None:
            mask &= coord <= float(spec.coord_max_m)
        selected = np.nonzero(mask)[0].astype(np.int64)
        if selected.size == 0:
            raise ValueError("coordinate_band selector matched zero boundary faces.")
        return selected

    raise ValueError(f"Unsupported face_selector: {spec.face_selector!r}.")


def assemble_pressure_nodal_forces(
    nodes_m: ArrayLike,
    tetrahedra: ArrayLike,
    spec: PressureLoadSpec,
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Assemble exact consistent P1 surface-pressure nodal forces on exterior faces [N]."""
    nodes = np.asarray(nodes_m, dtype=np.float64)
    elements = np.asarray(tetrahedra, dtype=np.int64)

    boundary_faces, outward_normals, face_areas = extract_outward_boundary_triangles(
        nodes, elements
    )
    selected_idx = select_boundary_faces(nodes, boundary_faces, outward_normals, spec)

    p_raw = np.asarray(spec.pressure_pa, dtype=np.float64)
    if p_raw.ndim == 0:
        p_sel = np.full(len(selected_idx), float(p_raw), dtype=np.float64)
    elif p_raw.shape == (len(selected_idx),):
        p_sel = p_raw
    elif p_raw.shape == (len(boundary_faces),):
        p_sel = p_raw[selected_idx]
    else:
        raise ValueError(
            f"pressure_pa must be scalar, shape ({len(selected_idx)},) [selected faces], "
            f"or shape ({len(boundary_faces)},) [all boundary faces]; got {p_raw.shape}."
        )

    sign = -1.0 if spec.direction == "inward_normal" else 1.0
    sel_faces = boundary_faces[selected_idx]
    sel_normals = outward_normals[selected_idx]
    sel_areas = face_areas[selected_idx]

    # Exact consistent P1 integral of uniform traction t = sign * p * n_out over a triangle:
    # f_node = (A / 3) * t
    face_forces = (sign * p_sel * sel_areas)[:, np.newaxis] * sel_normals  # (S, 3)
    per_node_force = face_forces / 3.0

    forces = np.zeros((len(nodes), 3), dtype=np.float64)
    for local_idx in range(3):
        np.add.at(forces, sel_faces[:, local_idx], per_node_force)

    # Independent Gauss divergence-theorem check of the extracted exterior boundary normals.
    vols = _tet_volumes(nodes, elements)
    total_vol = float(np.sum(vols))
    b_centroids = nodes[boundary_faces].mean(axis=1)
    div_vol = float(np.sum(face_areas * np.einsum("ij,ij->i", b_centroids, outward_normals)) / 3.0)
    div_vol_rel_err = abs(div_vol - total_vol) / max(total_vol, 1e-30)

    net_force = np.sum(forces, axis=0)
    metadata: dict[str, Any] = {
        "load_type": "surface_pressure_traction",
        "label": spec.label,
        "is_validated_operating_condition": spec.is_validated_operating_condition,
        "direction": spec.direction,
        "face_selector": spec.face_selector,
        "total_boundary_face_count": int(len(boundary_faces)),
        "selected_face_count": int(len(selected_idx)),
        "internal_faces_loaded": 0,
        "total_boundary_area_m2": float(np.sum(face_areas)),
        "loaded_area_m2": float(np.sum(sel_areas)),
        "pressure_summary_pa": {
            "min_pa": float(p_sel.min()),
            "max_pa": float(p_sel.max()),
            "mean_pa": float(p_sel.mean()),
        },
        "net_force_vector_n": net_force.tolist(),
        "net_force_magnitude_n": float(np.linalg.norm(net_force)),
        "sum_abs_face_force_n": float(np.sum(np.linalg.norm(face_forces, axis=1))),
        "divergence_theorem_volume_rel_error": div_vol_rel_err,
    }
    return forces, metadata
