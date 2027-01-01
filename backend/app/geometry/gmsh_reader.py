"""Strict Gmsh tetrahedral mesh reader and validator (SI metres).

Supports:
  - ASCII Gmsh 2.x (file_type = 0, data_size = 8) tetrahedral meshes.
  - ASCII Gmsh 4.x (file_type = 0, data_size = 8) tetrahedral meshes.
  - Binary Gmsh 2.x (file_type = 1, data_size = 8, validated endianness marker)
    when ``allow_binary_v2=True``, because the existing Stage 4 conformal
    meshes in ``results/stage4_solid_thermal/meshes_conformal/`` were exported
    by ``meshio`` using Gmsh 2.2 binary format and must not be overwritten.

Scientific and integrity guarantees:
  - Node connectivity is converted deterministically to zero-based indices.
  - Coordinates are preserved in SI metres (explicit unit conversion supported).
  - Unsupported versions, binary Gmsh 4.x, non-tetrahedral element types,
    incomplete sections, malformed payloads, duplicate tags, missing node
    references, non-finite coordinates, degenerate tetrahedra, and inverted
    tetrahedra are rejected explicitly.
  - Invalid elements are NEVER silently discarded or silently re-oriented.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import struct
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

STAGE4_BLADE_ROWS: tuple[str, ...] = ("Stator_1", "Rotor_1", "Stator_2", "Rotor_2")
GMSH_TET4_ELEMENT_TYPE = 4

UNIT_SCALES_TO_METRES: dict[str, float] = {
    "m": 1.0,
    "mm": 1e-3,
    "cm": 1e-2,
    "in": 0.0254,
}


@dataclass(frozen=True)
class MeshValidationReport:
    """Comprehensive geometric and topological validation summary for a tet mesh."""

    node_count: int
    element_count: int
    orphan_node_count: int
    invalid_index_element_count: int
    duplicate_node_element_count: int
    positive_volume_element_count: int
    negative_volume_element_count: int
    degenerate_element_count: int
    orientation_status: Literal["all_positive", "all_negative", "mixed", "invalid"]
    orientation_consistent: bool
    total_abs_volume_m3: float
    total_signed_volume_m3: float
    min_abs_volume_m3: float
    max_abs_volume_m3: float
    min_signed_volume_m3: float
    max_signed_volume_m3: float
    mean_ratio_quality_min: float
    mean_ratio_quality_p05: float
    mean_ratio_quality_mean: float
    aspect_ratio_mean: float
    aspect_ratio_max: float
    boundary_triangle_count: int
    boundary_node_count: int
    boundary_open_edges: int
    boundary_nonmanifold_edges: int
    boundary_closed_watertight: bool
    bbox_min_m: tuple[float, float, float]
    bbox_max_m: tuple[float, float, float]
    min_volume_threshold_m3: float
    is_valid: bool
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        data = asdict(self)
        data["bbox_min_m"] = list(self.bbox_min_m)
        data["bbox_max_m"] = list(self.bbox_max_m)
        data["errors"] = list(self.errors)
        return data


@dataclass(frozen=True)
class GmshTetrahedralMesh:
    """Validated 4-node linear tetrahedral mesh in SI metres."""

    nodes_m: NDArray[np.float64]
    tetrahedra: NDArray[np.int64]
    node_tags: NDArray[np.int64]
    element_tags: NDArray[np.int64]
    gmsh_version: str
    file_format: Literal["ascii", "binary"]
    source_unit: str
    unit_scale_to_m: float
    source_path: str | None
    is_boundary_node: NDArray[np.bool_] | None
    validation: MeshValidationReport


def _signed_volumes(nodes_m: NDArray[np.float64], tets: NDArray[np.int64]) -> NDArray[np.float64]:
    """Compute signed volumes matching ``det([1, p]) / 6`` convention."""
    p0 = nodes_m[tets[:, 0]]
    p1 = nodes_m[tets[:, 1]]
    p2 = nodes_m[tets[:, 2]]
    p3 = nodes_m[tets[:, 3]]
    return np.einsum("ij,ij->i", p1 - p0, np.cross(p2 - p0, p3 - p0)) / 6.0


def _boundary_topology(tets: NDArray[np.int64]) -> tuple[int, int, int, int]:
    """Return ``(boundary_tris, boundary_nodes, open_edges, nonmanifold_edges)``."""
    face_counts: dict[tuple[int, int, int], int] = {}
    for a, b, c, d in tets:
        ia, ib, ic, id_ = int(a), int(b), int(c), int(d)
        for f in (
            tuple(sorted((ia, ib, ic))),
            tuple(sorted((ia, ib, id_))),
            tuple(sorted((ia, ic, id_))),
            tuple(sorted((ib, ic, id_))),
        ):
            face_counts[f] = face_counts.get(f, 0) + 1

    boundary_faces = [f for f, count in face_counts.items() if count == 1]
    boundary_nodes: set[int] = set()
    edge_counts: dict[tuple[int, int], int] = {}
    for i0, i1, i2 in boundary_faces:
        boundary_nodes.add(i0)
        boundary_nodes.add(i1)
        boundary_nodes.add(i2)
        for u, v in ((i0, i1), (i1, i2), (i2, i0)):
            key = (u, v) if u < v else (v, u)
            edge_counts[key] = edge_counts.get(key, 0) + 1

    open_edges = sum(1 for count in edge_counts.values() if count == 1)
    nonmanifold_edges = sum(1 for count in edge_counts.values() if count > 2)
    return len(boundary_faces), len(boundary_nodes), open_edges, nonmanifold_edges


def validate_tetrahedral_mesh(
    nodes_m: np.ndarray,
    tetrahedra: np.ndarray,
    *,
    min_volume_m3: float = 1e-18,
    check_boundary_topology: bool = True,
) -> MeshValidationReport:
    """Validate node coordinates, connectivity, volume, orientation, and topology.

    Invalid elements are never discarded or modified. All violations are recorded
    in ``errors`` and reflected in ``is_valid``.
    """
    nodes = np.asarray(nodes_m, dtype=np.float64)
    tets = np.asarray(tetrahedra, dtype=np.int64)
    errors: list[str] = []

    if nodes.ndim != 2 or nodes.shape[1] != 3 or len(nodes) < 4:
        raise ValueError("nodes_m must have shape (N, 3) with N >= 4.")
    if not np.all(np.isfinite(nodes)):
        raise ValueError("Mesh contains non-finite node coordinates.")
    if tets.ndim != 2 or tets.shape[1] != 4 or len(tets) == 0:
        raise ValueError("tetrahedra must have shape (M, 4) with M >= 1.")
    if not np.isfinite(min_volume_m3) or min_volume_m3 < 0.0:
        raise ValueError("min_volume_m3 must be finite and non-negative.")

    invalid_idx_mask = np.any((tets < 0) | (tets >= len(nodes)), axis=1)
    invalid_idx_count = int(np.sum(invalid_idx_mask))
    if invalid_idx_count > 0:
        bad = np.nonzero(invalid_idx_mask)[0][:5].tolist()
        errors.append(
            f"{invalid_idx_count} tetrahedra contain out-of-range node indices (first indices: {bad})."
        )

    dup_mask = np.zeros(len(tets), dtype=bool)
    for idx, row in enumerate(tets):
        if len(set(row.tolist())) != 4:
            dup_mask[idx] = True
    dup_count = int(np.sum(dup_mask))
    if dup_count > 0:
        bad = np.nonzero(dup_mask)[0][:5].tolist()
        errors.append(
            f"{dup_count} tetrahedra contain duplicate node indices (first indices: {bad})."
        )

    if invalid_idx_count > 0:
        bbox_min = tuple(float(v) for v in nodes.min(axis=0))
        bbox_max = tuple(float(v) for v in nodes.max(axis=0))
        return MeshValidationReport(
            node_count=int(len(nodes)),
            element_count=int(len(tets)),
            orphan_node_count=0,
            invalid_index_element_count=invalid_idx_count,
            duplicate_node_element_count=dup_count,
            positive_volume_element_count=0,
            negative_volume_element_count=0,
            degenerate_element_count=0,
            orientation_status="invalid",
            orientation_consistent=False,
            total_abs_volume_m3=0.0,
            total_signed_volume_m3=0.0,
            min_abs_volume_m3=0.0,
            max_abs_volume_m3=0.0,
            min_signed_volume_m3=0.0,
            max_signed_volume_m3=0.0,
            mean_ratio_quality_min=0.0,
            mean_ratio_quality_p05=0.0,
            mean_ratio_quality_mean=0.0,
            aspect_ratio_mean=0.0,
            aspect_ratio_max=0.0,
            boundary_triangle_count=0,
            boundary_node_count=0,
            boundary_open_edges=0,
            boundary_nonmanifold_edges=0,
            boundary_closed_watertight=False,
            bbox_min_m=bbox_min,  # type: ignore[arg-type]
            bbox_max_m=bbox_max,  # type: ignore[arg-type]
            min_volume_threshold_m3=float(min_volume_m3),
            is_valid=False,
            errors=tuple(errors),
        )

    used_nodes = np.unique(tets.ravel())
    orphan_count = int(len(nodes) - len(used_nodes))
    if orphan_count > 0:
        errors.append(f"{orphan_count} orphan (unreferenced) nodes found in mesh.")

    sv = _signed_volumes(nodes, tets)
    if not np.all(np.isfinite(sv)):
        raise ValueError("Computed tetrahedron signed volumes contain non-finite values.")
    abs_v = np.abs(sv)

    deg_mask = abs_v <= min_volume_m3
    pos_mask = sv > min_volume_m3
    neg_mask = sv < -min_volume_m3

    deg_count = int(np.sum(deg_mask))
    pos_count = int(np.sum(pos_mask))
    neg_count = int(np.sum(neg_mask))

    if deg_count > 0:
        bad = np.nonzero(deg_mask)[0][:5].tolist()
        errors.append(
            f"{deg_count} degenerate or near-zero-volume tetrahedra (|V| <= {min_volume_m3:.3e} m^3; first indices: {bad})."
        )
    if neg_count > 0:
        bad = np.nonzero(neg_mask)[0][:5].tolist()
        errors.append(
            f"{neg_count} negatively oriented (inverted) tetrahedra (first indices: {bad})."
        )

    if deg_count > 0 or dup_count > 0:
        orientation_status: Literal["all_positive", "all_negative", "mixed", "invalid"] = "invalid"
        orientation_consistent = False
    elif pos_count == len(tets):
        orientation_status = "all_positive"
        orientation_consistent = True
    elif neg_count == len(tets):
        orientation_status = "all_negative"
        orientation_consistent = True
    else:
        orientation_status = "mixed"
        orientation_consistent = False

    # Element shape quality metrics (mean-ratio in [0, 1], aspect ratio >= 1).
    p0, p1, p2, p3 = nodes[tets[:, 0]], nodes[tets[:, 1]], nodes[tets[:, 2]], nodes[tets[:, 3]]
    edges = np.stack(
        [
            np.linalg.norm(p1 - p0, axis=1),
            np.linalg.norm(p2 - p0, axis=1),
            np.linalg.norm(p3 - p0, axis=1),
            np.linalg.norm(p2 - p1, axis=1),
            np.linalg.norm(p3 - p1, axis=1),
            np.linalg.norm(p3 - p2, axis=1),
        ],
        axis=1,
    )
    l_max = edges.max(axis=1)
    sum_l2 = np.sum(edges ** 2, axis=1)
    mean_ratio = np.where(
        sum_l2 > 0.0,
        12.0 * np.power(3.0 * abs_v, 2.0 / 3.0) / np.maximum(sum_l2, 1e-30),
        0.0,
    )

    a0 = 0.5 * np.linalg.norm(np.cross(p2 - p1, p3 - p1), axis=1)
    a1 = 0.5 * np.linalg.norm(np.cross(p2 - p0, p3 - p0), axis=1)
    a2 = 0.5 * np.linalg.norm(np.cross(p1 - p0, p3 - p0), axis=1)
    a3 = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    area_tot = a0 + a1 + a2 + a3
    denom_ar = 2.0 * np.sqrt(6.0) * (3.0 * abs_v)
    aspect_ratio = np.where(
        denom_ar > 0.0,
        l_max * area_tot / np.maximum(denom_ar, 1e-30),
        np.inf,
    )
    finite_ar = aspect_ratio[np.isfinite(aspect_ratio)]
    ar_mean = float(finite_ar.mean()) if finite_ar.size else float("inf")
    ar_max = float(aspect_ratio.max()) if aspect_ratio.size else float("inf")

    if check_boundary_topology and dup_count == 0:
        b_tris, b_nodes, open_edges, nm_edges = _boundary_topology(tets)
        b_closed = open_edges == 0 and nm_edges == 0
        if not b_closed:
            errors.append(
                f"Boundary surface is not closed/manifold (open_edges={open_edges}, nonmanifold_edges={nm_edges})."
            )
    else:
        b_tris, b_nodes, open_edges, nm_edges = 0, 0, 0, 0
        b_closed = False

    bbox_min = tuple(float(v) for v in nodes.min(axis=0))
    bbox_max = tuple(float(v) for v in nodes.max(axis=0))

    is_valid = (
        invalid_idx_count == 0
        and dup_count == 0
        and orphan_count == 0
        and deg_count == 0
        and neg_count == 0
        and (b_closed if check_boundary_topology else True)
    )

    return MeshValidationReport(
        node_count=int(len(nodes)),
        element_count=int(len(tets)),
        orphan_node_count=orphan_count,
        invalid_index_element_count=invalid_idx_count,
        duplicate_node_element_count=dup_count,
        positive_volume_element_count=pos_count,
        negative_volume_element_count=neg_count,
        degenerate_element_count=deg_count,
        orientation_status=orientation_status,
        orientation_consistent=orientation_consistent,
        total_abs_volume_m3=float(abs_v.sum()),
        total_signed_volume_m3=float(sv.sum()),
        min_abs_volume_m3=float(abs_v.min()),
        max_abs_volume_m3=float(abs_v.max()),
        min_signed_volume_m3=float(sv.min()),
        max_signed_volume_m3=float(sv.max()),
        mean_ratio_quality_min=float(mean_ratio.min()),
        mean_ratio_quality_p05=float(np.percentile(mean_ratio, 5)),
        mean_ratio_quality_mean=float(mean_ratio.mean()),
        aspect_ratio_mean=ar_mean,
        aspect_ratio_max=ar_max,
        boundary_triangle_count=b_tris,
        boundary_node_count=b_nodes,
        boundary_open_edges=open_edges,
        boundary_nonmanifold_edges=nm_edges,
        boundary_closed_watertight=b_closed,
        bbox_min_m=bbox_min,  # type: ignore[arg-type]
        bbox_max_m=bbox_max,  # type: ignore[arg-type]
        min_volume_threshold_m3=float(min_volume_m3),
        is_valid=is_valid,
        errors=tuple(errors),
    )


def _read_line_bytes(raw: bytes, pos: int) -> tuple[bytes, int]:
    """Read a single LF/CRLF-terminated line starting at ``pos``."""
    if pos >= len(raw):
        raise ValueError("Unexpected end of Gmsh file.")
    nl = raw.find(b"\n", pos)
    if nl == -1:
        line = raw[pos:]
        next_pos = len(raw)
    else:
        line = raw[pos:nl]
        next_pos = nl + 1
    if line.endswith(b"\r"):
        line = line[:-1]
    return line, next_pos


def _parse_int_strict(token: str, label: str) -> int:
    try:
        return int(token)
    except ValueError as exc:
        raise ValueError(f"Malformed integer for {label}: {token!r}.") from exc


def _parse_float_strict(token: str, label: str) -> float:
    try:
        val = float(token)
    except ValueError as exc:
        raise ValueError(f"Malformed float for {label}: {token!r}.") from exc
    if not np.isfinite(val):
        raise ValueError(f"Non-finite coordinate/value for {label}: {token!r}.")
    return val


def _consume_newline(raw: bytes, pos: int) -> int:
    """Consume an optional single LF or CRLF delimiter."""
    if pos < len(raw) and raw[pos : pos + 2] == b"\r\n":
        return pos + 2
    if pos < len(raw) and raw[pos : pos + 1] == b"\n":
        return pos + 1
    return pos


def _parse_gmsh2_sections(
    raw: bytes,
    pos: int,
    endian: str,
    file_format: Literal["ascii", "binary"],
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], NDArray[np.bool_] | None]:
    """Parse Gmsh 2.x sections starting immediately after ``$EndMeshFormat``."""
    node_tags: NDArray[np.int64] | None = None
    node_coords: NDArray[np.float64] | None = None
    elem_tags: NDArray[np.int64] | None = None
    elem_conn: NDArray[np.int64] | None = None
    is_boundary_node: NDArray[np.bool_] | None = None
    seen_sections: set[str] = set()

    while pos < len(raw):
        line_b, pos = _read_line_bytes(raw, pos)
        marker = line_b.decode("ascii", errors="strict").strip()
        if not marker:
            continue
        if not marker.startswith("$"):
            raise ValueError(f"Expected Gmsh section header starting with '$', got {marker!r}.")

        if marker == "$Nodes":
            if "$Nodes" in seen_sections:
                raise ValueError("Duplicate $Nodes section in Gmsh file.")
            seen_sections.add("$Nodes")
            count_b, pos = _read_line_bytes(raw, pos)
            n_nodes = _parse_int_strict(count_b.decode("ascii").strip(), "Gmsh2 node count")
            if n_nodes < 4:
                raise ValueError(f"Gmsh mesh must contain at least 4 nodes, got {n_nodes}.")

            if file_format == "ascii":
                tags_list: list[int] = []
                coords_list: list[list[float]] = []
                for idx in range(n_nodes):
                    row_b, pos = _read_line_bytes(raw, pos)
                    parts = row_b.decode("ascii").split()
                    if len(parts) != 4:
                        raise ValueError(
                            f"Malformed Gmsh2 node line {idx}: expected 4 tokens, got {len(parts)}."
                        )
                    tag = _parse_int_strict(parts[0], "node tag")
                    if tag <= 0:
                        raise ValueError(f"Gmsh node tag must be positive, got {tag}.")
                    x = _parse_float_strict(parts[1], "node x")
                    y = _parse_float_strict(parts[2], "node y")
                    z = _parse_float_strict(parts[3], "node z")
                    tags_list.append(tag)
                    coords_list.append([x, y, z])
                node_tags = np.asarray(tags_list, dtype=np.int64)
                node_coords = np.asarray(coords_list, dtype=np.float64)
            else:
                record_dtype = np.dtype(
                    [("tag", f"{endian}i4"), ("x", f"{endian}f8"), ("y", f"{endian}f8"), ("z", f"{endian}f8")]
                )
                n_bytes = n_nodes * record_dtype.itemsize
                if pos + n_bytes > len(raw):
                    raise ValueError("Truncated binary $Nodes payload in Gmsh 2.x file.")
                records = np.frombuffer(raw, dtype=record_dtype, count=n_nodes, offset=pos)
                pos += n_bytes
                pos = _consume_newline(raw, pos)
                node_tags = records["tag"].astype(np.int64)
                if np.any(node_tags <= 0):
                    raise ValueError("Binary Gmsh2 node tags must be positive.")
                node_coords = np.column_stack(
                    [records["x"], records["y"], records["z"]]
                ).astype(np.float64)
                if not np.all(np.isfinite(node_coords)):
                    raise ValueError("Binary Gmsh2 mesh contains non-finite node coordinates.")

            end_b, pos = _read_line_bytes(raw, pos)
            if end_b.decode("ascii").strip() != "$EndNodes":
                raise ValueError(f"Expected $EndNodes, got {end_b!r}.")

        elif marker == "$Elements":
            if "$Elements" in seen_sections:
                raise ValueError("Duplicate $Elements section in Gmsh file.")
            seen_sections.add("$Elements")
            count_b, pos = _read_line_bytes(raw, pos)
            n_elems = _parse_int_strict(count_b.decode("ascii").strip(), "Gmsh2 element count")
            if n_elems < 1:
                raise ValueError(f"Gmsh mesh must contain at least 1 element, got {n_elems}.")

            etags_list: list[int] = []
            econn_list: list[list[int]] = []

            if file_format == "ascii":
                for idx in range(n_elems):
                    row_b, pos = _read_line_bytes(raw, pos)
                    parts = row_b.decode("ascii").split()
                    if len(parts) < 3:
                        raise ValueError(
                            f"Malformed Gmsh2 element line {idx}: fewer than 3 tokens."
                        )
                    etag = _parse_int_strict(parts[0], "element tag")
                    etype = _parse_int_strict(parts[1], "element type")
                    n_tags = _parse_int_strict(parts[2], "element tag count")
                    if etag <= 0:
                        raise ValueError(f"Gmsh element tag must be positive, got {etag}.")
                    if n_tags < 0:
                        raise ValueError(f"Negative element tag count {n_tags} at element {etag}.")
                    if etype != GMSH_TET4_ELEMENT_TYPE:
                        raise ValueError(
                            f"Unsupported Gmsh element type {etype} (element {etag}); "
                            "only 4-node linear tetrahedra (type 4) are supported."
                        )
                    expected_tokens = 3 + n_tags + 4
                    if len(parts) != expected_tokens:
                        raise ValueError(
                            f"Malformed tetrahedral element {etag}: expected {expected_tokens} tokens, got {len(parts)}."
                        )
                    conn = [_parse_int_strict(t, f"element {etag} node") for t in parts[3 + n_tags :]]
                    etags_list.append(etag)
                    econn_list.append(conn)
            else:
                elems_read = 0
                while elems_read < n_elems:
                    if pos + 12 > len(raw):
                        raise ValueError("Truncated binary $Elements block header in Gmsh 2.x file.")
                    etype, n_follow, n_tags = struct.unpack(f"{endian}iii", raw[pos : pos + 12])
                    pos += 12
                    if n_follow <= 0 or n_tags < 0:
                        raise ValueError(
                            f"Invalid binary $Elements header (type={etype}, count={n_follow}, n_tags={n_tags})."
                        )
                    if etype != GMSH_TET4_ELEMENT_TYPE:
                        raise ValueError(
                            f"Unsupported Gmsh element type {etype} in binary mesh; "
                            "only 4-node linear tetrahedra (type 4) are supported."
                        )
                    if elems_read + n_follow > n_elems:
                        raise ValueError("Binary $Elements block exceeds declared element count.")
                    rec_ints = 1 + n_tags + 4
                    rec_bytes = n_follow * rec_ints * 4
                    if pos + rec_bytes > len(raw):
                        raise ValueError("Truncated binary $Elements payload in Gmsh 2.x file.")
                    block = np.frombuffer(raw, dtype=f"{endian}i4", count=n_follow * rec_ints, offset=pos)
                    pos += rec_bytes
                    block = block.reshape(n_follow, rec_ints).astype(np.int64)
                    if np.any(block[:, 0] <= 0):
                        raise ValueError("Binary Gmsh2 element tags must be positive.")
                    etags_list.extend(block[:, 0].tolist())
                    econn_list.extend(block[:, 1 + n_tags :].tolist())
                    elems_read += n_follow
                pos = _consume_newline(raw, pos)

            elem_tags = np.asarray(etags_list, dtype=np.int64)
            elem_conn = np.asarray(econn_list, dtype=np.int64)

            end_b, pos = _read_line_bytes(raw, pos)
            if end_b.decode("ascii").strip() != "$EndElements":
                raise ValueError(f"Expected $EndElements, got {end_b!r}.")

        elif marker == "$NodeData":
            n_str_b, pos = _read_line_bytes(raw, pos)
            n_str = _parse_int_strict(n_str_b.decode("ascii").strip(), "NodeData string tag count")
            str_tags: list[str] = []
            for _ in range(n_str):
                s_b, pos = _read_line_bytes(raw, pos)
                str_tags.append(s_b.decode("ascii").strip().strip('"'))
            n_real_b, pos = _read_line_bytes(raw, pos)
            n_real = _parse_int_strict(n_real_b.decode("ascii").strip(), "NodeData real tag count")
            for _ in range(n_real):
                _, pos = _read_line_bytes(raw, pos)
            n_int_b, pos = _read_line_bytes(raw, pos)
            n_int = _parse_int_strict(n_int_b.decode("ascii").strip(), "NodeData int tag count")
            int_tags: list[int] = []
            for _ in range(n_int):
                iv_b, pos = _read_line_bytes(raw, pos)
                int_tags.append(_parse_int_strict(iv_b.decode("ascii").strip(), "NodeData int tag"))
            if len(int_tags) < 3:
                raise ValueError("Malformed $NodeData section: fewer than 3 integer tags.")
            n_comp = int_tags[1]
            n_entries = int_tags[2]
            if n_comp < 1 or n_entries < 0:
                raise ValueError(f"Invalid $NodeData dimensions (n_comp={n_comp}, n_entries={n_entries}).")

            capture_bnd = bool(str_tags and str_tags[0] == "is_boundary_node" and n_comp == 1)
            bnd_map: dict[int, bool] = {}

            if file_format == "ascii":
                for _ in range(n_entries):
                    row_b, pos = _read_line_bytes(raw, pos)
                    parts = row_b.decode("ascii").split()
                    if len(parts) != 1 + n_comp:
                        raise ValueError("Malformed ASCII $NodeData entry.")
                    if capture_bnd:
                        nid = _parse_int_strict(parts[0], "NodeData node tag")
                        bnd_map[nid] = bool(int(round(_parse_float_strict(parts[1], "is_boundary_node"))))
            else:
                rec_size = 4 + 8 * n_comp
                n_bytes = n_entries * rec_size
                if pos + n_bytes > len(raw):
                    raise ValueError("Truncated binary $NodeData payload in Gmsh 2.x file.")
                if capture_bnd:
                    dt = np.dtype([("tag", f"{endian}i4"), ("val", f"{endian}f8")])
                    recs = np.frombuffer(raw, dtype=dt, count=n_entries, offset=pos)
                    for tag_val, flag_val in zip(recs["tag"].tolist(), recs["val"].tolist()):
                        bnd_map[int(tag_val)] = bool(int(round(float(flag_val))))
                pos += n_bytes
                pos = _consume_newline(raw, pos)

            end_b, pos = _read_line_bytes(raw, pos)
            if end_b.decode("ascii").strip() != "$EndNodeData":
                raise ValueError(f"Expected $EndNodeData, got {end_b!r}.")

            if capture_bnd and node_tags is not None and len(bnd_map) == len(node_tags):
                is_boundary_node = np.array([bnd_map[int(t)] for t in node_tags], dtype=bool)

        elif marker == "$PhysicalNames":
            end_marker = "$EndPhysicalNames"
            n_b, pos = _read_line_bytes(raw, pos)
            n_names = _parse_int_strict(n_b.decode("ascii").strip(), "PhysicalNames count")
            if n_names < 0:
                raise ValueError("Negative PhysicalNames count.")
            for _ in range(n_names):
                _, pos = _read_line_bytes(raw, pos)
            end_b, pos = _read_line_bytes(raw, pos)
            if end_b.decode("ascii").strip() != end_marker:
                raise ValueError(f"Expected {end_marker}, got {end_b!r}.")

        else:
            raise ValueError(f"Unsupported or unexpected Gmsh 2.x section: {marker!r}.")

    if node_tags is None or node_coords is None:
        raise ValueError("Incomplete Gmsh mesh: missing $Nodes section.")
    if elem_tags is None or elem_conn is None:
        raise ValueError("Incomplete Gmsh mesh: missing $Elements section.")
    return node_tags, node_coords, elem_tags, elem_conn, is_boundary_node


def _parse_gmsh4_ascii_sections(
    raw: bytes,
    pos: int,
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], NDArray[np.bool_] | None]:
    """Parse ASCII Gmsh 4.x (4.1 format) sections after ``$EndMeshFormat``."""
    node_tags: NDArray[np.int64] | None = None
    node_coords: NDArray[np.float64] | None = None
    elem_tags: NDArray[np.int64] | None = None
    elem_conn: NDArray[np.int64] | None = None
    is_boundary_node: NDArray[np.bool_] | None = None
    seen_sections: set[str] = set()

    while pos < len(raw):
        line_b, pos = _read_line_bytes(raw, pos)
        marker = line_b.decode("ascii", errors="strict").strip()
        if not marker:
            continue
        if not marker.startswith("$"):
            raise ValueError(f"Expected Gmsh section header starting with '$', got {marker!r}.")

        if marker == "$Entities":
            found_end = False
            while pos < len(raw):
                ln_b, pos = _read_line_bytes(raw, pos)
                if ln_b.decode("ascii").strip() == "$EndEntities":
                    found_end = True
                    break
            if not found_end:
                raise ValueError("Unterminated $Entities section in Gmsh 4.x file.")

        elif marker == "$PhysicalNames":
            n_b, pos = _read_line_bytes(raw, pos)
            n_names = _parse_int_strict(n_b.decode("ascii").strip(), "PhysicalNames count")
            if n_names < 0:
                raise ValueError("Negative PhysicalNames count.")
            for _ in range(n_names):
                _, pos = _read_line_bytes(raw, pos)
            end_b, pos = _read_line_bytes(raw, pos)
            if end_b.decode("ascii").strip() != "$EndPhysicalNames":
                raise ValueError(f"Expected $EndPhysicalNames, got {end_b!r}.")

        elif marker == "$Nodes":
            if "$Nodes" in seen_sections:
                raise ValueError("Duplicate $Nodes section in Gmsh 4.x file.")
            seen_sections.add("$Nodes")
            hdr_b, pos = _read_line_bytes(raw, pos)
            hdr = hdr_b.decode("ascii").split()
            if len(hdr) != 4:
                raise ValueError(
                    f"Malformed Gmsh 4.x $Nodes header: expected 4 integers, got {len(hdr)}."
                )
            n_blocks = _parse_int_strict(hdr[0], "Gmsh4 node entity block count")
            n_nodes = _parse_int_strict(hdr[1], "Gmsh4 node count")
            min_tag = _parse_int_strict(hdr[2], "Gmsh4 minNodeTag")
            max_tag = _parse_int_strict(hdr[3], "Gmsh4 maxNodeTag")
            if n_blocks < 1 or n_nodes < 4 or min_tag <= 0 or max_tag < min_tag:
                raise ValueError("Invalid Gmsh 4.x $Nodes header values.")

            tags_list: list[int] = []
            coords_list: list[list[float]] = []
            for b_idx in range(n_blocks):
                bh_b, pos = _read_line_bytes(raw, pos)
                bh = bh_b.decode("ascii").split()
                if len(bh) != 4:
                    raise ValueError(f"Malformed Gmsh 4.x node block header {b_idx}.")
                parametric = _parse_int_strict(bh[2], "Gmsh4 node block parametric flag")
                n_in_block = _parse_int_strict(bh[3], "Gmsh4 nodes in block")
                if parametric != 0:
                    raise ValueError("Parametric Gmsh 4.x nodes are not supported.")
                if n_in_block < 0:
                    raise ValueError(f"Negative node count in Gmsh 4.x block {b_idx}.")
                block_tags: list[int] = []
                for _ in range(n_in_block):
                    tb, pos = _read_line_bytes(raw, pos)
                    t = _parse_int_strict(tb.decode("ascii").strip(), "Gmsh4 node tag")
                    if t < min_tag or t > max_tag:
                        raise ValueError(f"Gmsh 4.x node tag {t} outside [{min_tag}, {max_tag}].")
                    block_tags.append(t)
                for _ in range(n_in_block):
                    cb, pos = _read_line_bytes(raw, pos)
                    cparts = cb.decode("ascii").split()
                    if len(cparts) != 3:
                        raise ValueError(f"Malformed Gmsh 4.x coordinate line in block {b_idx}.")
                    coords_list.append(
                        [
                            _parse_float_strict(cparts[0], "node x"),
                            _parse_float_strict(cparts[1], "node y"),
                            _parse_float_strict(cparts[2], "node z"),
                        ]
                    )
                tags_list.extend(block_tags)

            if len(tags_list) != n_nodes:
                raise ValueError(
                    f"Gmsh 4.x $Nodes count mismatch: header declared {n_nodes}, read {len(tags_list)}."
                )
            end_b, pos = _read_line_bytes(raw, pos)
            if end_b.decode("ascii").strip() != "$EndNodes":
                raise ValueError(f"Expected $EndNodes, got {end_b!r}.")
            node_tags = np.asarray(tags_list, dtype=np.int64)
            node_coords = np.asarray(coords_list, dtype=np.float64)

        elif marker == "$Elements":
            if "$Elements" in seen_sections:
                raise ValueError("Duplicate $Elements section in Gmsh 4.x file.")
            seen_sections.add("$Elements")
            hdr_b, pos = _read_line_bytes(raw, pos)
            hdr = hdr_b.decode("ascii").split()
            if len(hdr) != 4:
                raise ValueError(
                    f"Malformed Gmsh 4.x $Elements header: expected 4 integers, got {len(hdr)}."
                )
            n_blocks = _parse_int_strict(hdr[0], "Gmsh4 element block count")
            n_elems = _parse_int_strict(hdr[1], "Gmsh4 element count")
            min_etag = _parse_int_strict(hdr[2], "Gmsh4 minElementTag")
            max_etag = _parse_int_strict(hdr[3], "Gmsh4 maxElementTag")
            if n_blocks < 1 or n_elems < 1 or min_etag <= 0 or max_etag < min_etag:
                raise ValueError("Invalid Gmsh 4.x $Elements header values.")

            etags_list: list[int] = []
            econn_list: list[list[int]] = []
            for b_idx in range(n_blocks):
                bh_b, pos = _read_line_bytes(raw, pos)
                bh = bh_b.decode("ascii").split()
                if len(bh) != 4:
                    raise ValueError(f"Malformed Gmsh 4.x element block header {b_idx}.")
                etype = _parse_int_strict(bh[2], "Gmsh4 element type")
                n_in_block = _parse_int_strict(bh[3], "Gmsh4 elements in block")
                if n_in_block < 0:
                    raise ValueError(f"Negative element count in Gmsh 4.x block {b_idx}.")
                if etype != GMSH_TET4_ELEMENT_TYPE:
                    raise ValueError(
                        f"Unsupported Gmsh 4.x element type {etype} in block {b_idx}; "
                        "only 4-node linear tetrahedra (type 4) are supported."
                    )
                for _ in range(n_in_block):
                    eb, pos = _read_line_bytes(raw, pos)
                    eparts = eb.decode("ascii").split()
                    if len(eparts) != 5:
                        raise ValueError(
                            f"Malformed Gmsh 4.x tetrahedral element line: expected 5 tokens, got {len(eparts)}."
                        )
                    etag = _parse_int_strict(eparts[0], "Gmsh4 element tag")
                    if etag < min_etag or etag > max_etag:
                        raise ValueError(
                            f"Gmsh 4.x element tag {etag} outside [{min_etag}, {max_etag}]."
                        )
                    etags_list.append(etag)
                    econn_list.append(
                        [_parse_int_strict(tok, f"element {etag} node") for tok in eparts[1:]]
                    )

            if len(etags_list) != n_elems:
                raise ValueError(
                    f"Gmsh 4.x $Elements count mismatch: header declared {n_elems}, read {len(etags_list)}."
                )
            end_b, pos = _read_line_bytes(raw, pos)
            if end_b.decode("ascii").strip() != "$EndElements":
                raise ValueError(f"Expected $EndElements, got {end_b!r}.")
            elem_tags = np.asarray(etags_list, dtype=np.int64)
            elem_conn = np.asarray(econn_list, dtype=np.int64)

        elif marker == "$NodeData":
            # Reuse ASCII NodeData handling by matching tags explicitly.
            n_str_b, pos = _read_line_bytes(raw, pos)
            n_str = _parse_int_strict(n_str_b.decode("ascii").strip(), "NodeData string tag count")
            str_tags = []
            for _ in range(n_str):
                s_b, pos = _read_line_bytes(raw, pos)
                str_tags.append(s_b.decode("ascii").strip().strip('"'))
            n_real_b, pos = _read_line_bytes(raw, pos)
            n_real = _parse_int_strict(n_real_b.decode("ascii").strip(), "NodeData real tag count")
            for _ in range(n_real):
                _, pos = _read_line_bytes(raw, pos)
            n_int_b, pos = _read_line_bytes(raw, pos)
            n_int = _parse_int_strict(n_int_b.decode("ascii").strip(), "NodeData int tag count")
            int_tags = []
            for _ in range(n_int):
                iv_b, pos = _read_line_bytes(raw, pos)
                int_tags.append(_parse_int_strict(iv_b.decode("ascii").strip(), "NodeData int tag"))
            if len(int_tags) < 3:
                raise ValueError("Malformed $NodeData section in Gmsh 4.x file.")
            n_comp, n_entries = int_tags[1], int_tags[2]
            capture_bnd = bool(str_tags and str_tags[0] == "is_boundary_node" and n_comp == 1)
            bnd_map: dict[int, bool] = {}
            for _ in range(n_entries):
                row_b, pos = _read_line_bytes(raw, pos)
                parts = row_b.decode("ascii").split()
                if len(parts) != 1 + n_comp:
                    raise ValueError("Malformed ASCII $NodeData entry in Gmsh 4.x file.")
                if capture_bnd:
                    nid = _parse_int_strict(parts[0], "NodeData node tag")
                    bnd_map[nid] = bool(int(round(_parse_float_strict(parts[1], "is_boundary_node"))))
            end_b, pos = _read_line_bytes(raw, pos)
            if end_b.decode("ascii").strip() != "$EndNodeData":
                raise ValueError(f"Expected $EndNodeData, got {end_b!r}.")
            if capture_bnd and node_tags is not None and len(bnd_map) == len(node_tags):
                is_boundary_node = np.array([bnd_map[int(t)] for t in node_tags], dtype=bool)

        else:
            raise ValueError(f"Unsupported or unexpected Gmsh 4.x section: {marker!r}.")

    if node_tags is None or node_coords is None:
        raise ValueError("Incomplete Gmsh 4.x mesh: missing $Nodes section.")
    if elem_tags is None or elem_conn is None:
        raise ValueError("Incomplete Gmsh 4.x mesh: missing $Elements section.")
    return node_tags, node_coords, elem_tags, elem_conn, is_boundary_node


def parse_gmsh_bytes(
    raw: bytes,
    *,
    source_unit: str = "m",
    allow_binary_v2: bool = True,
    min_volume_m3: float = 1e-18,
    reject_negative_volume: bool = True,
    reject_degenerate: bool = True,
    reject_orphan_nodes: bool = True,
    check_boundary_topology: bool = True,
    source_path: str | None = None,
) -> GmshTetrahedralMesh:
    """Parse and strictly validate raw Gmsh ``.msh`` bytes into SI metres."""
    if source_unit not in UNIT_SCALES_TO_METRES:
        raise ValueError(
            f"Unsupported coordinate unit {source_unit!r}; supported units: {sorted(UNIT_SCALES_TO_METRES)}."
        )
    unit_scale = UNIT_SCALES_TO_METRES[source_unit]

    pos = 0
    while pos < len(raw):
        hdr_b, pos = _read_line_bytes(raw, pos)
        header = hdr_b.decode("ascii", errors="strict").strip()
        if header:
            break
    else:
        raise ValueError("Gmsh mesh input is empty.")

    if header != "$MeshFormat":
        raise ValueError(f"Expected $MeshFormat header, got {header!r}.")

    fmt_b, pos = _read_line_bytes(raw, pos)
    fmt_parts = fmt_b.decode("ascii", errors="strict").split()
    if len(fmt_parts) != 3:
        raise ValueError(f"Malformed $MeshFormat line: {fmt_b!r}.")
    version_str = fmt_parts[0]
    try:
        version_float = float(version_str)
    except ValueError as exc:
        raise ValueError(f"Malformed Gmsh version string: {version_str!r}.") from exc
    file_type = _parse_int_strict(fmt_parts[1], "Gmsh file-type")
    data_size = _parse_int_strict(fmt_parts[2], "Gmsh data-size")

    if data_size != 8:
        raise ValueError(f"Unsupported Gmsh data-size {data_size}; only 8-byte IEEE 754 doubles are supported.")
    if file_type not in (0, 1):
        raise ValueError(f"Unsupported Gmsh file-type {file_type}; expected 0 (ASCII) or 1 (binary).")

    file_format: Literal["ascii", "binary"] = "ascii" if file_type == 0 else "binary"
    endian = "<"

    if file_format == "binary":
        if pos + 4 > len(raw):
            raise ValueError("Truncated binary endianness marker in $MeshFormat.")
        one_le = struct.unpack("<i", raw[pos : pos + 4])[0]
        one_be = struct.unpack(">i", raw[pos : pos + 4])[0]
        if one_le == 1:
            endian = "<"
        elif one_be == 1:
            endian = ">"
        else:
            raise ValueError("Invalid binary endianness marker in Gmsh $MeshFormat.")
        pos += 4
        pos = _consume_newline(raw, pos)

    end_fmt_b, pos = _read_line_bytes(raw, pos)
    if end_fmt_b.decode("ascii", errors="strict").strip() != "$EndMeshFormat":
        raise ValueError(f"Expected $EndMeshFormat, got {end_fmt_b!r}.")

    major = int(version_float)
    if major == 2:
        if file_format == "binary" and not allow_binary_v2:
            raise ValueError(
                f"Binary Gmsh {version_str} mesh rejected because allow_binary_v2=False."
            )
        node_tags, node_coords, elem_tags, elem_conn, is_bnd = _parse_gmsh2_sections(
            raw, pos, endian, file_format
        )
    elif major == 4:
        if file_format == "binary":
            raise ValueError(
                f"Binary Gmsh {version_str} format is unsupported; supply ASCII Gmsh 4.x instead."
            )
        node_tags, node_coords, elem_tags, elem_conn, is_bnd = _parse_gmsh4_ascii_sections(
            raw, pos
        )
    else:
        raise ValueError(
            f"Unsupported Gmsh format version {version_str!r}; only versions 2.x and 4.x are supported."
        )

    # Validate tag uniqueness and build deterministic zero-based index map.
    if len(np.unique(node_tags)) != len(node_tags):
        raise ValueError("Duplicate node tags found in Gmsh mesh.")
    if len(np.unique(elem_tags)) != len(elem_tags):
        raise ValueError("Duplicate element tags found in Gmsh mesh.")

    tag_to_zero: dict[int, int] = {int(tag): idx for idx, tag in enumerate(node_tags.tolist())}
    zero_conn = np.empty_like(elem_conn, dtype=np.int64)
    for elem_idx, row in enumerate(elem_conn.tolist()):
        for local_idx, tag in enumerate(row):
            if tag not in tag_to_zero:
                raise ValueError(
                    f"Element tag {int(elem_tags[elem_idx])} references undefined node tag {tag}."
                )
            zero_conn[elem_idx, local_idx] = tag_to_zero[tag]

    nodes_m = np.asarray(node_coords, dtype=np.float64) * unit_scale
    report = validate_tetrahedral_mesh(
        nodes_m,
        zero_conn,
        min_volume_m3=min_volume_m3,
        check_boundary_topology=check_boundary_topology,
    )

    if report.invalid_index_element_count > 0 or report.duplicate_node_element_count > 0:
        raise ValueError("; ".join(report.errors))
    if reject_degenerate and report.degenerate_element_count > 0:
        raise ValueError("; ".join(report.errors))
    if reject_negative_volume and report.negative_volume_element_count > 0:
        raise ValueError("; ".join(report.errors))
    if reject_orphan_nodes and report.orphan_node_count > 0:
        raise ValueError("; ".join(report.errors))

    return GmshTetrahedralMesh(
        nodes_m=nodes_m,
        tetrahedra=zero_conn,
        node_tags=node_tags,
        element_tags=elem_tags,
        gmsh_version=version_str,
        file_format=file_format,
        source_unit=source_unit,
        unit_scale_to_m=float(unit_scale),
        source_path=source_path,
        is_boundary_node=is_bnd,
        validation=report,
    )


def read_gmsh_tetrahedral_mesh(
    path: str | Path,
    *,
    source_unit: str = "m",
    allow_binary_v2: bool = True,
    min_volume_m3: float = 1e-18,
    reject_negative_volume: bool = True,
    reject_degenerate: bool = True,
    reject_orphan_nodes: bool = True,
    check_boundary_topology: bool = True,
) -> GmshTetrahedralMesh:
    """Read and validate a Gmsh ``.msh`` 4-node tetrahedral mesh file into SI metres."""
    mesh_path = Path(path)
    if not mesh_path.is_file():
        raise FileNotFoundError(f"Gmsh mesh file not found: {mesh_path}")
    return parse_gmsh_bytes(
        mesh_path.read_bytes(),
        source_unit=source_unit,
        allow_binary_v2=allow_binary_v2,
        min_volume_m3=min_volume_m3,
        reject_negative_volume=reject_negative_volume,
        reject_degenerate=reject_degenerate,
        reject_orphan_nodes=reject_orphan_nodes,
        check_boundary_topology=check_boundary_topology,
        source_path=str(mesh_path),
    )


def load_stage4_blade_mesh(
    blade_row: str,
    *,
    meshes_dir: str | Path | None = None,
    allow_binary_v2: bool = True,
) -> GmshTetrahedralMesh:
    """Load one of the four existing Stage 4 conformal blade meshes in SI metres."""
    if blade_row not in STAGE4_BLADE_ROWS:
        raise ValueError(
            f"Unknown blade row {blade_row!r}; expected one of {STAGE4_BLADE_ROWS}."
        )
    if meshes_dir is None:
        repo_root = Path(__file__).resolve().parents[3]
        target_dir = repo_root / "results" / "stage4_solid_thermal" / "meshes_conformal"
    else:
        target_dir = Path(meshes_dir)
    mesh_path = target_dir / f"{blade_row}_conformal.msh"
    return read_gmsh_tetrahedral_mesh(
        mesh_path,
        source_unit="m",
        allow_binary_v2=allow_binary_v2,
    )
