"""CFD surface dataset loader and Phase 7 spatial split builders matching the notebook."""

import json
import struct
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROW_LABELS = {0: "Stator_1", 1: "Rotor_1", 2: "Stator_2", 3: "Rotor_2"}
ROW_ORDER = ["Stator_1", "Rotor_1", "Stator_2", "Rotor_2"]


def _read_tecplot_string(buf: bytes, offset: int) -> tuple[str, int]:
    chars = []
    while offset + 4 <= len(buf):
        val = struct.unpack_from("<i", buf, offset)[0]
        offset += 4
        if val == 0:
            break
        chars.append(chr(val))
    return "".join(chars), offset


def parse_tecplot_surfdata(buf: bytes, zone_filter: Optional[str] = "Airfoil SurfData") -> pd.DataFrame:
    """Parse a Tecplot #!TDV112 binary SURFDATA.plt buffer into a DataFrame."""
    if buf[:8] != b"#!TDV112":
        raise ValueError(f"Unsupported Tecplot magic: {buf[:8]!r}")
    offset = 16
    _, offset = _read_tecplot_string(buf, offset)
    nvars = struct.unpack_from("<i", buf, offset)[0]
    offset += 4
    var_names = []
    for _ in range(nvars):
        vname, offset = _read_tecplot_string(buf, offset)
        var_names.append(vname)

    zones_meta = []
    while offset + 4 <= len(buf):
        marker = struct.unpack_from("<f", buf, offset)[0]
        offset += 4
        if marker == 299.0:
            zname, offset = _read_tecplot_string(buf, offset)
            offset += 8
            sol_time = struct.unpack_from("<d", buf, offset)[0]
            offset += 8
            _, ztype, dpack, vloc, _ = struct.unpack_from("<iiiii", buf, offset)
            offset += 20
            if vloc == 1:
                offset += 4 * nvars
            if ztype == 0:
                imax, jmax, kmax = struct.unpack_from("<iii", buf, offset)
                offset += 12
                npts, nelems = imax * jmax * kmax, 0
            else:
                npts, nelems, _, _, _ = struct.unpack_from("<iiiii", buf, offset)
                offset += 20
            aux = struct.unpack_from("<i", buf, offset)[0]
            offset += 4
            while aux == 1:
                _, offset = _read_tecplot_string(buf, offset)
                offset += 4
                _, offset = _read_tecplot_string(buf, offset)
                aux = struct.unpack_from("<i", buf, offset)[0]
                offset += 4
            zones_meta.append((zname, ztype, dpack, npts, nelems, sol_time))
        elif marker == 357.0:
            break
        else:
            raise ValueError(f"Unexpected marker {marker}")

    frames = []
    for zname, ztype, dpack, npts, nelems, sol_time in zones_meta:
        marker = struct.unpack_from("<f", buf, offset)[0]
        offset += 4
        if marker != 299.0:
            raise ValueError(f"Expected data marker 299.0, got {marker}")
        dtypes = struct.unpack_from(f"<{nvars}i", buf, offset)
        offset += 4 * nvars
        if struct.unpack_from("<i", buf, offset)[0]:
            offset += 4 * nvars
        offset += 4
        if struct.unpack_from("<i", buf, offset)[0]:
            offset += 4 * nvars
        offset += 8 + 16 * nvars

        arr = np.empty((npts, nvars), dtype=np.float32)
        for v in range(nvars):
            if dtypes[v] == 1:
                arr[:, v] = np.frombuffer(buf, dtype="<f4", count=npts, offset=offset)
                offset += 4 * npts
            elif dtypes[v] == 2:
                arr[:, v] = np.frombuffer(buf, dtype="<f8", count=npts, offset=offset).astype(np.float32)
                offset += 8 * npts
        if ztype == 3:
            offset += 4 * 4 * nelems
        if zone_filter is None or zname == zone_filter:
            df_z = pd.DataFrame(arr, columns=var_names)
            df_z["zone_name"] = zname
            df_z["sol_time"] = sol_time
            frames.append(df_z)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=var_names)


def load_clean_surface_df(processed_csv: Path, data_archive: Path) -> pd.DataFrame:
    """Load cleaned surface dataset from CSV or directly from EEE-HPT-2_Stage.zip."""
    if processed_csv.exists():
        return pd.read_csv(processed_csv)
    if not data_archive.exists():
        raise FileNotFoundError(f"Neither {processed_csv} nor {data_archive} exists.")

    dfs = []
    with zipfile.ZipFile(data_archive, "r") as zf:
        for row_id, row_name in ROW_LABELS.items():
            member = f"ads_results/EEE-HPT-{row_id}-SURFDATA.plt"
            df_row = parse_tecplot_surfdata(zf.read(member), zone_filter="Airfoil SurfData")
            df_row["blade_row_id"] = row_id
            df_row["blade_row"] = row_name
            dfs.append(df_row)
    raw = pd.concat(dfs, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    clean = raw.dropna(subset=["X", "Y", "Z", "StaticTemperature[K]", "HeatFlux[Kcal/M^2/H]"])
    clean = clean.drop_duplicates(subset=["blade_row_id", "X", "Y", "Z"]).reset_index(drop=True)
    clean["x_m"] = clean["X"].astype(np.float64) * 1e-3
    clean["y_m"] = clean["Y"].astype(np.float64) * 1e-3
    clean["z_m"] = clean["Z"].astype(np.float64) * 1e-3
    clean["t_s"] = clean["sol_time"].astype(np.float64)
    clean["T_K"] = clean["StaticTemperature[K]"].astype(np.float64)
    clean["q_flux_W_m2"] = clean["HeatFlux[Kcal/M^2/H]"].astype(np.float64) * 1.163
    clean["P_Pa"] = clean["StaticPressure[kPa]"].astype(np.float64) * 1e3
    return clean


def build_buffered_spatial_block_split(
    df_all: pd.DataFrame,
    block_idx_test: int = 4,
    block_idx_val: int = 1,
    n_z_blocks: int = 10,
    buffer_mm: float = 4.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Exact Phase 7 Benchmark A split."""
    tr_parts, va_parts, te_parts = [], [], []
    for rname in ROW_ORDER:
        sub = df_all[df_all["blade_row"] == rname].copy().reset_index(drop=True)
        z_bins = pd.qcut(sub["z_m"], q=n_z_blocks, labels=False, duplicates="drop")
        te_mask = (z_bins == block_idx_test).values
        va_mask_raw = (z_bins == block_idx_val).values
        xyz_mm = sub[["x_m", "y_m", "z_m"]].values * 1e3
        d_to_te, _ = cKDTree(xyz_mm[te_mask]).query(xyz_mm, k=1)
        va_mask = va_mask_raw & (d_to_te >= buffer_mm)
        d_to_va, _ = cKDTree(xyz_mm[va_mask]).query(xyz_mm, k=1)
        tr_mask = (~te_mask) & (~va_mask_raw) & (d_to_te >= buffer_mm) & (d_to_va >= buffer_mm)
        tr_parts.append(sub[tr_mask])
        va_parts.append(sub[va_mask])
        te_parts.append(sub[te_mask])
    return (
        pd.concat(tr_parts, ignore_index=True),
        pd.concat(va_parts, ignore_index=True),
        pd.concat(te_parts, ignore_index=True),
    )


def build_buffered_axial_extrap_split(
    df_all: pd.DataFrame, buffer_mm: float = 3.5
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Exact Phase 7 Benchmark B split."""
    tr_parts, va_parts, te_parts = [], [], []
    for rname in ROW_ORDER:
        sub = df_all[df_all["blade_row"] == rname].copy().reset_index(drop=True)
        x_q60 = sub["x_m"].quantile(0.60)
        te_mask = (sub["x_m"] >= sub["x_m"].quantile(0.82)).values
        xyz_mm = sub[["x_m", "y_m", "z_m"]].values * 1e3
        d_to_te, _ = cKDTree(xyz_mm[te_mask]).query(xyz_mm, k=1)
        va_mask = (sub["x_m"].values > x_q60) & (~te_mask) & (d_to_te >= buffer_mm)
        d_to_va, _ = cKDTree(xyz_mm[va_mask]).query(xyz_mm, k=1)
        tr_mask = (sub["x_m"].values <= x_q60) & (d_to_va >= buffer_mm) & (d_to_te >= buffer_mm)
        tr_parts.append(sub[tr_mask])
        va_parts.append(sub[va_mask])
        te_parts.append(sub[te_mask])
    return (
        pd.concat(tr_parts, ignore_index=True),
        pd.concat(va_parts, ignore_index=True),
        pd.concat(te_parts, ignore_index=True),
    )


def parse_tecplot_surfdata_mesh(buf: bytes) -> dict:
    """Parse Airfoil SurfData zone with full FEQUADRILATERAL connectivity."""
    if buf[:8] != b"#!TDV112":
        raise ValueError(f"Unsupported Tecplot magic: {buf[:8]!r}")
    offset = 16
    _, offset = _read_tecplot_string(buf, offset)
    nvars = struct.unpack_from("<i", buf, offset)[0]
    offset += 4
    var_names = []
    for _ in range(nvars):
        vname, offset = _read_tecplot_string(buf, offset)
        var_names.append(vname)

    zones_meta = []
    while offset + 4 <= len(buf):
        marker = struct.unpack_from("<f", buf, offset)[0]
        offset += 4
        if marker == 299.0:
            zname, offset = _read_tecplot_string(buf, offset)
            offset += 8
            sol_time = struct.unpack_from("<d", buf, offset)[0]
            offset += 8
            _, ztype, dpack, vloc, _ = struct.unpack_from("<iiiii", buf, offset)
            offset += 20
            if vloc == 1:
                offset += 4 * nvars
            npts, nelems, _, _, _ = struct.unpack_from("<iiiii", buf, offset)
            offset += 20
            aux = struct.unpack_from("<i", buf, offset)[0]
            offset += 4
            while aux == 1:
                _, offset = _read_tecplot_string(buf, offset)
                offset += 4
                _, offset = _read_tecplot_string(buf, offset)
                aux = struct.unpack_from("<i", buf, offset)[0]
                offset += 4
            zones_meta.append((zname, ztype, dpack, npts, nelems, sol_time))
        elif marker == 357.0:
            break
        else:
            raise ValueError(f"Unexpected marker {marker}")

    # Zone 0 is Airfoil SurfData
    zname, ztype, dpack, npts, nelems, _ = zones_meta[0]
    marker = struct.unpack_from("<f", buf, offset)[0]
    offset += 4
    if marker != 299.0:
        raise ValueError(f"Expected data marker 299.0, got {marker}")
    dtypes = struct.unpack_from(f"<{nvars}i", buf, offset)
    offset += 4 * nvars
    if struct.unpack_from("<i", buf, offset)[0]:
        offset += 4 * nvars
    offset += 4
    if struct.unpack_from("<i", buf, offset)[0]:
        offset += 4 * nvars
    offset += 8 + 16 * nvars

    arr = np.empty((npts, nvars), dtype=np.float32)
    for v in range(nvars):
        if dtypes[v] == 1:
            arr[:, v] = np.frombuffer(buf, dtype="<f4", count=npts, offset=offset)
            offset += 4 * npts
        elif dtypes[v] == 2:
            arr[:, v] = np.frombuffer(buf, dtype="<f8", count=npts, offset=offset).astype(np.float32)
            offset += 8 * npts
    quads = np.frombuffer(buf, dtype="<i4", count=nelems * 4, offset=offset).reshape(nelems, 4)

    return {
        "zone_name": zname,
        "vars": var_names,
        "data": arr,
        "quads": quads,
    }


def load_full_turbine_assembly(data_archive: Path) -> dict:
    """
    Build the complete NASA EEE 2-Stage HPT assembly payload from EEE-HPT-2_Stage.zip:
    - Real hub.csv and shroud.csv annular endwall profiles (inches -> mm)
    - Real blade counts and RPMs from blade0.agf..blade3.agf
    - Real aerodynamic blade surface meshes from SURFDATA.plt (subsampled cleanly for 60 FPS instancing)
    - Preserves original full-resolution CFD temperature range metadata per row
    """
    if not data_archive.exists():
        raise FileNotFoundError(f"Archive not found: {data_archive}")

    with zipfile.ZipFile(data_archive, "r") as zf:
        hub_in = np.loadtxt(zf.open("ads_results/hub.csv"), delimiter=",")
        shroud_in = np.loadtxt(zf.open("ads_results/shroud.csv"), delimiter=",")
        hub_mm = hub_in[:, :2] * 25.4
        shroud_mm = shroud_in[:, :2] * 25.4

        # Downsample profiles smoothly for lightweight LatheGeometry
        hub_idx = np.linspace(0, len(hub_mm) - 1, 60, dtype=int)
        shroud_idx = np.linspace(0, len(shroud_mm) - 1, 60, dtype=int)
        hub_curve = [[round(float(x), 3), round(float(r), 3)] for x, r in hub_mm[hub_idx]]
        shroud_curve = [[round(float(x), 3), round(float(r), 3)] for x, r in shroud_mm[shroud_idx]]

        x_min_all = float(min(hub_mm[:, 0].min(), shroud_mm[:, 0].min()))
        x_max_all = float(max(hub_mm[:, 0].max(), shroud_mm[:, 0].max()))
        x_origin_mm = 0.5 * (x_min_all + x_max_all)

        global_t_min = float("inf")
        global_t_max = float("-inf")
        rows_out = {}

        for row_id, row_name in ROW_LABELS.items():
            agf_lines = zf.read(f"ads_results/blade{row_id}.agf").decode("utf-8", errors="replace").splitlines()
            blade_count = int(agf_lines[3].split()[0])
            rpm = float(agf_lines[7].split()[0])

            mesh = parse_tecplot_surfdata_mesh(zf.read(f"ads_results/EEE-HPT-{row_id}-SURFDATA.plt"))
            arr = mesh["data"]  # (5248, 18) -> 41 span x 128 wrap
            x_full = arr[:, 0].astype(np.float64)
            y_full = arr[:, 1].astype(np.float64)
            z_full = arr[:, 2].astype(np.float64)
            t_full = arr[:, 4].astype(np.float64)
            r_full = np.sqrt(y_full**2 + z_full**2)

            global_t_min = min(global_t_min, float(t_full.min()))
            global_t_max = max(global_t_max, float(t_full.max()))

            # Structured (41 span x 128 circumferential) -> subsample cleanly for crisp 60 FPS instancing
            n_span, n_wrap = 41, 128
            span_sel = np.linspace(0, n_span - 1, 17, dtype=int)
            wrap_sel = np.linspace(0, n_wrap - 1, 48, endpoint=False, dtype=int)
            ns, nw = len(span_sel), len(wrap_sel)

            xyz_grid = np.stack([x_full, y_full, z_full], axis=1).reshape(n_span, n_wrap, 3)
            t_grid = t_full.reshape(n_span, n_wrap)

            sub_xyz = xyz_grid[np.ix_(span_sel, wrap_sel)].reshape(-1, 3)
            sub_t = t_grid[np.ix_(span_sel, wrap_sel)].reshape(-1)

            # Build closed quad-wrap triangles + solid tip cap center vertex
            indices: list[int] = []
            for j in range(ns - 1):
                for i in range(nw):
                    i_next = (i + 1) % nw
                    a = j * nw + i
                    b = j * nw + i_next
                    c = (j + 1) * nw + i_next
                    d = (j + 1) * nw + i
                    indices.extend([a, b, c, a, c, d])

            # Ensure outward-pointing triangle winding relative to blade centroid
            center_pt = sub_xyz.mean(axis=0)
            tris_arr = np.array(indices, dtype=np.int32).reshape(-1, 3)
            v0 = sub_xyz[tris_arr[:, 0]]
            v1 = sub_xyz[tris_arr[:, 1]]
            v2 = sub_xyz[tris_arr[:, 2]]
            normals = np.cross(v1 - v0, v2 - v0)
            mids = (v0 + v1 + v2) / 3.0 - center_pt
            if np.mean(np.sum(normals * mids, axis=1)) < 0:
                indices = np.array([indices[k : k + 3][::-1] for k in range(0, len(indices), 3)], dtype=np.int32).ravel().tolist()

            # Add tip cap (j = ns - 1) and root cap (j = 0) to make blades visually solid
            tip_start = (ns - 1) * nw
            tip_center = sub_xyz[tip_start : tip_start + nw].mean(axis=0)
            tip_t = float(sub_t[tip_start : tip_start + nw].mean())
            tip_idx = len(sub_xyz)
            sub_xyz = np.vstack([sub_xyz, tip_center])
            sub_t = np.append(sub_t, tip_t)
            for i in range(nw):
                i_next = (i + 1) % nw
                indices.extend([tip_start + i, tip_start + i_next, tip_idx])

            root_center = sub_xyz[0:nw].mean(axis=0)
            root_t = float(sub_t[0:nw].mean())
            root_idx = len(sub_xyz)
            sub_xyz = np.vstack([sub_xyz, root_center])
            sub_t = np.append(sub_t, root_t)
            for i in range(nw):
                i_next = (i + 1) % nw
                indices.extend([i_next, i, root_idx])

            # Store positions in engine coordinates relative to x_origin_mm for precision in WebGL
            pos_flat = []
            for p in sub_xyz:
                pos_flat.extend([round(float(p[0] - x_origin_mm), 3), round(float(p[1]), 3), round(float(p[2]), 3)])

            rows_out[row_name] = {
                "row_id": row_id,
                "stage": 1 if row_id in (0, 1) else 2,
                "row_type": "Stator" if row_id in (0, 2) else "Rotor",
                "blade_count": blade_count,
                "rpm": rpm,
                "source_node_count": int(len(x_full)),
                "x_range_mm": [round(float(x_full.min()), 2), round(float(x_full.max()), 2)],
                "r_range_mm": [round(float(r_full.min()), 2), round(float(r_full.max()), 2)],
                "temp_range_K": [round(float(t_full.min()), 2), round(float(t_full.max()), 2)],
                "positions_mm": pos_flat,
                "indices": indices,
                "temps_K": [round(float(v), 2) for v in sub_t],
            }

    return {
        "source": "EEE-HPT-2_Stage.zip (SURFDATA.plt + blade0-3.agf + hub.csv + shroud.csv)",
        "units": {"coordinates": "mm (engine axial X, radial Z/Y around X-axis)", "temperature": "K"},
        "x_origin_mm": round(x_origin_mm, 3),
        "x_extent_mm": [round(x_min_all, 3), round(x_max_all, 3)],
        "global_temp_range_K": [round(global_t_min, 2), round(global_t_max, 2)],
        "hub_profile_mm": hub_curve,
        "shroud_profile_mm": shroud_curve,
        "replication_note": (
            "Each row contains 1 simulated NASA CFD source blade (instance 0). "
            "Remaining blades in the 360-degree ring are circumferential geometric replicas "
            "using NBLADE counts from blade*.agf; their colors mirror the source blade for "
            "visual continuity and are NOT independently simulated CFD predictions."
        ),
        "rows": rows_out,
    }


REQUIRED_ASSEMBLY_KEYS = {
    "x_origin_mm",
    "x_extent_mm",
    "global_temp_range_K",
    "hub_profile_mm",
    "shroud_profile_mm",
    "rows",
}


def _validate_assembly_payload(payload: object) -> dict:
    """Strictly verify required keys and all four blade rows in an assembly payload."""
    if not isinstance(payload, dict):
        raise ValueError("Assembly payload must be a JSON object.")
    missing = REQUIRED_ASSEMBLY_KEYS - set(payload.keys())
    if missing:
        raise ValueError(f"Assembly payload missing required keys: {sorted(missing)}")
    rows = payload["rows"]
    if not isinstance(rows, dict) or set(ROW_ORDER) - set(rows.keys()):
        raise ValueError(f"Assembly payload missing blade rows; expected {ROW_ORDER}.")
    for rname in ROW_ORDER:
        rdata = rows[rname]
        for k in ("blade_count", "rpm", "positions_mm", "indices", "temps_K"):
            if k not in rdata:
                raise ValueError(f"Assembly row '{rname}' missing key '{k}'.")
        if len(rdata["positions_mm"]) == 0 or len(rdata["positions_mm"]) % 3 != 0:
            raise ValueError(f"Assembly row '{rname}' has invalid positions_mm length.")
        n_verts = len(rdata["positions_mm"]) // 3
        if len(rdata["temps_K"]) != n_verts:
            raise ValueError(f"Assembly row '{rname}' temps_K length mismatch.")
    return payload


def load_turbine_assembly_with_fallback(
    data_archive: Path, cache_path: Optional[Path] = None
) -> dict:
    """
    Load the turbine assembly preferring a valid EEE-HPT-2_Stage.zip archive,
    and safely falling back to a validated LFS-free JSON cache when the ZIP
    is missing, an LFS pointer, or otherwise unreadable.
    """
    zip_error: str | None = None
    if data_archive.exists():
        try:
            payload = _validate_assembly_payload(load_full_turbine_assembly(data_archive))
            payload["assembly_source"] = "zip_archive"
            return payload
        except (zipfile.BadZipFile, KeyError, ValueError, OSError) as exc:
            zip_error = f"{type(exc).__name__}: {exc}"
    else:
        zip_error = f"Archive not found: {data_archive}"

    if cache_path is not None and cache_path.exists():
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            payload = _validate_assembly_payload(raw)
            payload["assembly_source"] = "json_cache"
            return payload
        except (json.JSONDecodeError, ValueError, OSError) as exc:
            raise RuntimeError(
                f"Failed to load assembly from ZIP ({zip_error}) "
                f"and cache {cache_path} is invalid ({type(exc).__name__}: {exc})."
            ) from exc

    raise FileNotFoundError(
        f"Failed to load assembly from ZIP ({zip_error}) "
        f"and no assembly cache found at {cache_path}."
    )
