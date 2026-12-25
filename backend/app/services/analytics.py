"""Genuine thermal analytics, hotspot region clustering, and full-resolution CFD lookup."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from app.services.cfd_loader import ROW_ORDER


def _cluster_hot_points(
    xyz_m: np.ndarray,
    temps_k: np.ndarray,
    orig_indices: np.ndarray,
    blade_row: str,
    threshold_k: float,
    cluster_radius_mm: float = 4.0,
) -> list[dict[str, Any]]:
    """Group nearby CFD nodes exceeding threshold_k into distinct hotspot regions via BFS over cKDTree."""
    hot_mask = temps_k >= threshold_k
    hot_local = np.nonzero(hot_mask)[0]
    if len(hot_local) == 0:
        return []

    hot_xyz_mm = xyz_m[hot_local] * 1e3
    tree = cKDTree(hot_xyz_mm)
    neighbors = tree.query_ball_point(hot_xyz_mm, r=cluster_radius_mm)

    visited = np.zeros(len(hot_local), dtype=bool)
    regions: list[dict[str, Any]] = []

    for start in range(len(hot_local)):
        if visited[start]:
            continue
        queue = [start]
        visited[start] = True
        component: list[int] = []
        while queue:
            cur = queue.pop()
            component.append(cur)
            for nb in neighbors[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    queue.append(nb)

        comp_idx = hot_local[component]
        comp_temps = temps_k[comp_idx]
        comp_xyz = xyz_m[comp_idx]
        peak_pos = int(np.argmax(comp_temps))
        peak_global = int(orig_indices[comp_idx[peak_pos]])
        centroid = comp_xyz.mean(axis=0)
        peak_xyz = comp_xyz[peak_pos]

        regions.append(
            {
                "blade_row": blade_row,
                "node_count": int(len(comp_idx)),
                "peak_node_index": peak_global,
                "peak_temp_K": round(float(comp_temps[peak_pos]), 3),
                "mean_temp_K": round(float(comp_temps.mean()), 3),
                "peak_x_m": round(float(peak_xyz[0]), 6),
                "peak_y_m": round(float(peak_xyz[1]), 6),
                "peak_z_m": round(float(peak_xyz[2]), 6),
                "centroid_x_m": round(float(centroid[0]), 6),
                "centroid_y_m": round(float(centroid[1]), 6),
                "centroid_z_m": round(float(centroid[2]), 6),
            }
        )

    regions.sort(key=lambda r: r["peak_temp_K"], reverse=True)
    for idx, reg in enumerate(regions, 1):
        reg["region_id"] = f"{blade_row}_HS{idx}"
    return regions


class ThermalAnalyticsEngine:
    """Computes real CFD surface statistics, clustered hotspots, and exact 41x128 node lookups."""

    def __init__(self, clean_df: pd.DataFrame):
        self.clean_df = clean_df
        self._row_data: dict[str, dict[str, Any]] = {}
        for rname in ROW_ORDER:
            sub = clean_df[clean_df["blade_row"] == rname].reset_index(drop=True)
            xyz_m = sub[["x_m", "y_m", "z_m"]].values.astype(np.float64)
            temps_k = sub["T_K"].values.astype(np.float64)
            orig_idx = np.arange(len(sub), dtype=np.int64)
            self._row_data[rname] = {
                "xyz_m": xyz_m,
                "temps_k": temps_k,
                "orig_idx": orig_idx,
                "tree_mm": cKDTree(xyz_m * 1e3),
            }

    def compute_analytics(
        self,
        threshold_percentile: float = 98.0,
        threshold_k: Optional[float] = None,
        cluster_radius_mm: float = 4.0,
        max_hotspots_per_row: int = 8,
    ) -> dict[str, Any]:
        """Compute genuine statistics and clustered hotspot regions using original CFD data only."""
        if not (50.0 <= threshold_percentile <= 99.99):
            raise ValueError("threshold_percentile must be between 50.0 and 99.99.")
        if cluster_radius_mm <= 0.0:
            raise ValueError("cluster_radius_mm must be positive.")

        rows_out: dict[str, Any] = {}
        all_hotspots: list[dict[str, Any]] = []
        global_hottest: dict[str, Any] | None = None
        global_coldest: dict[str, Any] | None = None

        for rname in ROW_ORDER:
            rd = self._row_data[rname]
            xyz = rd["xyz_m"]
            t = rd["temps_k"]
            idxs = rd["orig_idx"]

            hot_pos = int(np.argmax(t))
            cold_pos = int(np.argmin(t))
            hottest = {
                "blade_row": rname,
                "node_index": int(idxs[hot_pos]),
                "x_m": round(float(xyz[hot_pos, 0]), 6),
                "y_m": round(float(xyz[hot_pos, 1]), 6),
                "z_m": round(float(xyz[hot_pos, 2]), 6),
                "T_K": round(float(t[hot_pos]), 3),
            }
            coldest = {
                "blade_row": rname,
                "node_index": int(idxs[cold_pos]),
                "x_m": round(float(xyz[cold_pos, 0]), 6),
                "y_m": round(float(xyz[cold_pos, 1]), 6),
                "z_m": round(float(xyz[cold_pos, 2]), 6),
                "T_K": round(float(t[cold_pos]), 3),
            }

            if global_hottest is None or hottest["T_K"] > global_hottest["T_K"]:
                global_hottest = hottest
            if global_coldest is None or coldest["T_K"] < global_coldest["T_K"]:
                global_coldest = coldest

            row_thresh = (
                float(threshold_k)
                if threshold_k is not None
                else float(np.percentile(t, threshold_percentile))
            )
            regions = _cluster_hot_points(
                xyz, t, idxs, rname, threshold_k=row_thresh, cluster_radius_mm=cluster_radius_mm
            )[:max_hotspots_per_row]
            all_hotspots.extend(regions)

            hist_counts, hist_edges = np.histogram(t, bins=24)
            rows_out[rname] = {
                "count": int(len(t)),
                "temp_min_K": round(float(t.min()), 3),
                "temp_max_K": round(float(t.max()), 3),
                "temp_mean_K": round(float(t.mean()), 3),
                "temp_std_K": round(float(t.std(ddof=1)), 3),
                "temp_median_K": round(float(np.median(t)), 3),
                "temp_p95_K": round(float(np.percentile(t, 95)), 3),
                "threshold_used_K": round(row_thresh, 3),
                "hottest_point": hottest,
                "coldest_point": coldest,
                "hotspot_region_count": len(regions),
                "hotspots": regions,
                "histogram": {
                    "counts": [int(c) for c in hist_counts],
                    "bin_edges_K": [round(float(e), 2) for e in hist_edges],
                },
            }

        all_hotspots.sort(key=lambda r: r["peak_temp_K"], reverse=True)
        return {
            "source": "EEE-HPT-2_Stage.zip (Original 41x128 Airfoil SurfData CFD nodes only; no replicas)",
            "units": {"coordinates": "m", "temperature": "K", "cluster_radius": "mm"},
            "parameters": {
                "threshold_percentile": threshold_percentile,
                "threshold_K_override": threshold_k,
                "cluster_radius_mm": cluster_radius_mm,
            },
            "global_hottest_point": global_hottest,
            "global_coldest_point": global_coldest,
            "hotspot_regions_total": len(all_hotspots),
            "rows": rows_out,
            "scientific_scope": (
                "Steady-state adiabatic gas-phase CFD surface StaticTemperature[K] statistics. "
                "Hotspots indicate elevated local CFD gas/surface temperatures, NOT validated solid-blade thermal failures or transient heating."
            ),
        }

    def inspect_nearest_node(self, blade_row: str, x_m: float, y_m: float, z_m: float) -> dict[str, Any]:
        """Lookup nearest original full-resolution (41x128 = 5,248 node) CFD surface point."""
        if blade_row not in self._row_data:
            raise ValueError(f"Unknown blade_row '{blade_row}'. Expected one of {ROW_ORDER}.")
        query = np.array([x_m, y_m, z_m], dtype=np.float64)
        if not np.all(np.isfinite(query)):
            raise ValueError("Coordinates must be finite floats in metres.")

        rd = self._row_data[blade_row]
        dist_mm, local_idx = rd["tree_mm"].query(query * 1e3, k=1)
        idx = int(local_idx)
        pt = rd["xyz_m"][idx]
        return {
            "blade_row": blade_row,
            "cfd_node_index": int(rd["orig_idx"][idx]),
            "x_m": round(float(pt[0]), 6),
            "y_m": round(float(pt[1]), 6),
            "z_m": round(float(pt[2]), 6),
            "temperature_K": round(float(rd["temps_k"][idx]), 3),
            "distance_mm": round(float(dist_mm), 4),
            "grid_resolution": f"Full-resolution original CFD source grid ({len(rd['temps_k'])} nodes)",
        }
