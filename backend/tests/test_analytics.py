"""Tests for Phase 10 Thermal Analytics, Hotspot Detection, and Full-Res CFD Lookup."""

import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app, service  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_analytics_matches_raw_dataset(client: TestClient):
    resp = client.get("/api/analytics?threshold_percentile=98&cluster_radius_mm=4.0")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body["rows"].keys()) == {"Stator_1", "Rotor_1", "Stator_2", "Rotor_2"}

    # Cross-check every blade row directly against clean_df parsed from SURFDATA.plt
    for rname in ["Stator_1", "Rotor_1", "Stator_2", "Rotor_2"]:
        sub = service.clean_df[service.clean_df["blade_row"] == rname]
        t = sub["T_K"].values
        row_stats = body["rows"][rname]

        assert row_stats["count"] == len(t) == 5248
        assert abs(row_stats["temp_min_K"] - float(t.min())) < 0.01
        assert abs(row_stats["temp_max_K"] - float(t.max())) < 0.01
        assert abs(row_stats["temp_mean_K"] - float(t.mean())) < 0.01
        assert abs(row_stats["temp_std_K"] - float(t.std(ddof=1))) < 0.01
        assert row_stats["hottest_point"]["T_K"] == row_stats["temp_max_K"]
        assert row_stats["coldest_point"]["T_K"] == row_stats["temp_min_K"]
        assert row_stats["hotspot_region_count"] >= 1
        assert sum(row_stats["histogram"]["counts"]) == len(t)

    assert body["global_hottest_point"]["blade_row"] == "Stator_1"
    assert abs(body["global_hottest_point"]["T_K"] - float(service.clean_df["T_K"].max())) < 0.01


def test_analytics_threshold_override_and_validation(client: TestClient):
    resp = client.get("/api/analytics?threshold_K=1587.0&cluster_radius_mm=3.0")
    assert resp.status_code == 200
    body = resp.json()
    assert body["rows"]["Stator_1"]["hotspot_region_count"] >= 1
    assert body["rows"]["Rotor_2"]["hotspot_region_count"] == 0

    bad = client.get("/api/analytics?threshold_percentile=10.0")
    assert bad.status_code == 422


def test_full_resolution_node_inspection(client: TestClient):
    sub = service.clean_df[service.clean_df["blade_row"] == "Rotor_1"].reset_index(drop=True)
    target = sub.iloc[1234]
    resp = client.post(
        "/api/inspect",
        json={
            "blade_row": "Rotor_1",
            "x_m": float(target["x_m"]),
            "y_m": float(target["y_m"]),
            "z_m": float(target["z_m"]),
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["blade_row"] == "Rotor_1"
    assert data["cfd_node_index"] == 1234
    assert data["distance_mm"] < 0.01
    assert abs(data["temperature_K"] - float(target["T_K"])) < 0.01
    assert "5248" in data["grid_resolution"]

    bad_row = client.post(
        "/api/inspect",
        json={"blade_row": "Invalid_Row", "x_m": 6.3, "y_m": 0.0, "z_m": 0.34},
    )
    assert bad_row.status_code == 422
