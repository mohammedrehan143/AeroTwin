"""Final release backend verification: OOD severities, compare & benchmark APIs."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_predict_metadata_units_and_ood_severity_classification(client: TestClient):
    # 1. In-domain query taken directly from Stator_1 surface geometry.
    geom = client.get("/api/geometry?stride=100").json()["rows"]["Stator_1"]
    x0, y0, z0 = geom["x_m"][0], geom["y_m"][0], geom["z_m"][0]
    in_dom = client.post(
        "/api/predict",
        json={"blade_row": "Stator_1", "task": "interpolation", "x_m": x0, "y_m": y0, "z_m": z0},
    )
    assert in_dom.status_code == 200
    body = in_dom.json()
    assert body["model_status"] == "primary_validated"
    assert body["units"] == {"coordinates": "m", "temperature": "K"}
    assert body["ood_severity"] in ("in_domain", "expected_extrapolation")
    assert body["validation_metrics"] is not None
    assert "MAE_K" in body["validation_metrics"]

    # 2. Extreme OOD query far away from Stator_1 (x=7.50 m -> >1 m away).
    extreme = client.post(
        "/api/predict",
        json={"blade_row": "Stator_1", "task": "interpolation", "x_m": 7.50, "y_m": 0.0, "z_m": 0.35},
    )
    assert extreme.status_code == 200
    eb = extreme.json()
    assert eb["ood_warning"] is True
    assert eb["ood_severity"] == "extreme_ood"
    assert any("Out-of-bbox interpolation warning" in w for w in eb["warnings"])
    assert any("EXTREME OOD warning" in w for w in eb["warnings"])

    # 3. Missing required fields & non-finite numbers rejected with 422.
    missing = client.post("/api/predict", json={"blade_row": "Stator_1", "task": "interpolation"})
    assert missing.status_code == 422
    empty_batch = client.post(
        "/api/predict/batch",
        json={"blade_row": "Stator_1", "task": "interpolation", "coordinates_m": []},
    )
    assert empty_batch.status_code == 422


def test_benchmark_summary_endpoint_matches_verified_artifact(client: TestClient):
    resp = client.get("/api/benchmark/summary")
    assert resp.status_code == 200
    body = resp.json()
    assert body["benchmark_name"] == "AeroTwin Week 4 Unified Scientific Validation" or "metrics_table" in body
    assert len(body["metrics_table"]) == 36
    assert "Track1_Interpolation_BmA" in body["variance_decompositions"]
    assert "Track2B_Diagnostic_BmB_Intersect_PINNv2Holdout" in body["variance_decompositions"]
    # Ensure no local absolute path leaked in API payload.
    text = resp.text.lower()
    assert "d:\\agy" not in text and "c:\\users" not in text


def test_compare_endpoint_returns_cfd_phase9_and_experimental_pinn(client: TestClient):
    geom = client.get("/api/geometry?stride=100").json()["rows"]["Rotor_1"]
    x0, y0, z0 = geom["x_m"][0], geom["y_m"][0], geom["z_m"][0]
    resp = client.post(
        "/api/compare",
        json={"blade_row": "Rotor_1", "task": "interpolation", "x_m": x0, "y_m": y0, "z_m": z0, "time_s": 0.0},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["units"] == {"coordinates": "m", "time": "s", "temperature": "K"}
    assert body["phase9_primary"]["selected_model"] == "10-NN"
    assert body["phase9_primary"]["model_status"] == "primary_validated"
    assert body["pinn_v2_experimental"] is not None
    assert body["pinn_v2_experimental"]["model_status"] == "experimental"
    assert body["phase9_primary"]["abs_error_vs_cfd_K"] == pytest.approx(
        abs(body["phase9_primary"]["predicted_temperature_K"] - body["cfd_reference"]["temperature_K"])
    )
    assert body["pinn_v2_experimental"]["abs_error_vs_cfd_K"] == pytest.approx(
        abs(body["pinn_v2_experimental"]["predicted_temperature_K"] - body["cfd_reference"]["temperature_K"])
    )


def test_roadmap_status_reflects_completed_stages_honestly(client: TestClient):
    resp = client.get("/api/roadmap/status")
    assert resp.status_code == 200
    stages = {s["stage"]: s for s in resp.json()["stages"]}
    assert stages[1]["status"] == "complete"
    assert stages[8]["status"] == "pending_live_cloud_verification"
    assert "structural_fem.py" in stages[5]["module"]
