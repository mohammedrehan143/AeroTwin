"""Verification tests for Stage 4, Stage 5.2/5.3, and Stage 7 read-only APIs."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_stage4_summary_endpoint(client: TestClient):
    resp = client.get("/api/stage4/summary")
    assert resp.status_code == 200
    body = resp.json()
    assert body["implementation_verdict"] == "PASS"
    assert body["scientific_real_turbine_cht_verdict"] == "BLOCKED"
    for row in ("Stator_1", "Rotor_1", "Stator_2", "Rotor_2"):
        m = body["volumetric_tet_meshes"][row]
        assert m["is_valid_volumetric_mesh"] is True
        assert m["orphan_nodes"] == 0
        assert m["inverted_tets"] == 0
        assert m["open_edges"] == 0
        assert m["nonmanifold_edges"] == 0
    assert "d:\\agy" not in resp.text.lower()


def test_stage5_summary_and_field_endpoints(client: TestClient):
    sresp = client.get("/api/stage5/summary")
    assert sresp.status_code == 200
    sb = sresp.json()
    assert sb["validation_scope"] == "SYNTHETIC_VERIFICATION_ONLY_NOT_NASA_BLADE_STRESS"
    assert sb["stage5_2_all_four_meshes_valid"] is True
    assert set(sb["blades"].keys()) == {"Stator_1", "Rotor_1", "Stator_2", "Rotor_2"}
    assert "d:\\agy" not in sresp.text.lower()

    fresp = client.get("/api/stage5/field/Rotor_1/combined_thermal_mechanical")
    assert fresp.status_code == 200
    fb = fresp.json()
    assert fb["scope"] == "SYNTHETIC_VERIFICATION_ONLY_NOT_NASA_BLADE_STRESS"
    assert fb["units"] == {"coordinates": "mm", "displacement": "mm", "stress": "MPa"}
    assert len(fb["positions_mm"]) == 3 * fb["boundary_vertex_count"]
    assert len(fb["von_mises_mpa"]) == fb["boundary_vertex_count"]
    assert len(fb["displacement_mag_mm"]) == fb["boundary_vertex_count"]
    assert len(fb["indices"]) == 3 * fb["boundary_triangle_count"]
    assert fb["stats"]["max_element_von_mises_mpa"] > 0.0
    assert len(fb["hub_constrained_vertex_indices"]) > 0

    # Invalid blade_row or load_case must return 422.
    assert client.get("/api/stage5/field/Rotor_99/thermal_only").status_code == 422
    assert client.get("/api/stage5/field/Rotor_1/unknown_case").status_code == 422


def test_stage7_performance_benchmark_endpoint(client: TestClient):
    resp = client.get("/api/performance/benchmark")
    assert resp.status_code == 200
    body = resp.json()
    assert body["streaming_and_http_benchmark"] is not None
    ws_b = body["streaming_and_http_benchmark"]["benchmarks"]["websocket_stream_predict_4rows_100frames"]
    assert ws_b["runs"] == 100
    assert ws_b["mean_ms"] > 0.0
    assert "no CFD-vs-surrogate speedup ratio is claimed" in body["cfd_speedup_note"]
