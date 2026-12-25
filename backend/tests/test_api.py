"""Backend API tests for AeroTwin Phase 10 FastAPI service."""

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


def test_health_and_geometry(client: TestClient):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "models_available" in body

    g = client.get("/api/geometry?stride=10")
    assert g.status_code == 200
    g_body = g.json()
    assert set(g_body["rows"].keys()) == {"Stator_1", "Rotor_1", "Stator_2", "Rotor_2"}
    assert g_body["rows"]["Stator_1"]["count"] > 0


def test_all_row_task_combinations_and_consistency(client: TestClient):
    geom = client.get("/api/geometry?stride=50").json()["rows"]
    for task in ["interpolation", "extrapolation"]:
        for row in ["Stator_1", "Rotor_1", "Stator_2", "Rotor_2"]:
            pts = geom[row]
            x, y, z = pts["x_m"][0], pts["y_m"][0], pts["z_m"][0]
            resp = client.post("/api/predict", json={"blade_row": row, "task": task, "x_m": x, "y_m": y, "z_m": z})
            art = service.artifacts[task][row]
            if not art["available"]:
                assert resp.status_code == 503
                continue
            assert resp.status_code == 200
            data = resp.json()
            assert data["blade_row"] == row
            assert data["task"] == task
            # Exact consistency with underlying predictor (KNN or PyTorch SurfaceMLP3D)
            if art["cfg"]["model_type"] == "knn":
                expected = float(art["predictor"].predict(np.array([[x, y, z]]))[0])
            else:
                import torch

                net = art["predictor"]
                with torch.no_grad():
                    x_norm = art["scaler"].transform_x(np.array([[x, y, z]], dtype=np.float64))
                    x_t = torch.tensor(x_norm, dtype=torch.float32)
                    y_norm = net(x_t).numpy().ravel()
                    expected = float(art["scaler"].inverse_y(y_norm)[0])
            assert abs(data["temperature_K"] - expected) < 1e-5


def test_batch_prediction_and_history(client: TestClient):
    geom = client.get("/api/geometry?stride=100").json()["rows"]["Stator_1"]
    coords = [[x, y, z] for x, y, z in zip(geom["x_m"][:5], geom["y_m"][:5], geom["z_m"][:5])]
    resp = client.post(
        "/api/predict/batch",
        json={"blade_row": "Stator_1", "task": "interpolation", "coordinates_m": coords},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["predictions_K"]) == 5
    assert body["selected_model"] == "5-NN"

    hist = client.get("/api/history")
    assert hist.status_code == 200
    assert len(hist.json()["items"]) >= 1


def test_invalid_inputs_and_ood_warning(client: TestClient):
    bad_row = client.post(
        "/api/predict",
        json={"blade_row": "Rotor_99", "task": "interpolation", "x_m": 6.32, "y_m": -0.02, "z_m": 0.34},
    )
    assert bad_row.status_code == 422

    bad_task = client.post(
        "/api/predict",
        json={"blade_row": "Stator_1", "task": "unknown", "x_m": 6.32, "y_m": -0.02, "z_m": 0.34},
    )
    assert bad_task.status_code == 422

    ood = client.post(
        "/api/predict",
        json={"blade_row": "Stator_1", "task": "extrapolation", "x_m": 6.90, "y_m": 0.0, "z_m": 0.35},
    )
    assert ood.status_code == 200
    ood_body = ood.json()
    assert ood_body["ood_warning"] is True
    assert len(ood_body["warnings"]) >= 1


def test_full_turbine_assembly_endpoint(client: TestClient):
    resp = client.get("/api/assembly")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["hub_profile_mm"]) >= 10
    assert len(body["shroud_profile_mm"]) >= 10
    expected_counts = {"Stator_1": 46, "Rotor_1": 76, "Stator_2": 48, "Rotor_2": 70}
    expected_rpms = {"Stator_1": 0.0, "Rotor_1": 12400.0, "Stator_2": 0.0, "Rotor_2": 12400.0}
    for rname, count in expected_counts.items():
        row = body["rows"][rname]
        assert row["blade_count"] == count
        assert row["rpm"] == expected_rpms[rname]
        n_verts = len(row["positions_mm"]) // 3
        assert len(row["temps_K"]) == n_verts
        assert len(row["indices"]) % 3 == 0
        assert max(row["indices"]) < n_verts
        assert min(row["indices"]) >= 0
