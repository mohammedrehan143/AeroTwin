"""Tests for Milestone 4 ThermalPINN v2 service and FastAPI endpoints."""

import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app, pinn_service  # noqa: E402
from app.services.pinn_thermal_service import PinnThermalService  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_models_status_reports_availability_and_limitations(client: TestClient):
    resp = client.get("/api/models/status")
    assert resp.status_code == 200
    body = resp.json()
    pinn = body["pinn_v2"]
    assert pinn["available"] is True
    assert pinn["model_class"] == "ThermalPINN"
    assert pinn["model_version"] == "v2"
    assert pinn["parameter_count"] == 66817
    assert pinn["activation"] == "Tanh"
    assert pinn["device"] == "cpu"
    assert pinn["validation_status"] == "experimental_poor_local_accuracy"
    assert pinn["validation_summary"]["per_row_r2_all_negative"] is True
    assert body["phase9_registry"]["loaded_from_file"] is True
    assert body["phase9_registry"]["entry_count"] == 8


def test_pinn_predict_matches_colab_reference_csv(client: TestClient):
    pred_csv = pd.read_csv(ROOT / "results" / "predictions" / "test_predictions_v2.csv")
    # Sample 10 rows spanning all 4 blade rows
    sample_indices = [0, 1, 2, 100, 250, 500, 900, 1200, 1600, 2099]
    for idx in sample_indices:
        row = pred_csv.iloc[idx]
        resp = client.post(
            "/api/pinn/thermal/predict",
            json={
                "blade_row": str(row["blade_row"]),
                "x_m": float(row["x_m"]),
                "y_m": float(row["y_m"]),
                "z_m": float(row["z_m"]),
                "time_s": 0.0,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["model_name"] == "ThermalPINN"
        assert data["model_version"] == "v2"
        assert data["prediction_status"] == "experimental_in_bounds"
        assert data["ood_warning"] is False
        assert abs(data["predicted_temperature_K"] - float(row["T_pred_K"])) < 0.001


def test_pinn_ood_and_invalid_inputs(client: TestClient):
    # Non-zero time triggers explicit transient OOD warning
    t_ood = client.post(
        "/api/pinn/thermal/predict",
        json={"blade_row": "Stator_1", "x_m": 6.325, "y_m": -0.025, "z_m": 0.345, "time_s": 1.0},
    )
    assert t_ood.status_code == 200
    assert t_ood.json()["ood_warning"] is True
    assert t_ood.json()["prediction_status"] == "experimental_ood"
    assert any("sol_time=0.0" in w for w in t_ood.json()["warnings"])

    # Spatial OOD outside global bounds
    s_ood = client.post(
        "/api/pinn/thermal/predict",
        json={"blade_row": "Rotor_1", "x_m": 6.900, "y_m": 0.0, "z_m": 0.350, "time_s": 0.0},
    )
    assert s_ood.status_code == 200
    assert s_ood.json()["ood_warning"] is True

    # Invalid blade_row -> 422
    bad_row = client.post(
        "/api/pinn/thermal/predict",
        json={"blade_row": "Rotor_99", "x_m": 6.325, "y_m": -0.025, "z_m": 0.345},
    )
    assert bad_row.status_code == 422

    # Non-finite input directly to service -> ValueError
    with pytest.raises(ValueError):
        pinn_service.predict(float("nan"), 0.0, 0.345, 0.0, "Stator_1")


def test_missing_checkpoint_no_knn_fallback(tmp_path: Path):
    missing_svc = PinnThermalService(tmp_path / "does_not_exist.pt")
    missing_svc.initialize()
    assert missing_svc.available is False
    assert missing_svc.load_error is not None
    with pytest.raises(RuntimeError):
        missing_svc.predict(6.325, -0.025, 0.345, 0.0, "Stator_1")


def test_pinn_surface_matches_assembly_vertices(client: TestClient):
    asm = client.get("/api/assembly").json()
    surf = client.get("/api/pinn/thermal/surface")
    assert surf.status_code == 200
    body = surf.json()
    assert body["model_name"] == "ThermalPINN"
    assert body["model_version"] == "v2"
    for rname in ["Stator_1", "Rotor_1", "Stator_2", "Rotor_2"]:
        n_verts = len(asm["rows"][rname]["temps_K"])
        r_surf = body["rows"][rname]
        assert len(r_surf["pinn_temps_K"]) == n_verts
        assert len(r_surf["abs_error_K"]) == n_verts
        assert len(r_surf["ood_flags"]) == n_verts
        # Spot-check |Pred - Actual| formula
        diff = abs(r_surf["pinn_temps_K"][0] - asm["rows"][rname]["temps_K"][0])
        assert abs(r_surf["abs_error_K"][0] - diff) < 0.02
