"""Stage 6 & 7 tests: roadmap status endpoint and WebSocket streaming prediction."""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402


def test_roadmap_status_endpoint():
    with TestClient(app) as client:
        resp = client.get("/api/roadmap/status")
        assert resp.status_code == 200
        body = resp.json()
        stages = body["stages"]
        assert len(stages) == 8
        assert stages[0]["stage"] == 1 and stages[0]["status"] == "complete"
        assert stages[1]["status"] == "complete_analytical_and_flat_plate"
        assert stages[2]["status"] == "partial_no_hpt_blade_sensors"
        assert stages[3]["status"] == "partial_implementation_complete_real_cht_blocked"
        assert stages[4]["status"] == "partial_analytical_complete_real_blade_blocked"
        assert stages[5]["status"] == "complete_local"
        assert stages[6]["status"] == "complete_local"
        assert stages[7]["status"] == "pending_live_cloud_verification"


def test_websocket_streaming_predict():
    with TestClient(app) as client:
        with client.websocket_connect("/ws/predict") as ws:
            ws.send_json({
                "blade_row": "Stator_1",
                "task": "interpolation",
                "x_m": 6.325,
                "y_m": -0.025,
                "z_m": 0.345,
            })
            data = ws.receive_json()
            assert data["ok"] is True
            assert data["selected_model"] == "5-NN"
            assert isinstance(data["temperature_K"], float)

            # Invalid blade row returns structured error without dropping socket
            ws.send_json({
                "blade_row": "Invalid_Row",
                "task": "interpolation",
                "x_m": 6.325,
                "y_m": -0.025,
                "z_m": 0.345,
            })
            err = ws.receive_json()
            assert err["ok"] is False
            assert "error" in err
