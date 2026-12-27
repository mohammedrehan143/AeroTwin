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
        for s in stages[1:7]:
            assert s["status"] == "partially_complete"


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
