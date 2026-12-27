"""API tests for the read-only Stage 3 sensor integration report endpoint."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app.main as main_mod  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.services.sensor_report import STAGE3_REPORT_REL_PATH  # noqa: E402


def _make_settings_for_root(root: Path) -> Settings:
    return Settings(
        project_root=root,
        registry_path=main_mod.settings.registry_path,
        checkpoint_dir=main_mod.settings.checkpoint_dir,
        data_archive_path=main_mod.settings.data_archive_path,
        processed_csv_path=main_mod.settings.processed_csv_path,
        assembly_cache_path=main_mod.settings.assembly_cache_path,
        cors_origins=main_mod.settings.cors_origins,
    )


def test_stage3_sensor_report_matches_real_artifact():
    report_file = main_mod.settings.project_root / STAGE3_REPORT_REL_PATH
    expected = json.loads(report_file.read_text(encoding="utf-8"))

    client = TestClient(main_mod.app)
    resp = client.get("/api/sensors/stage3/report")
    assert resp.status_code == 200
    body = resp.json()

    assert body == expected
    assert body["preserved_stage2_checkpoints"]["all_unchanged"] is True
    assert body["ingestion_report"]["provenance"] == "real_sensor"
    assert body["ingestion_report"]["rig_geometry"] == "nasa_flat_plate_3hole_film_cooling"
    assert body["ingestion_report"]["total_rows"] == 10995
    assert body["ingestion_report"]["flagged_theta_outliers"] == 1250
    assert body["split_verification"]["duplicate_coord_overlap"] == 0

    verdicts = body["verdicts"]
    assert verdicts["hardware_calibration_uncertainty_and_timestamps"].startswith("BLOCKED")
    assert verdicts["eee_hpt_rotating_blade_sensor_data"].startswith("BLOCKED")


def test_stage3_sensor_report_missing_file_returns_503(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(main_mod, "settings", _make_settings_for_root(tmp_path))
    client = TestClient(main_mod.app)
    resp = client.get("/api/sensors/stage3/report")
    assert resp.status_code == 503
    detail = resp.json()["detail"].lower()
    assert "unavailable" in detail
    assert str(tmp_path).lower() not in detail


def test_stage3_sensor_report_malformed_json_returns_503(tmp_path: Path, monkeypatch):
    target = tmp_path / STAGE3_REPORT_REL_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("{not valid json", encoding="utf-8")

    monkeypatch.setattr(main_mod, "settings", _make_settings_for_root(tmp_path))
    client = TestClient(main_mod.app)
    resp = client.get("/api/sensors/stage3/report")
    assert resp.status_code == 503
    assert "schema validation" in resp.json()["detail"].lower()


def test_stage3_sensor_report_invalid_schema_returns_503(tmp_path: Path, monkeypatch):
    target = tmp_path / STAGE3_REPORT_REL_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"stage": "Stage 3"}), encoding="utf-8")

    monkeypatch.setattr(main_mod, "settings", _make_settings_for_root(tmp_path))
    client = TestClient(main_mod.app)
    resp = client.get("/api/sensors/stage3/report")
    assert resp.status_code == 503
    assert "missing or invalid field" in resp.json()["detail"].lower()


def test_stage3_sensor_report_rejects_abs_path_leak(tmp_path: Path, monkeypatch):
    real_report = main_mod.settings.project_root / STAGE3_REPORT_REL_PATH
    payload = json.loads(real_report.read_text(encoding="utf-8"))
    payload["ingestion_report"]["archive"] = r"D:\secret\Anemometry_data.zip"

    target = tmp_path / STAGE3_REPORT_REL_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload), encoding="utf-8")

    monkeypatch.setattr(main_mod, "settings", _make_settings_for_root(tmp_path))
    client = TestClient(main_mod.app)
    resp = client.get("/api/sensors/stage3/report")
    assert resp.status_code == 503
    assert "absolute filesystem paths" in resp.json()["detail"].lower()


def test_stage3_sensor_report_ignores_path_query_param():
    client = TestClient(main_mod.app)
    resp = client.get("/api/sensors/stage3/report?path=../../README.md")
    assert resp.status_code == 200
    assert resp.json()["ingestion_report"]["archive"] == "Anemometry_data.zip"


def test_stage3_sensor_report_is_read_only():
    client = TestClient(main_mod.app)
    assert client.post("/api/sensors/stage3/report", json={}).status_code == 405
