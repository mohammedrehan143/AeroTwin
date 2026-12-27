"""Phase 2 release-hardening tests: LFS-free assembly fallback, health, batch & CORS."""

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402
from app.services.cfd_loader import load_turbine_assembly_with_fallback  # noqa: E402

REAL_ZIP = ROOT / "EEE-HPT-2_Stage.zip"
REAL_CACHE = ROOT / "data" / "processed" / "turbine_assembly_cache.json"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_assembly_zip_and_cache_equivalence():
    from_zip = load_turbine_assembly_with_fallback(REAL_ZIP, REAL_CACHE)
    assert from_zip["assembly_source"] == "zip_archive"

    # Force cache path by pointing archive at a missing file
    from_cache = load_turbine_assembly_with_fallback(ROOT / "missing_archive.zip", REAL_CACHE)
    assert from_cache["assembly_source"] == "json_cache"

    z_cmp = {k: v for k, v in from_zip.items() if k != "assembly_source"}
    c_cmp = {k: v for k, v in from_cache.items() if k != "assembly_source"}
    assert z_cmp == c_cmp


def test_assembly_invalid_zip_falls_back_to_valid_cache(tmp_path: Path):
    fake_lfs_pointer = tmp_path / "EEE-HPT-2_Stage.zip"
    fake_lfs_pointer.write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:0000\nsize 12345\n",
        encoding="utf-8",
    )
    payload = load_turbine_assembly_with_fallback(fake_lfs_pointer, REAL_CACHE)
    assert payload["assembly_source"] == "json_cache"
    assert set(payload["rows"].keys()) == {"Stator_1", "Rotor_1", "Stator_2", "Rotor_2"}


def test_assembly_missing_zip_and_missing_cache_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_turbine_assembly_with_fallback(
            tmp_path / "nope.zip", tmp_path / "nope.json"
        )


def test_assembly_malformed_cache_raises(tmp_path: Path):
    bad_cache = tmp_path / "bad_cache.json"
    bad_cache.write_text(json.dumps({"not_valid": True}), encoding="utf-8")
    with pytest.raises(RuntimeError):
        load_turbine_assembly_with_fallback(tmp_path / "nope.zip", bad_cache)


def test_health_includes_release_diagnostics(client: TestClient):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "version" in body and body["version"]
    assert body["dataset_loaded"] is True
    assert body["assembly_cache_available"] is True
    assert body["pinn_v2_available"] is True
    assert body["registry_loaded_from_file"] is True
    assert "models_available" in body


def test_batch_validation_and_invalid_coordinates(client: TestClient):
    empty = client.post(
        "/api/predict/batch",
        json={"blade_row": "Stator_1", "task": "interpolation", "coordinates_m": []},
    )
    assert empty.status_code == 422

    bad_shape = client.post(
        "/api/predict/batch",
        json={"blade_row": "Stator_1", "task": "interpolation", "coordinates_m": [[6.32, -0.02]]},
    )
    assert bad_shape.status_code == 422

    bad_type = client.post(
        "/api/predict/batch",
        json={"blade_row": "Stator_1", "task": "interpolation", "coordinates_m": [["abc", 0.0, 0.35]]},
    )
    assert bad_type.status_code == 422

    bad_single = client.post(
        "/api/predict",
        json={"blade_row": "Stator_1", "task": "interpolation", "x_m": "not_a_number", "y_m": 0.0, "z_m": 0.35},
    )
    assert bad_single.status_code == 422


def test_cors_preflight_headers(client: TestClient):
    resp = client.options(
        "/api/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
