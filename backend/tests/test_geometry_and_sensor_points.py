"""API tests for verified blade component geometry metadata and Stage 3 3D sensor points."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app.main as main_mod  # noqa: E402
from app.core.config import Settings  # noqa: E402


def _settings_for_root(root: Path) -> Settings:
    return Settings(
        project_root=root,
        registry_path=main_mod.settings.registry_path,
        checkpoint_dir=main_mod.settings.checkpoint_dir,
        data_archive_path=main_mod.settings.data_archive_path,
        processed_csv_path=main_mod.settings.processed_csv_path,
        assembly_cache_path=main_mod.settings.assembly_cache_path,
        cors_origins=main_mod.settings.cors_origins,
    )


def test_geometry_components_returns_verified_volumes_and_alloys():
    client = TestClient(main_mod.app)
    resp = client.get("/api/geometry/components")
    assert resp.status_code == 200
    body = resp.json()

    assert body["total_blades"] == 240
    assert body["blade_mounted_sensor_data_available"] is False
    comps = body["components"]
    assert set(comps.keys()) == {"Stator_1", "Rotor_1", "Stator_2", "Rotor_2"}

    # Verify repaired exact shell volumes (not the old 3x-smaller buggy values)
    assert 21800.0 < comps["Stator_1"]["enclosed_volume_mm3"] < 21850.0
    assert 9140.0 < comps["Rotor_1"]["enclosed_volume_mm3"] < 9180.0
    assert 36850.0 < comps["Stator_2"]["enclosed_volume_mm3"] < 36950.0
    assert 14490.0 < comps["Rotor_2"]["enclosed_volume_mm3"] < 14550.0

    for row in ("Stator_1", "Rotor_1", "Stator_2", "Rotor_2"):
        assert comps[row]["is_watertight"] is True
        assert comps[row]["inconsistent_half_edges"] == 0
        assert comps[row]["surface_area_mm2"] > 1000.0
        assert comps[row]["blade_mounted_sensor_data_available"] is False

    # Verified NASA-CR-167955 alloys
    assert comps["Stator_1"]["alloy"]["airfoil_alloy"] == "MA754"
    assert comps["Rotor_1"]["alloy"]["airfoil_alloy"] == "Rene 150"
    assert comps["Stator_2"]["alloy"]["band_alloy"] == "Rene 80"
    assert comps["Rotor_2"]["alloy"]["airfoil_alloy"] == "Rene 150"


def test_stage3_sensor_points_real_coordinates_and_filters():
    zip_path = main_mod.settings.project_root / "Anemometry_data.zip"
    if not zip_path.is_file():
        return
    client = TestClient(main_mod.app)
    resp = client.get("/api/sensors/stage3/points?br=1&source_kind=centerline&max_points=2000")
    assert resp.status_code == 200
    body = resp.json()

    assert body["provenance"] == "real_sensor"
    assert body["rig_geometry"] == "nasa_flat_plate_3hole_film_cooling"
    assert body["coordinate_frame"] == "piv_XYZ_over_D"
    assert body["total_available"] == 1048
    assert body["returned_count"] == 1048
    assert len(body["X_piv"]) == 1048
    assert len(body["Y_piv"]) == 1048
    assert len(body["Z_piv"]) == 1048
    assert len(body["theta"]) == 1048
    assert all(b == 1 for b in body["BR"])
    assert all(k == "centerline" for k in body["source_kind"])
    assert all(abs(w - 0.13333) < 0.002 for w in body["wire_offset_D"])
    assert all("centerline BR=1" in f for f in body["source_file"])


def test_stage3_sensor_slices_non_extrapolating_and_ir_footprint():
    zip_path = main_mod.settings.project_root / "Anemometry_data.zip"
    if not zip_path.is_file():
        return
    client = TestClient(main_mod.app)
    assert client.get("/api/sensors/stage3/slices?br=all").status_code == 422

    resp = client.get("/api/sensors/stage3/slices?br=1")
    assert resp.status_code == 200
    body = resp.json()
    assert body["br"] == 1
    assert body["rig_geometry_metadata"]["verified_from_nasa_data"]["hole_centers_Z_over_D"] == [-3.0, 0.0, 3.0]
    assert len(body["slices"]) == 6  # centerline + 5 xplanes (2, 3, 4, 6, 10)
    assert body["slices"][0]["kind"] == "centerline"
    xplanes = [s["plane_value_D"] for s in body["slices"] if s["kind"] == "xplane"]
    assert xplanes == [2.0, 3.0, 4.0, 6.0, 10.0]
    for sl in body["slices"]:
        assert sl["vertex_count"] > 50
        assert sl["triangle_count"] > 50
        assert len(sl["positions"]) == sl["vertex_count"] * 3
        assert len(sl["theta"]) == sl["vertex_count"]

    if (main_mod.settings.project_root / "IR_data.zip").is_file():
        ir = body["ir_wall_footprint"]
        assert ir is not None
        assert ir["provenance"] == "real_sensor_ir_surface"
        assert len(ir["values"]) == ir["nx"] * ir["nz"]


def test_stage3_sensor_points_validation_and_missing_archive(tmp_path: Path, monkeypatch):
    client = TestClient(main_mod.app)
    assert client.get("/api/sensors/stage3/points?br=3").status_code == 422
    assert client.get("/api/sensors/stage3/points?source_kind=turbine").status_code == 422
    assert client.get("/api/sensors/stage3/points?max_points=5").status_code == 422

    monkeypatch.setattr(main_mod, "settings", _settings_for_root(tmp_path))
    resp = client.get("/api/sensors/stage3/points")
    assert resp.status_code == 503
    assert "unavailable" in resp.json()["detail"].lower()
