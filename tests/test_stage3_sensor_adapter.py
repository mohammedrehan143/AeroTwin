"""Stage 3 verification tests for NASA real experimental sensor ingestion adapter."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.nasa_sensor_adapter import (  # noqa: E402
    LBM_FT3_TO_KG_M3,
    PSIA_TO_PA,
    SensorScaler,
    convert_density_to_kg_m3,
    convert_pressure_to_pa,
    ingest_nasa_anemometry_zip,
    parse_tecplot_anemometry_dat,
    sensors_to_thermal_pinn_tensors,
    split_sensors_by_x_plane,
)


def test_unit_conversions_and_invalid_units_rejected():
    assert np.allclose(convert_pressure_to_pa([14.4], "psia"), [14.4 * PSIA_TO_PA])
    assert np.allclose(convert_pressure_to_pa([101.3], "kPa"), [101300.0])
    assert np.allclose(convert_density_to_kg_m3([0.071], "lbm/ft^3"), [0.071 * LBM_FT3_TO_KG_M3])

    with pytest.raises(ValueError, match="Unsupported pressure unit"):
        convert_pressure_to_pa([14.4], "bar")
    with pytest.raises(ValueError, match="Unsupported density unit"):
        convert_density_to_kg_m3([1.2], "g/cm^3")


def test_malformed_tecplot_input_raises():
    with pytest.raises(ValueError, match="Failed to parse"):
        parse_tecplot_anemometry_dat(b"NOT A TECPLOT FILE\ngarbage\n")


def test_real_nasa_anemometry_ingestion_offsets_and_split():
    zp = ROOT / "Anemometry_data.zip"
    if not zp.exists():
        pytest.skip("Anemometry_data.zip not present")

    df, report = ingest_nasa_anemometry_zip(zp)
    assert report["provenance"] == "real_sensor"
    assert report["total_rows"] == 10995
    assert df["provenance"].eq("real_sensor").all()
    assert df["coordinate_frame"].eq("piv_XYZ_over_D").all()
    assert df["theta_uncertainty_reported"].eq(False).all()  # never fabricated!

    # Per-file wire offset preserved distinctly
    br1_xp = df[df["source_file"] == "xTprobe xplanes BR=1 - website.dat"]
    br2_xp = df[df["source_file"] == "xTprobe xplanes BR=2 - website.dat"]
    assert abs(float(br1_xp["wire_offset_D"].mean()) - 0.0500) < 0.002
    assert abs(float(br2_xp["wire_offset_D"].mean()) - 0.1333) < 0.002

    # SI ranges physically realistic for atmospheric air
    assert df["Ps_Pa"].between(9.5e4, 1.05e5).all()
    assert df["rho_kg_m3"].between(0.95, 1.25).all()

    # Spatial split zero leakage
    tr, te, smeta = split_sensors_by_x_plane(df, 3.8, 4.2)
    assert smeta["duplicate_coord_overlap"] == 0
    assert smeta["test_rows"] == 1290
    assert smeta["train_rows"] == 9705

    # Scaler fit strictly on train only & tensor conversion
    scaler = SensorScaler().fit(tr)
    assert abs(float(scaler.transform_theta(tr["theta"]).mean())) < 1e-10
    with pytest.raises(RuntimeError):
        SensorScaler().transform_theta([0.1, 0.2])

    tensors = sensors_to_thermal_pinn_tensors(te.head(16))
    assert tensors["xyz"].shape == (16, 3)
    assert tensors["br"].shape == (16,)
    assert tensors["theta"].shape == (16,)
    assert torch.all(torch.isfinite(tensors["theta"]))


def test_missing_archive_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        ingest_nasa_anemometry_zip(tmp_path / "missing.zip")
