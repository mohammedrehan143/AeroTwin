"""Stage 3 verification tests: sensor schema, provenance gate, cleaning, and weighted loss."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.sensor_pipeline import (  # noqa: E402
    sensors_to_tensors,
    uncertainty_weighted_sensor_loss,
    validate_and_clean_sensors,
)


def _sample_synthetic_df() -> pd.DataFrame:
    return pd.DataFrame([
        {"sensor_id": "S1", "blade_row": "Stator_1", "x_m": 6.32, "y_m": -0.02, "z_m": 0.34, "temperature_K": 1580.0, "timestamp_s": 0.0, "provenance": "synthetic_test", "temp_uncertainty_K": 1.0},
        {"sensor_id": "S2", "blade_row": "Stator_1", "x_m": 6.32, "y_m": -0.02, "z_m": 0.35, "temperature_K": 1582.0, "timestamp_s": 0.0, "provenance": "synthetic_test", "temp_uncertainty_K": 2.0},
        {"sensor_id": "S3", "blade_row": "Stator_1", "x_m": 6.32, "y_m": -0.02, "z_m": 0.36, "temperature_K": 1581.0, "timestamp_s": 0.0, "provenance": "synthetic_test", "temp_uncertainty_K": 2.0},
        {"sensor_id": "S4", "blade_row": "Stator_1", "x_m": 6.32, "y_m": -0.02, "z_m": 0.37, "temperature_K": 1583.0, "timestamp_s": 0.0, "provenance": "synthetic_test", "temp_uncertainty_K": 2.0},
        {"sensor_id": "S5", "blade_row": "Stator_1", "x_m": 6.32, "y_m": -0.02, "z_m": 0.38, "temperature_K": 1581.5, "timestamp_s": 0.0, "provenance": "synthetic_test", "temp_uncertainty_K": 2.0},
        # MAD outlier (physically plausible but anomalous vs row median)
        {"sensor_id": "S6", "blade_row": "Stator_1", "x_m": 6.32, "y_m": -0.02, "z_m": 0.39, "temperature_K": 1750.0, "timestamp_s": 0.0, "provenance": "synthetic_test", "temp_uncertainty_K": 2.0},
        # Duplicate of S1 @ t=0.0
        {"sensor_id": "S1", "blade_row": "Stator_1", "x_m": 6.32, "y_m": -0.02, "z_m": 0.34, "temperature_K": 1580.5, "timestamp_s": 0.0, "provenance": "synthetic_test", "temp_uncertainty_K": 1.0},
        # Out-of-range temperature
        {"sensor_id": "S7", "blade_row": "Stator_1", "x_m": 6.32, "y_m": -0.02, "z_m": 0.34, "temperature_K": 9999.0, "timestamp_s": 0.0, "provenance": "synthetic_test", "temp_uncertainty_K": 1.0},
        # Missing NaN coordinate
        {"sensor_id": "S8", "blade_row": "Stator_1", "x_m": np.nan, "y_m": -0.02, "z_m": 0.34, "temperature_K": 1580.0, "timestamp_s": 0.0, "provenance": "synthetic_test", "temp_uncertainty_K": 1.0},
        # Invalid provenance
        {"sensor_id": "S9", "blade_row": "Stator_1", "x_m": 6.32, "y_m": -0.02, "z_m": 0.34, "temperature_K": 1580.0, "timestamp_s": 0.0, "provenance": "unknown_source", "temp_uncertainty_K": 1.0},
    ])


def test_sensor_cleaning_dedup_range_and_outlier_flagging():
    clean, stats = validate_and_clean_sensors(_sample_synthetic_df())
    assert stats["input_rows"] == 10
    assert stats["dropped_invalid_provenance"] == 1
    assert stats["dropped_missing_or_nonfinite"] == 1
    assert stats["dropped_out_of_range"] == 1
    assert stats["dropped_duplicates"] == 1
    assert stats["flagged_outliers"] == 1
    assert stats["output_rows"] == 6
    assert bool(clean.loc[clean["sensor_id"] == "S6", "is_outlier"].iloc[0]) is True

    tensors = sensors_to_tensors(clean, exclude_outliers=True)
    assert tensors["coords"].shape == (5, 4)


def test_provenance_gate_rejects_cfd_and_synthetic_as_real():
    with pytest.raises(ValueError, match="require_real_sensors=True"):
        validate_and_clean_sensors(_sample_synthetic_df(), require_real_sensors=True)

    csv_path = ROOT / "data" / "processed" / "eee_hpt_airfoil_surface_clean.csv"
    if csv_path.exists():
        cfd_df = pd.read_csv(csv_path).head(10).copy()
        cfd_df["sensor_id"] = [f"CFD_{i}" for i in range(len(cfd_df))]
        cfd_df["temperature_K"] = cfd_df["T_K"]
        cfd_df["timestamp_s"] = cfd_df["t_s"]
        cfd_df["provenance"] = "cfd_reference"
        with pytest.raises(ValueError, match="cfd_reference"):
            validate_and_clean_sensors(cfd_df, require_real_sensors=True)


def test_uncertainty_weighted_sensor_loss():
    t_obs = torch.tensor([1500.0, 1500.0])
    t_pred = torch.tensor([1502.0, 1502.0], requires_grad=True)
    sigma = torch.tensor([1.0, 2.0])
    # ((2/1)^2 + (2/2)^2) / 2 = (4 + 1) / 2 = 2.5
    loss = uncertainty_weighted_sensor_loss(t_pred, t_obs, sigma)
    assert abs(float(loss.item()) - 2.5) < 1e-6
    loss.backward()
    assert t_pred.grad is not None
    # Higher precision sensor (sigma=1) has 4x stronger gradient than sigma=2
    assert abs(float(t_pred.grad[0].item()) / float(t_pred.grad[1].item()) - 4.0) < 1e-5
