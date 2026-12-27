# AeroTwin — Stage 3: Real Sensor Data Integration Report

> **Overall Stage 3 Verdict: PARTIAL** *(Software pipeline, provenance gates, imperial→SI conversions, per-file wire offsets, train-only scaling, leakage-free splitting, sensor-to-PINN tensor interface, and unit tests all **PASS** on **`10,995` real NASA flat-plate Anemometry measurements**. **BLOCKED** for per-point hardware calibration uncertainties/timestamps, dimensional reference constants (`D, Uinf, Tinf, Tcool`), and rotating **EEE-HPT** blade-mounted thermocouple data.)*

---

## 1. Repository Audit Summary

| Component | Status | File |
|---|---|---|
| Core SI sensor schema, provenance gate, dedup, MAD outlier flag, inverse-variance loss | **PASS** (existing, preserved) | [src/data/sensor_pipeline.py](file:///D:/agy/AeroTwin/src/data/sensor_pipeline.py) |
| Real NASA Anemometry adapter (`BR=1 & BR=2`), unit conversion (`psia→Pa`, `lbm/ft³→kg/m³`), per-file wire offsets, `SensorScaler`, spatial-plane splitter, Thermal PINN tensor interface | **PASS** (new in Stage 3) | [src/data/nasa_sensor_adapter.py](file:///D:/agy/AeroTwin/src/data/nasa_sensor_adapter.py) |
| Reproducible Stage 3 audit & hash-preservation runner | **PASS** (new in Stage 3) | [validation/run_stage3_sensor_pipeline.py](file:///D:/agy/AeroTwin/validation/run_stage3_sensor_pipeline.py) |
| Automated unit tests (malformed inputs, invalid units, wire offsets, zero leakage, scaling, provenance) | **PASS** | [tests/test_stage3_sensors.py](file:///D:/agy/AeroTwin/tests/test_stage3_sensors.py), [tests/test_stage3_sensor_adapter.py](file:///D:/agy/AeroTwin/tests/test_stage3_sensor_adapter.py) |

---

## 2. Measured vs. Derived vs. Unavailable Fields

- **Real hardware measurements (`provenance = "real_sensor"`):** `Anemometry_data.zip` — `10,995` xT-probe observations (`BR=1` centerline `1,048`, `BR=2` centerline `1,582`, `BR=1` xplanes `3,680`, `BR=2` xplanes `4,685`). Raw fields: `x/D, y/D, z/D, z/D_temperature, u/Uinf, v/Uinf, w/Uinf, theta, rho [lbm/ft³], Ps [psia], Pt [psia]`.
- **Derived fields (explicitly tagged `is_derived_SI = True`):**
  - `Ps_Pa`, `Pt_Pa` (`× 6894.757293168`)
  - `rho_kg_m3` (`× 16.01846337396`)
  - Transformed `(X_piv, Y_piv, Z_piv)_thermal = (x, z_temp, +y)_Anem` with verified per-file wire offsets **`+0.1333 D`** (`BR=1/2` centerline, `BR=2` xplanes) and **`+0.0500 D`** (`BR=1` xplanes).
- **Unavailable / NOT fabricated:**
  - Dimensional constants `D [m]`, `Uinf [m/s]`, `Tinf [K]`, `Tcool [K]`
  - Per-point hardware calibration uncertainty (`theta_uncertainty_reported = False`)
  - Real acquisition timestamps (`sensor_timestamp_s`)
  - Rotating **EEE-HPT** blade-mounted thermocouple/pressure-tap sensor readings

---

## 3. Requirement-by-Requirement Verdicts

| Stage 3 Requirement | Verdict | Evidence |
|---|---|---|
| Sensor data ingestion & strict schema validation | **PASS** | `ingest_nasa_anemometry_zip()` + `validate_and_clean_sensors()` |
| Data cleaning, missing/non-finite & outlier flagging | **PASS** | Non-destructive MAD outlier flagging + finite/range/duplicate checks |
| Coordinate-system & unit consistency | **PASS** | Rejects unsupported units (`bar`, `g/cm³`); verifies per-file `z/D_temperature - z/D` offset |
| Calibration & train-only normalization | **PASS** *(scaling)* / **BLOCKED** *(hardware cal certs)* | `SensorScaler` fits strictly on training rows only; no fabricated calibration constants |
| Sensor-to-model PyTorch tensor interface | **PASS** | `sensors_to_tensors()` & `sensors_to_thermal_pinn_tensors()` |
| Provenance & metadata tracking | **PASS** | Hard `require_real_sensors=True` gate blocks `cfd_reference` / `synthetic_test` |
| Independent validation on real sensors | **PASS** *(flat-plate `theta`)* | Linked to Stage 2 LOPO `X/D = 3.0, 4.0, 6.0` (`R² = +0.912..+0.947` across `4,328` held-out obs) |
| Hardware timestamps & uncertainty specs | **BLOCKED** | Absent from NASA website ASCII `.dat` exports |
| Rotating EEE-HPT blade-mounted sensors | **BLOCKED** | No real hardware HPT sensor dataset exists in repository |

---

## 4. Preserved Stage 2 Checkpoints (SHA-256 Verified Unchanged)

All 6 Stage 2 checkpoints are untouched and recorded in [stage3_sensor_audit_report.json](file:///D:/agy/AeroTwin/results/stage3_sensors/stage3_sensor_audit_report.json):
- `piv_3d_br1_fourier_pinn_v2.pt` — `29a868d5898ecc4a`
- `cross_br_fourier_pinn_br1_only.pt` — `635f8a470e65c5ff`
- `br_conditioned_fourier_pinn_3d.pt` — `8bcc2dcf4e860387`
- `thermal_adv_diff_pinn_v1.pt` — `a2911b4202a4484e`
- `thermal_lopo_X3_holdout.pt` — `c6a1a698e6b89d57`
- `thermal_lopo_X6_holdout.pt` — `0733b4d8465a8394`
