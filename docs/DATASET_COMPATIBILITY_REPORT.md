# AeroTwin — Dataset Compatibility & Scientific Provenance Report

> **Core Integrity Principle:** The datasets in `D:\agy\AeroTwin` originate from **three distinct physical geometries** plus one scanned PDF document. They must **never** be merged into a single artificial turbine dataset, and simulation/synthetic data must never be labelled as real sensor measurements.

---

## 1. Inventory of Discovered Datasets & Documents (Deep-Audited)

| Asset | Size | Provenance | Geometry | Format & Verified Grid | Role in AeroTwin |
|---|---:|---|---|---|---|
| **`PIV_data.zip`** | `91.07 MB` | **Real Experimental (NASA)** | Flat plate, 3 heated inclined film-cooling jets (`BR=1, 2`) | 2 ASCII `.dat` (`74.3 MB` each), **`25 × 72 × 140 = 252,000` voxels (`100%` valid, `NUM=101..400`)** | **Primary GENUINE 3D volumetric experimental velocity dataset** (`U, V, W`, vorticity, Reynolds stresses) |
| **`Anemometry_data.zip`** | `1.90 MB` | **Real Experimental (NASA)** | Flat plate, 3 heated inclined film-cooling jets (`BR=1, 2`) | Centerline (`1,048 × 24`) + 5 cross-planes (`x/D = 2, 3, 4, 6, 10`) | Real experimental velocity + **`theta`, `rho`, `Pt`, `Ps`**, turbulent heat flux (same rig as `PIV` & `IR`!) |
| **`IR_data.zip`** | `34.07 MB` | **Real Experimental (NASA)** | Flat plate, 3 heated inclined film-cooling jets (`BR=1, 2`) | 2 ASCII `.dat` (`307,200` surface nodes) + `.xlsx` | Real experimental wall surface `T_IR`, `eta_IR` (same rig as `PIV` & `Anemometry`!) |
| **`EEE-HPT-2_Stage.zip`** / `eee_hpt_airfoil_surface_clean.csv` | `135.8 MB` / `6.77 MB` | **CFD Simulation** | Rotating 2-stage HPT (`S1, R1, S2, R2`) | Tecplot `#!TDV112` / CSV (`20,992` surface nodes) | **Primary 3D rotating HPT surface geometry & steady-state CFD `StaticTemperature[K]` surrogate** |
| **`EEE_Files.zip`** | `380.4 MB` | **CAD / Fluid Mesh Diagnostics** | Rotating 2-stage HPT | STL, IGES, AGF, diagnostics | No solid-blade volumetric mesh or alloy properties |
| **`SPLEEN_HighSpeedTurbineCascade_Database_v1.zip`** | `95.63 MB` | **Real Experimental (VKI Clean Sky 2)** | High-speed LPT **linear cascade** (`SPLEEN C1`) | `1,827` `.xlsx`, `88` `.txt`, `10` `.pdf`, CAD | Independent cascade blade/endwall/plane pressure & hot-film database (`Ps/P01`, Kulite, CTA) |
| **`19930013870.pdf`** | `11.46 MB` (`217` pp.) | **Scanned PDF Document** | Historical NASA report | Image-only PDF (`0` chars on sampled pages `1, 6, 11, 51, 101, 151, 211`) | **Not a numerical dataset** (documentation only; requires OCR + manual verification) |

---

## 2. CRITICAL Coordinate Axis Convention Warning (`PIV` vs `Anemometry`)

Direct profile inspection proved a **Y ↔ Z axis swap** between `PIV_data.zip` and `Anemometry_data.zip` on the same physical rig:

| Physical Direction | `PIV_data.zip` Column & Range | `Anemometry_data.zip` Column & Range |
|---|---|---|
| Streamwise | **`X/D`** (`-1.997` to `+7.336`, `25` planes) | **`x/D`** (`-1.333` to `+10.000`) |
| Wall-Normal | **`Y/D`** (`+0.017` to `+5.309`, `72` pts) | **`z/D`** (`+0.133` to `+2.667` / `3.733`) |
| Spanwise | **`Z/D`** (`-5.186` to `+5.175`, `140` pts) | **`y/D`** (`0` centerline; `-1.942` to `+1.817` xplanes) |

Never merge or compare `PIV` and `Anemometry` coordinates without applying the explicit axis permutation `(X_piv, Y_piv, Z_piv) ↔ (x_anem, z_anem, ±y_anem)` and verifying velocity sign symmetry!

---

## 3. Variable-Level Compatibility Matrix

| Dataset | Dim | `(u,v,w)` | `p` | `rho` | `T` | Reynolds Stress | Time-Resolved? | Rotating HPT? |
|---|---|---|---|---|---|---|---|---|
| **`PIV_data.zip` (`BR=1,2`)** | **3D Volume (`25×72×140`)** | **YES (`U,V,W/Uinf`)** | NO | NO | NO | **YES (3 components)** | Mean + stats | NO (flat plate) |
| **`Anemometry_data.zip`** | 2D centerline + 5 planes | YES (`u,v,w/Uinf`) | `Pt, Ps` | **YES** | **`theta`** | YES (`u'v', u'w'`) | Mean + stats | NO (flat plate) |
| **`IR_data.zip`** | 2D Surface | NO | NO | NO | **`T_IR, eta_IR`** | NO | Mean contour | NO (flat plate) |
| **`EEE-HPT-2_Stage.zip`** | 2D Airfoil Surface | NO (`WallVel=0`) | `P_Pa` | NO | `T_K` *(gas, `WallT=0`)* | NO | NO (`sol_time=0`) | YES (surface CFD only) |
| **`SPLEEN` Cascade** | Surface + traverse planes | Angle/pressure probes | **`Ps/P01`** | NO | Check CTA/ref | NO | Fast-response `FR` | NO (linear LPT) |
| **`19930013870.pdf`** | None | NO | NO | NO | NO | NO | NO | Documentation only |

---

## 4. Real Experimental 3D Divergence Check (`PIV 3hole BR=1_Blk`)

Computed via centered finite differences across all **`222,180` valid interior stencils** of the `25 × 72 × 140` real PIV grid:
- `mean |∂U*/∂X* + ∂V*/∂Y* + ∂W*/∂Z*| = 0.0747`
- **`median |div_3d| = 0.0132`** *(remarkably tight incompressible mass balance in bulk flow!)*
- `P95 |div_3d| = 0.4026` *(concentrated near jet core due to heated thermal expansion & `ΔX/D = 0.333` finite-difference spacing)*
- Individual term magnitudes: `mean |dU/dX| = 0.0169`, `mean |dV/dY| = 0.0300`, `mean |dW/dZ| = 0.0497`.

### `BR=2` Grid Compatibility & Divergence Check (`PIV 3hole BR=2_Blk`)
- **Exact grid match:** `(252,000, 22)`, `100%` valid (`NUM=112..400`), **`max |BR1_xyz - BR2_xyz| = 0.0`**.
- **Velocity regime shift (`BR=1 → BR=2`):** `max U/Uinf`: `1.666 → 3.028` (`std 0.135 → 0.258`); `max V/Uinf`: `0.639 → 1.411` (`std 0.045 → 0.134`); `W/Uinf std`: `0.046 → 0.075`.
- **Real experimental `BR=2` 3D divergence** (`222,180` stencils): `mean = 0.1570`, `median = 0.0254`, `P95 = 0.7923` (~`2×` `BR=1`).

---

## 5. Best 3D Dataset Selection & Remaining Blockers

- **Best existing 3D dataset for Stage 2:** **`PIV_data.zip` (`BR=1`, `252,000` real 3D experimental voxels)** — genuinely volumetric, 100% valid, all 3 velocity components + Reynolds stresses. Enables **true full 3D continuity** and **latent-pressure 3D steady momentum** validation.
- **Exact remaining blockers for full turbine-blade Stage 2 → Stage 5:**
  1. Dimensional reference constants (`D, Uinf, Tinf, Tcool`) to convert `PIV`/`Anemometry`/`IR` into SI units.
  2. **Volumetric 3D CFD/experimental flow + temperature** inside the **rotating NASA EEE-HPT blade passages** (the flat-plate film-cooling rig does not validate a rotating turbine).
  3. **Solid-blade tetrahedral mesh**, verified **alloy thermal & mechanical properties**, non-adiabatic CHT BCs, and an **independent FEA stress reference**.
