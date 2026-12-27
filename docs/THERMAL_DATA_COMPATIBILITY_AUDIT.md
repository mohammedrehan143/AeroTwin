# AeroTwin Stage 2 — NASA Experimental Thermal Data Compatibility Audit

> **Audit Verdict: PARTIAL** — `Anemometry_data.zip` and `PIV_data.zip` are **confirmed to represent the same NASA 3-hole flat-plate heated inclined film-cooling rig** (`BR=1` & `BR=2`, `r = +0.780` to `+0.967` on `U/Uinf` across `2,520–3,118` overlapping points) with thermodynamically consistent `rho` vs `theta` (`R² = 0.880–0.957`, implied `T_pl / T_inf ≈ 1.15`). However, **sparse planar coverage**, **a `z/D_temperature` wire offset (`+0.1333 D` / `+0.0500 D`)**, **PIV-vs-anemometry velocity-bias differences**, **missing dimensional reference constants (`D, Uinf, Tinf, Tcool`)**, and **missing solid-domain data** prevent claiming full 3D CHT or exact bias-free fusion.

---

## 1. Preserved Checkpoints (SHA-256 Verified Unchanged)

- `results/fluid_thermal_pinn/piv_3d_br1/piv_3d_br1_fourier_pinn_v2.pt` — `29a868d5898ecc4a`
- `results/fluid_thermal_pinn/cross_br_generalization/cross_br_fourier_pinn_br1_only.pt` — `635f8a470e65c5ff`
- `results/fluid_thermal_pinn/br_conditioned/br_conditioned_fourier_pinn_3d.pt` — `8bcc2dcf4e860387`

No model was modified, retrained, or overwritten during this audit.

---

## 2. Anemometry Dataset Inventory (`Anemometry_data.zip`, `0` NaNs Across All Files)

| File Member | Rows | Vars | Zones | `x/D` Range | `y/D` (Spanwise) | `z/D` (Wall-Normal) | `z/D_temp - z/D` | `u/Uinf` Range | `theta` Range | `rho` [lbm/ft³] | `Ps` [psia] |
|---|---:|---:|---:|---|---|---|---|---|---|---|---|
| `xTprobe centerline BR=1 - website.dat` | `1,048` | `24` | `2` | `-1.333..10.0` | `0.0` | `0.133..2.667` | **`+0.1333 D`** | `0.451..1.782` | `-0.041..0.911` | `0.0633..0.0738` | `14.30..14.54` |
| `xTprobe centerline BR=2 - website.dat` | `1,582` | `24` | `2` | `-1.333..10.0` | `0.0` | `0.133..4.000` | **`+0.1333 D`** | `0.543..3.453` | `-0.044..0.930` | `0.0632..0.0739` | `14.24..14.64` |
| `xTprobe xplanes BR=1 - website.dat` | `3,680` | `23` | `10` | `2.0..10.0` (5 planes) | `-1.942..1.817` | `0.133..2.667` | **`+0.0500 D`** *(differs!)* | `0.701..1.958` | `-0.066..0.905` | `0.0627..0.0752` | `14.22..14.54` |
| `xTprobe xplanes BR=2 - website.dat` | `4,685` | `23` | `10` | `2.0..10.0` (5 planes) | `-1.942..1.792` | `0.133..3.733` | **`+0.1333 D`** | `0.673..3.404` | `-0.057..0.932` | `0.0630..0.0738` | `14.20..14.64` |

**Total Anemometry points:** **`10,995`** (`4,728` at `BR=1`, `6,267` at `BR=2`) — all `100%` finite (`0` NaNs). Also contains fluctuating quantities (`u', v', w', T', u'T', v'T', w'T', u'v', u'w'`), integral/dissipation length scales (`ILS/D, DLS/D`), and `Tu_2wire`.

---

## 3. Verified Coordinate Transformation & Quantitative `PIV ↔ Anemometry` Check

Testing both `Y ↔ Z` sign permutations by trilinearly interpolating 3D `PIV` directly onto `Anemometry` coordinates confirmed **`Z_piv = +y_anem, W_piv = +v_anem`** as the correct right-handed mapping:

$$(X_{\text{PIV}},\, Y_{\text{PIV}},\, Z_{\text{PIV}}) = (x_{\text{anem}},\, z_{\text{anem}},\, +y_{\text{anem}}), \qquad (U_{\text{PIV}},\, V_{\text{PIV}},\, W_{\text{PIV}}) = (u_{\text{anem}},\, w_{\text{anem}},\, +v_{\text{anem}})$$

**Separate temperature-wire coordinate (MUST use for `theta`!):**
$$(X_{\text{PIV}},\, Y_{\text{PIV}},\, Z_{\text{PIV}})_{\text{thermal}} = (x_{\text{anem}},\, z_{\text{temp,anem}},\, +y_{\text{anem}})$$
where `z_temp = z + 0.1333 D` on `BR=1/2` centerline and `BR=2` xplanes, **but `z + 0.0500 D` on `BR=1` xplanes**!

| Case | Sign Map | Overlap / Total | `U` Pearson `r` (MAE) | `V` Pearson `r` (MAE) | `W` Pearson `r` (MAE) |
|---|---|---:|---:|---:|---:|
| `BR=1` centerline | `Z=+y, W=+v` | `888 / 1,048` (`84.7%`) | **`+0.861`** (`0.115`) | `+0.565` (`0.078`) | `-0.147` (`0.020`) *(y=0 noise)* |
| `BR=1` xplanes | **`Z=+y, W=+v`** | `2,520 / 3,680` (`68.5%`) | **`+0.780`** (`0.087`) | `+0.551` (`0.063`) | **`+0.631`** (`0.046`) |
| `BR=1` xplanes | `Z=-y, W=-v` | `2,520 / 3,680` (`68.5%`) | `+0.732` (`0.095`) | `+0.575` (`0.060`) | `+0.626` (`0.042`) |
| `BR=2` centerline | `Z=+y, W=+v` | `1,042 / 1,582` (`65.9%`) | **`+0.967`** (`0.158`) | `+0.598` (`0.151`) | `+0.082` (`0.037`) *(y=0 noise)* |
| `BR=2` xplanes | **`Z=+y, W=+v`** | `3,118 / 4,685` (`66.6%`) | **`+0.941`** (`0.158`) | **`+0.664`** (`0.130`) | **`+0.676`** (`0.075`) |
| `BR=2` xplanes | `Z=-y, W=-v` | `3,118 / 4,685` (`66.6%`) | `+0.919` (`0.174`) | `+0.657` (`0.130`) | `+0.657` (`0.073`) |

> **Important Cross-Instrument Discrepancy:** Strong correlation (`r = +0.78..+0.97`) proves both datasets measure the **same physical flow**, **but** MAE (`0.087–0.158`) and peak `u/Uinf` (`3.45` in `BR=2` Anemometry vs `3.03` in `BR=2` PIV) show **real instrument/spatial-averaging/heating differences**. Do **not** blindly pool `Anemometry` and `PIV` velocities without flagging instrument provenance.

---

## 4. Thermodynamic Consistency Check (`1/rho` vs `theta`)

Because static pressure is nearly constant atmospheric (`Ps ≈ 14.4 psia`, relative span `1.67%–2.77%`), ideal-gas law $1/\rho \propto T$ requires $1/\rho$ to be **linear in $\theta = (T - T_\infty)/(T_{pl} - T_\infty)$**:

- **`BR=1` centerline:** `1/rho = 13.7743 + 2.0929 * theta` → **`R² = 0.9568`**, implied **`T_pl / T_inf = 1.1519`**.
- **`BR=2` centerline:** `1/rho = 13.7083 + 2.0394 * theta` → **`R² = 0.8798`**, implied **`T_pl / T_inf = 1.1488`**.

Both blowing ratios exhibit consistent heating (`T_pl / T_inf ≈ 1.15`) and low-Mach imperial density units (`lbm/ft³`, `~0.071` = ambient air at `~70°F`, `14.4 psia`).

---

## 5. Compatibility Matrix

| Variable | PIV (`252k`/BR) | Anemometry (`4.7k–6.3k`/BR) | Compatible? | Classification & Evidence |
|---|---|---|---|---|
| **Velocity `(U,V,W/Uinf)`** | 3D volume | Sparse centerline + 5 planes | **Partial (instrument bias)** | `AVAILABLE` / `REQUIRES TRANSFORMATION` — `r = +0.78..+0.97`, MAE `0.087–0.158` |
| **Temperature `theta`** | Missing | Centerline + 5 planes | **Sparse only** | `PARTIALLY AVAILABLE` — normalized `theta`; use **`z/D_temperature`!** |
| **Density `rho`** | Missing | Centerline + 5 planes (`lbm/ft³`) | **Sparse only** | `PARTIALLY AVAILABLE` — consistent with `theta` (`R² = 0.88–0.96`) |
| **Pressure `Ps, Pt`** | Missing | `psia` (`Ps ≈ 14.4`, `Pt-Ps ≈ 0.01`) | **Weak constraint** | `PARTIALLY AVAILABLE` — near-constant low-Mach atmospheric |
| **Coordinates** | `(X, Y_wall, Z_span)` | `(x, y_span, z_wall)` | **After permutation** | `REQUIRES TRANSFORMATION` — `(x, z, +y)` & separate `z_temp` |
| **Blowing ratio `BR`** | `BR=1, BR=2` | `BR=1, BR=2` | **Yes** | `AVAILABLE` — exact match (`T_pl/T_inf ≈ 1.15` in both) |
| **Geometry** | 3-hole flat plate | 3-hole flat plate | **Yes** | `AVAILABLE` — same rig; **NOT** rotating EEE-HPT |
| **Boundary conditions** | Wall `Y/D=0.017` | `IR_data.zip` has wall `eta_IR` | **Incomplete** | `PARTIALLY AVAILABLE` — no verified dimensional `D, Uinf, Tinf, Tcool`, no solid domain |

---

## 6. Recommended Thermal PINN Formulation & Next Milestone

1. **Recommended architecture:** Use the **frozen/verified `BR_Conditioned_PINN` 3D velocity field** $\mathbf{u}^*(X, Y, Z, BR)$ (or soft-coupled) to advect a **new dimensionless 3D scalar temperature network** $\theta_\phi(X, Y, Z, BR)$ trained on **`Anemometry` `theta` (at exact `z/D_temperature`!)** + optional **`IR_data.zip` wall `eta_IR` BC**, penalized by the dimensionless steady advection–diffusion equation:
   $$u^*\frac{\partial\theta_\phi}{\partial X^*} + v^*\frac{\partial\theta_\phi}{\partial Y^*} + w^*\frac{\partial\theta_\phi}{\partial Z^*} - \frac{1}{\mathrm{Pe}_{\mathrm{eff}}}\nabla^{*2}\theta_\phi = 0$$
2. **Clearly separate measured vs. inferred:** `theta` is sparse experimental observation; `u*, v*, w*` come from the verified 3D PIV PINN; `Pe_eff` is a learned/calibrated turbulent closure (not molecular diffusivity). Do **not** claim CHT or solid-blade temperature.
3. **Missing experimental information:** Exact dimensional `D, Uinf, Tinf, Tcool`, intermediate `BR` measurements (e.g., `BR=1.5`), and full 3D volumetric temperature (`theta` is only on `1` centerline + `5` cross-planes, leaving ~95% of the `252k` volume unmeasured).

## 7. Generated Audit Plots
- [piv_anem_overlap_audit.png](file:///D:/agy/AeroTwin/results/fluid_thermal_pinn/thermal_compatibility_audit/piv_anem_overlap_audit.png)
- [piv_vs_anem_u_parity_br1.png](file:///D:/agy/AeroTwin/results/fluid_thermal_pinn/thermal_compatibility_audit/piv_vs_anem_u_parity_br1.png)

## 8. Final Scientific Verdict: **PARTIAL**
Integration of **Anemometry `theta` (at `z/D_temperature`)** with the **3D `PIV` velocity PINN** is scientifically **feasible** as a **one-way coupled dimensionless advection–diffusion film-cooling study** on the NASA flat-plate rig (`BR=1` & `BR=2`). It is **not** a bias-free velocity merge, **not** a full 3D thermally validated dataset, and **not** a conjugate heat-transfer or rotating turbine-blade validation.

> **Executed Update:** Completed in [validation/run_one_way_thermal_pinn.py](file:///D:/agy/AeroTwin/validation/run_one_way_thermal_pinn.py) (`results/fluid_thermal_pinn/thermal_pinn_v1/`): achieved held-out `X/D ∈ [3.8, 4.2]` **`R² = +0.9403` (`BR=1`, `3.02×` lower RMSE vs IDW)** and **`R² = +0.9353` (`BR=2`, `2.69×` lower RMSE vs IDW)** using exact per-file `z/D_temperature` offsets and bit-exact frozen `BR_Conditioned_PINN` velocities.
