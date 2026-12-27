# AeroTwin — Stage 4: Three-Dimensional Solid Blade Thermal Modelling & CHT

> [!IMPORTANT]
> **Updated by gap-closure audit:** See [STAGE4_SOLID_THERMAL.md](file:///D:/agy/AeroTwin/docs/STAGE4_SOLID_THERMAL.md) and [stage4_completion_report.json](file:///D:/agy/AeroTwin/results/stage4_solid_thermal/stage4_completion_report.json) for the repaired exact blade shell volumes (96 inverted cap faces per row fixed via BFS half-edge consistency), generated 3D `.vtk` tetrahedral meshes, `Rotor_1` refinement convergence, well-posed 3D Robin BC benchmark (`MAE = 0.228 K`), and verified `NASA-CR-167955` alloy identities (`MA754`, `René 150`, `René 80`, `MAR-M-509`).

> **Overall Stage 4 Verdict: PARTIAL** *(Watertight NASA `EEE-HPT` blade shell ingestion, ray-cast interior solid-domain sampler, temperature-dependent `k_s(T)` conduction PDE, and **two-way analytical 400:1 CHT benchmark** all **PASS**. **BLOCKED** for real rotating `EEE-HPT` solid-blade thermal & CHT validation due to missing volumetric tetrahedral mesh, verified alloy property tables, and non-adiabatic cooling/CHT boundary conditions.)*

---

## 1. Coupling Terminology (Strict Scientific Distinction)

| Coupling Level | Definition | Status in AeroTwin |
|---|---|---|
| **One-way thermal coupling** | Frozen fluid velocity/temperature drives solid or thermal solver without feedback | **Implemented & experimentally validated** in Stage 2 (`thermal_pinn_v1` + LOPO on NASA flat-plate rig) |
| **Two-way conjugate heat transfer (CHT)** | Fluid & solid temperature fields updated simultaneously enforcing $T_f = T_s$ and $-k_f \nabla T_f \cdot \mathbf{n} = -k_s \nabla T_s \cdot \mathbf{n}$ | **Implemented & analytically verified** (`400:1` stiff composite-slab benchmark in Stage 4) |
| **Experimentally / FEA-validated rotating blade CHT** | Two-way CHT validated against real non-adiabatic turbine blade measurements or reference CHT simulation | **BLOCKED** (missing solid tet mesh, alloy properties, cooling-hole BCs, and reference data) |

---

## 2. NASA `EEE-HPT` Watertight Blade Shell Audit (`data/processed/turbine_assembly_cache.json`)

`EEE_Files.zip` contains **surface CAD only** (`hpt.STL`, `8 .igs`, `1 .step`, `1 .sldprt`) — **zero** solid tetrahedral volume meshes (`.vtk`, `.msh`, `.cgns`, `.cas`). Using the closed solid-capped NASA `EEE-HPT` blade shells, [src/geometry/solid_blade_mesh.py](file:///D:/agy/AeroTwin/src/geometry/solid_blade_mesh.py) verified **100% watertight 2-manifold geometry** (`boundary_edges = 0`, `nonmanifold_edges = 0`):

| Blade Row | Verts | Tris | Watertight? | Volume [mm³] | Surface Area [mm²] | Interior Points Sampled | Gas Surface `T` [K] |
|---|---:|---:|---|---:|---:|---:|---|
| `Stator_1` | `818` | `1,632` | **Yes** | `7,415.6` | `7,190.4` | `200` *(geometry only)* | `1570.2–1588.2` |
| `Rotor_1` | `818` | `1,632` | **Yes** | `3,086.5` | `4,245.1` | `200` *(geometry only)* | `1413.8–1564.0` |
| `Stator_2` | `818` | `1,632` | **Yes** | `11,044.2` | `11,479.7` | `200` *(geometry only)* | `1297.0–1326.9` |
| `Rotor_2` | `818` | `1,632` | **Yes** | `4,806.8` | `6,605.1` | `200` *(geometry only)* | `1166.0–1364.9` |

*(No internal solid temperatures or alloy labels exist at these interior points; none were fabricated.)*

---

## 3. Temperature-Dependent Conduction & Two-Way CHT Benchmark

Implemented in [src/models/solid_cht_pinn.py](file:///D:/agy/AeroTwin/src/models/solid_cht_pinn.py) alongside preserved [src/physics/solid_thermal.py](file:///D:/agy/AeroTwin/src/physics/solid_thermal.py):
- **Variable conductivity:** $k_s(T) = k_0(1 + k_{\text{slope}}(T - T_{\text{ref}}))$, full divergence $\nabla\cdot(k_s(T)\nabla T_s) = k_s(T)\nabla^2 T_s + k_s'(T)|\nabla T_s|^2$ verified against exact nonlinear closed-form solution (`max |residual| < 1e-11`).
- **Two-way analytical composite-slab CHT (`k_s / k_f = 400:1`, `T_hot = 1500 K`, `T_cold = 1000 K`):**
  - Provenance: **`analytical_composite_slab_benchmark_NOT_NASA_solid_data`**.
  - Total loss: **`9.3684 → 0.000313`** (`800` Adam epochs, `39.91 s` CPU).
  - Exact heat flux: `2,493.77 W/m²` | Exact interface `T`: `1001.25 K`.
  - Predicted interface `T`: fluid `1000.82 K`, solid `1001.45 K` (**`ΔT_int = 0.628 K`**, `0.13%` of span).
  - **`fluid_mae_K = 1.027 K`**, **`solid_mae_K = 0.103 K`**.

---

## 4. Requirement-by-Requirement Verdict

| Stage 4 Requirement | Verdict | Evidence |
|---|---|---|
| Watertight blade-shell ingestion & interior solid sampler | **PASS** | All 4 NASA `EEE-HPT` rows `watertight=True`, `800` interior coords sampled |
| Material property validation & `k_s(T)` conduction PDE | **PASS** | Exact nonlinear analytical solution `< 1e-11` |
| Two-way CHT interface continuity (analytical benchmark) | **PASS** | `400:1` stiff composite slab: `ΔT_int = 0.628 K`, `solid MAE = 0.103 K` |
| NASA `EEE-HPT` volumetric tetrahedral solid mesh | **BLOCKED** | `EEE_Files.zip` contains surface CAD only |
| Verified blade alloy properties & internal cooling BCs | **BLOCKED** | Absent from NASA archives |
| Experimentally / FEA-validated rotating turbine-blade CHT | **BLOCKED** | Requires real non-adiabatic CHT/FEA reference |

---

## 5. Artifacts, Tests & Preservation
- Tests: `tests/test_stage4_solid_blade_cht.py` + `tests/test_stage4_solid_thermal.py` → **`7 passed in 18.47s`**.
- Report & plot: [stage4_solid_cht_report.json](file:///D:/agy/AeroTwin/results/stage4_solid_thermal/stage4_solid_cht_report.json), [two_way_cht_analytical_slab.png](file:///D:/agy/AeroTwin/results/stage4_solid_thermal/plots/two_way_cht_analytical_slab.png).
- **All 6 Stage 2 checkpoints verified SHA-256 unchanged.**
