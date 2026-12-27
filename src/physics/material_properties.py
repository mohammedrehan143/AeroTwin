"""Stage 4 — Authoritative NASA CR-167955 Alloy Provenance & Material Property Models.

Separates strictly:
  1. Verified NASA CR-167955 (GE, June 1982) alloy identifications, processing forms,
     isotropy flags, and design operating/cooling boundary conditions extracted directly
     from EEE_Files.zip/NASA_reports/NASA-CR-167955_EEE_HPT_GE_1982.pdf and
     EEE-HPT-2_Stage.zip/ads_results/blade*.agf.
  2. Verified NASA CR-167955 numerical thermal property values (only Zirconia TBC
     k = 1.04 W/(m*C) is explicitly tabulated in NASA-CR-167955 p. 58).
  3. Configurable temperature-dependent material interpolation (`TabulatedMaterialModel`)
     supporting NumPy & differentiable PyTorch lookup. Any illustrative curve NOT
     extracted from NASA CR-167955 is explicitly labelled
     `illustrative_benchmark_assumption_NOT_nasa_alloy_table`.

NEVER fabricates alloy property tables or attributes textbook estimates to NASA.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


def celsius_to_kelvin(temp_c: float) -> float:
    return float(temp_c) + 273.15


def kelvin_to_celsius(temp_k: float) -> float:
    return float(temp_k) - 273.15


def mpa_to_pa(p_mpa: float) -> float:
    return float(p_mpa) * 1.0e6


def mm3_to_m3(vol_mm3: float) -> float:
    return float(vol_mm3) * 1.0e-9


# Verified alloy identifications directly from NASA-CR-167955 (GE, June 1982)
EEE_HPT_VERIFIED_ALLOYS: dict[str, dict[str, Any]] = {
    "Stator_1": {
        "component": "Stage 1 Nozzle Vanes (46 vanes)",
        "airfoil_alloy": "MA754",
        "band_alloy": "MAR-M-509",
        "processing_form": "Extruded ODS (Ni-Cr-Y2O3) airfoil; cast band",
        "isotropy": "orthotropic",
        "source": "NASA-CR-167955 (June 1982), Table XVI p.102, Sec. 5.2.2.3 p.171, Fig.101 p.174",
        "full_temp_property_table_in_nasa_archive": False,
        "provenance": "verified_nasa_cr167955_alloy_identity_only",
    },
    "Rotor_1": {
        "component": "Stage 1 Rotor Blades (76 blades)",
        "airfoil_alloy": "Rene 150",
        "band_alloy": None,
        "processing_form": "Cast, Directionally Solidified (C, DS)",
        "isotropy": "transversely_isotropic_ds",
        "source": "NASA-CR-167955 (June 1982), Table XVI p.102, Sec. 5.1.2 p.103, Fig.81 p.146",
        "full_temp_property_table_in_nasa_archive": False,
        "provenance": "verified_nasa_cr167955_alloy_identity_only",
    },
    "Stator_2": {
        "component": "Stage 2 Nozzle Vanes (48 vanes)",
        "airfoil_alloy": "Rene 150",
        "band_alloy": "Rene 80",
        "processing_form": "Cast DS airfoils brazed to Rene 80 bands",
        "isotropy": "transversely_isotropic_ds",
        "source": "NASA-CR-167955 (June 1982), Fig.102 p.175",
        "full_temp_property_table_in_nasa_archive": False,
        "provenance": "verified_nasa_cr167955_alloy_identity_only",
    },
    "Rotor_2": {
        "component": "Stage 2 Rotor Blades (70 blades)",
        "airfoil_alloy": "Rene 150",
        "band_alloy": None,
        "processing_form": "Cast, Directionally Solidified (C, DS)",
        "isotropy": "transversely_isotropic_ds",
        "source": "NASA-CR-167955 (June 1982), Table XVI p.102, Sec. 5.2.1.10 p.147",
        "full_temp_property_table_in_nasa_archive": False,
        "provenance": "verified_nasa_cr167955_alloy_identity_only",
    },
    "Stage_1_Shroud_TBC": {
        "component": "Stage 1 Shroud Thermal Barrier Coating",
        "airfoil_alloy": "Zirconia/Y2O3 on Rene 77 backing",
        "band_alloy": None,
        "processing_form": "Plasma-sprayed ceramic (1.02 mm thickness)",
        "isotropy": "layered_tbc",
        "verified_k_W_mK": 1.04,
        "source": "NASA-CR-167955 (June 1982), Sec. 3.2.3 p.58",
        "full_temp_property_table_in_nasa_archive": False,
        "provenance": "verified_nasa_cr167955_single_point_k",
    },
}


# Verified operating & thermal boundary conditions from NASA archives
EEE_HPT_BOUNDARY_CONDITIONS: dict[str, Any] = {
    "ads_cfd_simulation_bcs": {
        "source": "EEE-HPT-2_Stage.zip: ads_results/blade0.agf .. blade3.agf",
        "provenance": "verified_cfd_simulation_setup",
        "PTIN_Pa": 1257514.0,
        "TTIN_K": 1587.0,
        "PSOT_Pa": 230300.0,
        "gamma": 1.30,
        "molwt_g_mol": 28.96,
        "wall_bc": "TWAL = 0.0 (adiabatic wall; zero surface heat flux)",
        "rpm_by_row": {
            "Stator_1": 0.0,
            "Rotor_1": 12400.0,
            "Stator_2": 0.0,
            "Rotor_2": 12400.0,
        },
        "blade_count_by_row": {
            "Stator_1": 46,
            "Rotor_1": 76,
            "Stator_2": 48,
            "Rotor_2": 70,
        },
    },
    "nasa_cr167955_takeoff_design_bcs": {
        "source": "NASA-CR-167955 (June 1982), Table VIII p.36 & Sec. 3.2.2 p.54",
        "provenance": "verified_nasa_cr167955_design_point",
        "hot_day_max_Tcoolant_50C": {
            "Pg_MPa": 2.66,
            "Pg_Pa": mpa_to_pa(2.66),
            "T_coolant_C": 597.0,
            "T_coolant_K": celsius_to_kelvin(597.0),
            "T41_cycle_K": celsius_to_kelvin(1343.0),
            "T41_design_K": celsius_to_kelvin(1421.0),
            "T40_max_peak_K": celsius_to_kelvin(1739.0),
            "rotor_speed_rpm": 13287.0,
            "W_cooling_plus_leakage_pct_W25": 18.87,
        },
        "max_Pgas_30C": {
            "Pg_MPa": 3.08,
            "Pg_Pa": mpa_to_pa(3.08),
            "T_coolant_C": 583.0,
            "T_coolant_K": celsius_to_kelvin(583.0),
            "T41_design_K": celsius_to_kelvin(1421.0),
            "T40_max_peak_K": celsius_to_kelvin(1747.0),
            "rotor_speed_rpm": 13179.0,
        },
        "stage1_blade_takeoff_targets": {
            "coating_LE_max_K": celsius_to_kelvin(1084.0),
            "coating_TE_max_K": celsius_to_kelvin(1072.0),
            "pitchline_bulk_K": celsius_to_kelvin(953.0),
            "cooling_flow_pct_W25": 3.3,
            "dovetail_cooling_pressure_ratio": 1.35,
        },
    },
    "unavailable_for_spatial_3d_cht": [
        "Spatial external heat-transfer coefficient h_conv(x, y, z) [W/(m^2*K)]",
        "Internal cooling-channel CAD geometry and wall coordinates",
        "Film-cooling hole locations, diameters, angles, and blowing ratios on actual blade CAD",
        "Spatially resolved internal coolant temperature and pressure fields",
        "Non-adiabatic CFD or experimental blade-metal surface temperature fields",
        "Full temperature-dependent k(T), rho(T), cp(T), E(T), nu(T), alpha(T) tables for MA754 and Rene 150",
    ],
}


@dataclass(frozen=True)
class TabulatedMaterialModel:
    """Piecewise-linear temperature-dependent material model (SI units).

    Supports both NumPy scalar/array evaluation and differentiable PyTorch lookup.
    Every instance carries mandatory `provenance` and `source` strings.
    """

    name: str
    provenance: str
    source: str
    temperatures_K: tuple[float, ...]
    k_W_mK: tuple[float, ...]
    rho_kg_m3: tuple[float, ...]
    cp_J_kgK: tuple[float, ...]
    E_Pa: tuple[float, ...] | None = None
    nu: tuple[float, ...] | None = None
    alpha_per_K: tuple[float, ...] | None = None

    def validate(self) -> None:
        t = np.asarray(self.temperatures_K, dtype=np.float64)
        if len(t) < 2 or not np.all(np.diff(t) > 0):
            raise ValueError("temperatures_K must have >= 2 strictly increasing points.")
        for label, seq in (
            ("k_W_mK", self.k_W_mK),
            ("rho_kg_m3", self.rho_kg_m3),
            ("cp_J_kgK", self.cp_J_kgK),
        ):
            arr = np.asarray(seq, dtype=np.float64)
            if len(arr) != len(t) or not np.all(np.isfinite(arr)) or np.any(arr <= 0):
                raise ValueError(f"{label} must match temperatures_K length and be strictly positive.")
        if self.E_Pa is not None:
            arr = np.asarray(self.E_Pa, dtype=np.float64)
            if len(arr) != len(t) or np.any(arr <= 0):
                raise ValueError("E_Pa must match temperatures_K length and be strictly positive.")
        if self.nu is not None:
            arr = np.asarray(self.nu, dtype=np.float64)
            if len(arr) != len(t) or np.any((arr <= -1.0) | (arr >= 0.5)):
                raise ValueError("nu must lie in (-1, 0.5).")
        if self.alpha_per_K is not None:
            arr = np.asarray(self.alpha_per_K, dtype=np.float64)
            if len(arr) != len(t) or np.any(arr < 0):
                raise ValueError("alpha_per_K must be non-negative.")

    @property
    def temp_range_K(self) -> tuple[float, float]:
        return (float(self.temperatures_K[0]), float(self.temperatures_K[-1]))

    def is_out_of_range(self, T_K: np.ndarray | float) -> bool:
        lo, hi = self.temp_range_K
        arr = np.asarray(T_K, dtype=np.float64)
        return bool(np.any(arr < lo) or np.any(arr > hi))

    def interpolate_numpy(self, property_name: str, T_K: np.ndarray | float) -> np.ndarray:
        """Piecewise-linear clamped interpolation in NumPy."""
        self.validate()
        vals = getattr(self, property_name, None)
        if vals is None:
            raise ValueError(f"Property '{property_name}' is not populated for '{self.name}'.")
        return np.interp(
            np.asarray(T_K, dtype=np.float64),
            np.asarray(self.temperatures_K, dtype=np.float64),
            np.asarray(vals, dtype=np.float64),
        )

    def interpolate_torch(self, property_name: str, T_K: torch.Tensor) -> torch.Tensor:
        """Differentiable piecewise-linear clamped interpolation in PyTorch."""
        self.validate()
        vals = getattr(self, property_name, None)
        if vals is None:
            raise ValueError(f"Property '{property_name}' is not populated for '{self.name}'.")
        t_knots = torch.tensor(self.temperatures_K, dtype=T_K.dtype, device=T_K.device)
        y_knots = torch.tensor(vals, dtype=T_K.dtype, device=T_K.device)
        t_clamped = torch.clamp(T_K, min=t_knots[0], max=t_knots[-1])
        # Find right bin index in [1, len-1]
        idx_hi = torch.clamp(torch.searchsorted(t_knots, t_clamped, right=False), min=1, max=len(t_knots) - 1)
        idx_lo = idx_hi - 1
        t0 = t_knots[idx_lo]
        t1 = t_knots[idx_hi]
        y0 = y_knots[idx_lo]
        y1 = y_knots[idx_hi]
        w = (t_clamped - t0) / torch.clamp(t1 - t0, min=1e-12)
        return y0 + w * (y1 - y0)


def get_illustrative_superalloy_benchmark_model() -> TabulatedMaterialModel:
    """Return an explicitly labelled ILLUSTRATIVE superalloy benchmark curve.

    NOT extracted from NASA CR-167955 and NOT verified Rene 150 / MA754 data.
    Provided strictly for testing temperature-dependent interpolation and PDE solvers.
    """
    model = TabulatedMaterialModel(
        name="Illustrative_Ni_Superalloy_Benchmark_NOT_NASA_Data",
        provenance="illustrative_benchmark_assumption_NOT_nasa_alloy_table",
        source="Configurable analytical benchmark parameters (NOT from NASA CR-167955)",
        temperatures_K=(300.0, 600.0, 900.0, 1200.0, 1500.0),
        k_W_mK=(11.5, 16.0, 20.5, 25.0, 29.5),
        rho_kg_m3=(8190.0, 8130.0, 8070.0, 8010.0, 7950.0),
        cp_J_kgK=(435.0, 480.0, 525.0, 570.0, 615.0),
    )
    model.validate()
    return model
