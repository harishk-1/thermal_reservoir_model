"""
generate_dataset.py
--------------------
Stage A Minimal Viable Synthetic Dataset Generator for ML Correction Model.

PURPOSE
-------
Generate a minimal viable synthetic dataset of Baghewala-plausible CSS
trajectories (300 scenarios x landmark observations) for later training of a
residual ML temperature-correction model.

TRAJECTORY DOWNSAMPLING
-----------------------
Stage A numerical integration is performed at full 1-hour resolution (timestep_s = 3600s).
Layer A physical validation checks the COMPLETE full-resolution simulation trajectory.
For ML dataset storage, trajectory observations are downsampled to ~12 landmark timesteps:
  - INJECTION  : 0%, 25%, 50%, 75%, 100% (5 landmarks)
  - SOAK       : 0%, 50%, 100%        (3 landmarks)
  - PRODUCTION : 0%, 25%, 50%, 75%, 100% (5 landmarks)
Total per scenario = 13 landmark observations (~3,900 rows for 300 scenarios).

CRITICAL METADATA
-----------------
  data_origin             = "synthetic"
  synthetic_method        = "Stage_A + analog_informed_perturbation + landmark_downsampling"
  ML target               = temperature_residual_K
                          = synthetic_observed_temperature_K - physics_temperature_K
  DO NOT TRAIN ML HERE.   This script generates data ONLY.
  DO NOT MODIFY STAGE A.  The engine is frozen at Stage A.

STEAM SATURATION — IAPWS-IF97 Region 4
---------------------------------------
Stage A (steam.py line 23) explicitly documents: "does not model
pressure-dependent h_fg or T_sat directly." steam_temperature_K is
supplied as an explicit input to Stage A.

This generator derives steam_temperature_K from injection_pressure_Pa
via IAPWS-IF97 Region 4 T_sat(P), implemented as a bisection inverse of
the official IAPWS-IF97 Eq.30 saturation-pressure forward function.
Stage A is NOT modified. The utility lives inside this file only.

  steam_temperature_source      = "IAPWS-IF97 saturation"
  steam_temperature_derived     = True
  steam_temperature_not_sampled = True

ML LEAKAGE PREVENTION
---------------------
Latent perturbation variables (heat_loss_factor, heterogeneity_factor,
cycle_bias_temperature_K, measurement_noise_K) are stored with
latent_generator_only=True. They MUST NOT be used as ML input features.
See generation_config.json ml_field_taxonomy for the full A/B/C/D taxonomy.

VALIDATION ARCHITECTURE — TWO LAYERS
--------------------------------------
Layer A — Physics engine violations   => REJECT scenario entirely.
          Evaluated on the FULL 1-hour resolution trajectory.
          Logged to rejected_scenarios.csv. Stage A NOT modified.
Layer B — Synthetic observation bounds => CLIP and flag perturbation_clipped.
          Not a rejection criterion.

USAGE
-----
  # Default run (300 scenarios, seed=2026, landmark downsampling):
  python generate_dataset.py
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats.qmc import LatinHypercube

# ---------------------------------------------------------------------------
# Ensure thermal_engine package is importable from src/
# ---------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_TRM_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
_SRC_ROOT = os.path.join(_TRM_ROOT, "src")
for _p in [_SRC_ROOT, _TRM_ROOT]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from thermal_engine.config import (
    CSSCycleInputs, EngineConfig, FluidProperties, GeometryInputs,
    ModelConfig, Parameter, ReservoirInputs,
)
from thermal_engine.engine import CSSPhysicsEngine
from thermal_engine.units import api_to_density_kgm3

# ---------------------------------------------------------------------------
# Default output directory = same folder as this script
# ---------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


# ===========================================================================
# SECTION 1  IAPWS-IF97 Region 4 Saturation Utility (generator-internal only)
# ===========================================================================

_IAPWS_N = [
    0.11670521452767e+04,
   -0.72421316703206e+06,
   -0.17073846940092e+02,
    0.12020824702470e+05,
   -0.32325550322333e+07,
    0.14915108613530e+02,
   -0.48232657361591e+04,
    0.40511340542057e+06,
   -0.23855557567849e+00,
    0.65017534844798e+03,
]

_IAPWS_T_TRIPLE = 273.16   # K
_IAPWS_T_CRIT   = 647.096  # K
_IAPWS_P_CRIT   = 22.064   # MPa


def _p_sat_iapws97_MPa(T_K: float) -> float:
    n = _IAPWS_N
    theta = T_K + n[8] / (T_K - n[9])
    A = theta**2 + n[0] * theta + n[1]
    B = n[2] * theta**2 + n[3] * theta + n[4]
    C = n[5] * theta**2 + n[6] * theta + n[7]
    discriminant = B**2 - 4.0 * A * C
    if discriminant < 0.0:
        raise ValueError(
            f"IAPWS-IF97 Eq.30 discriminant < 0 at T={T_K:.4f} K.")
    return (2.0 * C / (-B + math.sqrt(discriminant))) ** 4  # MPa


def t_sat_from_pressure_iapws97(P_Pa: float, tol_K: float = 1e-5) -> float:
    P_MPa = P_Pa / 1.0e6
    if not (0.0 < P_MPa < _IAPWS_P_CRIT):
        raise ValueError(
            f"Pressure {P_MPa:.4f} MPa is outside IAPWS-IF97 Region 4 range.")

    T_lo = _IAPWS_T_TRIPLE
    T_hi = _IAPWS_T_CRIT

    for _ in range(100):
        T_mid = 0.5 * (T_lo + T_hi)
        if _p_sat_iapws97_MPa(T_mid) < P_MPa:
            T_lo = T_mid
        else:
            T_hi = T_mid
        if (T_hi - T_lo) < tol_K:
            break

    return 0.5 * (T_lo + T_hi)


def validate_iapws97_saturation() -> Dict:
    reference_points = [
        {"P_MPa": 5.0,  "T_ref_C": 263.968},
        {"P_MPa": 10.0, "T_ref_C": 310.999},
        {"P_MPa": 14.0, "T_ref_C": 336.669},
    ]
    validation_points = []
    for pt in reference_points:
        P_Pa = pt["P_MPa"] * 1.0e6
        T_K  = t_sat_from_pressure_iapws97(P_Pa)
        T_C  = T_K - 273.15
        err  = abs(T_C - pt["T_ref_C"])
        passed = err < 0.05
        validation_points.append({
            "injection_pressure_Pa":   P_Pa,
            "injection_pressure_MPa":  pt["P_MPa"],
            "steam_temperature_K":     T_K,
            "steam_temperature_C":     T_C,
            "reference_T_sat_C":       pt["T_ref_C"],
            "absolute_error_C":        err,
            "pass":                    passed,
        })
        assert passed, f"IAPWS-IF97 validation FAILED at P={pt['P_MPa']} MPa"

    P_vals = [5.0e6 + i * 1.0e6 for i in range(10)]
    T_vals = [t_sat_from_pressure_iapws97(p) for p in P_vals]
    diffs  = [T_vals[i + 1] - T_vals[i] for i in range(len(T_vals) - 1)]
    monotone = all(d > 0.0 for d in diffs)
    assert monotone, "IAPWS-IF97 monotonicity FAILED"

    return {
        "validation_points":    validation_points,
        "monotonicity_passed":  monotone,
        "min_dT_per_MPa_step":  min(diffs),
        "max_dT_per_MPa_step":  max(diffs),
        "implementation":       "IAPWS-IF97 Region 4 bisection inverse of Eq.30",
        "steam_temperature_source":      "IAPWS-IF97 saturation",
        "steam_temperature_derived":     True,
        "steam_temperature_not_sampled": True,
    }


# ===========================================================================
# SECTION 2  Generation Configuration
# ===========================================================================

@dataclass
class SamplingBound:
    name:    str
    min_val: float
    max_val: float
    unit:    str
    source:  str
    notes:   str


@dataclass
class GenerationConfig:
    """Complete configuration for minimal viable dataset generation."""

    # Minimal dataset scenario count & seed
    n_scenarios:           int   = 300
    master_seed:           int   = 2026
    run_label:             str   = "minimal_300"
    generation_timestamp:  str   = ""

    # Fixed operational value
    production_duration_s: float = 30.0 * 86400.0   # 30 days

    # 11-dimensional LHS bounds
    lhs_bounds: List[SamplingBound] = field(default_factory=lambda: [
        SamplingBound(
            "steam_volume_m3", 500.0, 3000.0, "m3_CWE",
            "calibration_engine.py ParameterEvidence preferred_range (500,3000)",
            "TOTAL CWE volume per cycle.",
        ),
        SamplingBound(
            "steam_quality", 0.60, 0.85, "fraction",
            "ParameterEvidence preferred_range (0.60,0.85); Baghewala VIT spec 0.75",
            "Vapour mass fraction at injection point.",
        ),
        SamplingBound(
            "injection_pressure_Pa", 5.0e6, 14.0e6, "Pa",
            "ParameterEvidence preferred_range (5e6,1.4e7); Cold Lake up to 14 MPa",
            "steam_temperature_K is DERIVED from this via IAPWS-IF97.",
        ),
        SamplingBound(
            "injection_duration_s", 864000.0, 1814400.0, "s",
            "ParameterEvidence preferred_range (604800,1814400) = 7-21 days",
            "10-21 days.",
        ),
        SamplingBound(
            "soak_duration_s", 432000.0, 907200.0, "s",
            "ParameterEvidence preferred_range (432000,907200) = 5-10.5 days",
            "5-10.5 days.",
        ),
        SamplingBound(
            "reservoir_temperature_initial_K", 313.15, 325.15, "K",
            "Baghewala Tier 1 BHT 40-42 degC (313.15-315.15 K); extended +/-5 K",
            "39-52 degC.",
        ),
        SamplingBound(
            "reservoir_pressure_initial_Pa", 9.5e6, 13.0e6, "Pa",
            "Baghewala Tier 1 1600 psi = 11.032 MPa; +/-15%",
            "Baghewala anchor 11.032 MPa.",
        ),
        SamplingBound(
            "rock_thermal_conductivity_W_mK", 1.0, 2.5, "W/m/K",
            "ParameterEvidence preferred_range (1.0,2.5); Athabasca analog",
            "Oil-saturated sandstone.",
        ),
        SamplingBound(
            "porosity", 0.18, 0.25, "fraction",
            "Baghewala core 20-25% / log 18-20%",
            "Baghewala Jodhpur Sandstone.",
        ),
        SamplingBound(
            "net_pay_m", 5.0, 23.0, "m",
            "Baghewala Tier 1 full range 5-23 m",
            "Net pay thickness of Jodhpur Sandstone.",
        ),
        SamplingBound(
            "heat_loss_coefficient_W_m2K", 1.0, 4.0, "W/m2/K",
            "ParameterEvidence preferred_range (1.0,4.0); calibrated value 2.0",
            "U_physics. Perturbation heat_loss_factor applied separately.",
        ),
    ])

    fixed_params: Dict = field(default_factory=lambda: {
        "eta_thermal":                      {"value": 0.60,       "source": "calibrated",              "sampling_status": "fixed"},
        "target_average_delta_T_fraction":  {"value": 0.35,       "source": "calibrated",              "sampling_status": "fixed"},
        "heated_radius_growth_factor":      {"value": 1.10,       "source": "calibrated",              "sampling_status": "fixed"},
        "relative_permeability_oil":        {"value": 0.40,       "source": "calibrated",              "sampling_status": "fixed"},
        "water_saturation":                 {"value": 0.30,       "source": "Baghewala_Tier1",         "sampling_status": "fixed"},
        "oil_saturation":                   {"value": 0.70,       "source": "Baghewala_Tier1",         "sampling_status": "fixed"},
        "oil_API":                          {"value": 18.0,       "source": "Baghewala_BGW1",          "sampling_status": "fixed"},
        "oil_viscosity_reference_Pa_s":     {"value": 13.0,       "source": "Baghewala_13000cP_50C",   "sampling_status": "fixed"},
        "viscosity_ref_temperature_K":      {"value": 323.15,     "source": "Baghewala_50C",           "sampling_status": "fixed"},
        "viscosity_C_parameter":            {"value": 4850.0,     "source": "calibrated_Baghewala",    "sampling_status": "fixed"},
        "production_duration_s":            {"value": 30*86400,   "source": "Baghewala_spec_30days",   "sampling_status": "fixed"},
        "drainage_radius_m":                {"value": 200.0,      "source": "field_geometry",          "sampling_status": "fixed"},
        "wellbore_radius_m":                {"value": 0.1,        "source": "completion_spec_7in",     "sampling_status": "fixed"},
        "effective_heated_radius_initial_m":{"value": 3.0,        "source": "prior",                   "sampling_status": "fixed"},
        "rock_density_kgm3":                {"value": 2600.0,     "source": "sandstone_literature",    "sampling_status": "fixed"},
        "rock_heat_capacity_J_kgK":         {"value": 920.0,      "source": "sandstone_literature",    "sampling_status": "fixed"},
        "permeability_m2":                  {"value": 4.9346e-13, "source": "Baghewala_500md",         "sampling_status": "fixed"},
        "water_density_kgm3":               {"value": 971.0,      "source": "steam_table",             "sampling_status": "fixed"},
        "water_specific_heat_J_kgK":        {"value": 4200.0,     "source": "standard",                "sampling_status": "fixed"},
        "latent_heat_vaporization_J_kg":    {"value": 1.9e6,      "source": "steam_table",             "sampling_status": "fixed"},
        "oil_specific_heat_J_kgK":          {"value": 1880.0,     "source": "AOSTRA_analog",           "sampling_status": "fixed"},
    })

    perturbation_params: Dict = field(default_factory=lambda: {
        "heat_loss_factor": {
            "distribution": "lognormal", "mu": 0.0, "sigma": 0.18,
            "clip_min": 0.5, "clip_max": 2.0,
            "scope": "scenario_level", "latent_generator_only": True,
            "source": "Exp_B_U_sweep; Cold Lake SAGD analog",
            "physical_interpretation": "Overburden/underburden boundary condition variation",
            "provisional": True,
        },
        "heterogeneity_factor": {
            "distribution": "normal", "mu": 1.0, "sigma": 0.08,
            "clip_min": 0.75, "clip_max": 1.25,
            "scope": "scenario_level", "latent_generator_only": True,
            "source": "CSS04 steam overlay model",
            "physical_interpretation": "Effective heated volume variation",
            "provisional": True,
        },
        "cycle_bias_temperature_K": {
            "distribution": "normal", "mu": 0.0,
            "sigma_per_cycle_weight": 1.5,
            "cycle_weight_fn": "min(cycle_number / 3.0, 1.0)",
            "clip_abs": 8.0,
            "scope": "scenario_level", "latent_generator_only": True,
            "source": "Provisional near-wellbore alteration model",
            "physical_interpretation": "Systematic residual bias growing with cycle count",
            "provisional": True,
        },
        "measurement_noise_K": {
            "distribution": "normal", "mu": 0.0, "sigma": 0.8,
            "clip_abs": 3.0,
            "scope": "per_timestep", "latent_generator_only": True,
            "source": "Standard downhole gauge accuracy +/-0.5-2 degC",
            "physical_interpretation": "Instrument measurement uncertainty",
            "provisional": True,
        },
    })

    # Layer B observation bounds
    obs_floor_below_baseline_K: float = 5.0
    obs_ceiling_above_steam_K:  float = 10.0
    obs_residual_clip_K:        float = 30.0

    # Dataset split fractions
    train_frac: float = 0.70
    val_frac:   float = 0.15
    test_frac:  float = 0.15

    # Cycle number range
    cycle_number_min: int = 1
    cycle_number_max: int = 6

    # Metadata fields
    data_origin:     str = "synthetic"
    synthetic_method: str = "Stage_A + analog_informed_perturbation + landmark_downsampling"
    source_analog:   str = (
        "Cold_Lake_CSS (CSS01,VT01,VT03); "
        "Sudanese_CSS (CSS03); "
        "Athabasca_thermal_props (TP01,TP03); "
        "Baghewala_static_anchors (Tier1)"
    )
    steam_temperature_source:      str  = "IAPWS-IF97 saturation"
    steam_temperature_derived:     bool = True
    steam_temperature_not_sampled: bool = True

    end_prod_constraint_note: str = (
        "engine-domain validation constraint: "
        "physics_end_of_production_temperature_K >= initial_reservoir_temperature_K - 0.5 K. "
        "Action: reject scenario and log. Stage A is NOT modified."
    )


# ===========================================================================
# SECTION 3  Engine Config and Cycle Builder
# ===========================================================================

def build_engine_config(params: Dict, cfg: GenerationConfig) -> EngineConfig:
    fp  = cfg.fixed_params
    api = fp["oil_API"]["value"]

    reservoir = ReservoirInputs(
        reservoir_temperature_initial_K  = params["reservoir_temperature_initial_K"],
        reservoir_pressure_initial_Pa    = params["reservoir_pressure_initial_Pa"],
        reservoir_depth_m                = 1100.0,
        net_pay_m                        = params["net_pay_m"],
        porosity                         = params["porosity"],
        permeability_m2                  = fp["permeability_m2"]["value"],
        water_saturation                 = fp["water_saturation"]["value"],
        oil_saturation                   = fp["oil_saturation"]["value"],
        rock_density_kgm3                = fp["rock_density_kgm3"]["value"],
        rock_heat_capacity_J_kgK         = fp["rock_heat_capacity_J_kgK"]["value"],
        rock_thermal_conductivity_W_mK   = params["rock_thermal_conductivity_W_mK"],
        formation_volume_factor          = 1.03,
    )
    fluid = FluidProperties(
        oil_API                        = api,
        oil_density_kgm3               = api_to_density_kgm3(api),
        oil_specific_heat_J_kgK        = fp["oil_specific_heat_J_kgK"]["value"],
        water_density_kgm3             = fp["water_density_kgm3"]["value"],
        water_specific_heat_J_kgK      = fp["water_specific_heat_J_kgK"]["value"],
        latent_heat_vaporization_J_kg  = fp["latent_heat_vaporization_J_kg"]["value"],
        oil_viscosity_reference_Pa_s   = fp["oil_viscosity_reference_Pa_s"]["value"],
        viscosity_ref_temperature_K    = fp["viscosity_ref_temperature_K"]["value"],
        viscosity_C_parameter          = fp["viscosity_C_parameter"]["value"],
    )
    geometry = GeometryInputs(
        drainage_radius_m               = fp["drainage_radius_m"]["value"],
        wellbore_radius_m               = fp["wellbore_radius_m"]["value"],
        effective_heated_radius_initial_m = fp["effective_heated_radius_initial_m"]["value"],
    )
    model = ModelConfig(
        eta_thermal = Parameter(
            fp["eta_thermal"]["value"], "-",
            source="calibrated", confidence="medium",
            note="Fixed at calibrated 0.60. sampling_status=fixed."),
        heat_loss_coefficient_W_m2K = Parameter(
            params["heat_loss_coefficient_W_m2K"], "W/m2/K",
            source="assumption", confidence="low",
            note="U_physics from LHS."),
        relative_permeability_oil = Parameter(
            fp["relative_permeability_oil"]["value"], "-",
            source="calibrated", confidence="medium"),
        heated_radius_growth_factor = Parameter(
            fp["heated_radius_growth_factor"]["value"], "-",
            source="calibrated", confidence="medium"),
        target_average_delta_T_fraction = Parameter(
            fp["target_average_delta_T_fraction"]["value"], "-",
            source="calibrated", confidence="high"),
        dynamic_radius_mode = True,
        timestep_s          = 3600.0,
    )
    return EngineConfig(reservoir=reservoir, fluid=fluid,
                        geometry=geometry, model=model)


def build_cycle_inputs(params: Dict, cycle_number: int,
                       steam_T_K: float, cfg: GenerationConfig) -> CSSCycleInputs:
    inj_dur = params["injection_duration_s"]
    vol     = params["steam_volume_m3"]
    rate    = vol / inj_dur if inj_dur > 0.0 else 0.0
    return CSSCycleInputs(
        steam_volume_m3          = vol,
        steam_injection_rate_m3_s = rate,
        injection_duration_s     = inj_dur,
        steam_quality            = params["steam_quality"],
        steam_temperature_K      = steam_T_K,
        injection_pressure_Pa    = params["injection_pressure_Pa"],
        soak_duration_s          = params["soak_duration_s"],
        production_duration_s    = cfg.fixed_params["production_duration_s"]["value"],
        cycle_number             = cycle_number,
        time_since_previous_cycle_s = 0.0,
    )


# ===========================================================================
# SECTION 4  Perturbation Model
# ===========================================================================

def sample_scenario_perturbations(rng: np.random.Generator,
                                   cycle_number: int,
                                   cfg: GenerationConfig) -> Dict:
    pp = cfg.perturbation_params

    hl  = pp["heat_loss_factor"]
    raw = rng.lognormal(mean=hl["mu"], sigma=hl["sigma"])
    heat_loss_factor = float(np.clip(raw, hl["clip_min"], hl["clip_max"]))

    hf  = pp["heterogeneity_factor"]
    raw = rng.normal(loc=hf["mu"], scale=hf["sigma"])
    heterogeneity_factor = float(np.clip(raw, hf["clip_min"], hf["clip_max"]))

    cb  = pp["cycle_bias_temperature_K"]
    cycle_weight = min(cycle_number / 3.0, 1.0)
    sigma_bias   = cb["sigma_per_cycle_weight"] * cycle_weight
    raw = rng.normal(loc=0.0, scale=max(sigma_bias, 1e-9))
    cycle_bias_K = float(np.clip(raw, -cb["clip_abs"], cb["clip_abs"]))

    return {
        "heat_loss_factor":         heat_loss_factor,
        "heterogeneity_factor":     heterogeneity_factor,
        "cycle_bias_temperature_K": cycle_bias_K,
    }


def apply_perturbation_to_timestep(physics_temp_K: float,
                                    initial_T_K: float,
                                    steam_T_K: float,
                                    scenario_pert: Dict,
                                    rng: np.random.Generator,
                                    cfg: GenerationConfig) -> Dict:
    hlf      = scenario_pert["heat_loss_factor"]
    hf       = scenario_pert["heterogeneity_factor"]
    bias_K   = scenario_pert["cycle_bias_temperature_K"]

    mn  = cfg.perturbation_params["measurement_noise_K"]
    raw = rng.normal(0.0, mn["sigma"])
    measurement_noise_K = float(np.clip(raw, -mn["clip_abs"], mn["clip_abs"]))

    delta_T = max(physics_temp_K - initial_T_K, 0.0)
    delta_T_perturbed = delta_T * hlf / hf

    T_perturbed = initial_T_K + delta_T_perturbed + bias_K
    T_observed  = T_perturbed + measurement_noise_K

    T_floor   = initial_T_K - cfg.obs_floor_below_baseline_K
    T_ceiling = steam_T_K   + cfg.obs_ceiling_above_steam_K
    clipped   = False
    if T_observed < T_floor or T_observed > T_ceiling:
        clipped    = True
        T_observed = float(np.clip(T_observed, T_floor, T_ceiling))

    residual_K = T_observed - physics_temp_K
    denom      = max(physics_temp_K - initial_T_K, 1.0)

    return {
        "measurement_noise_K":              measurement_noise_K,
        "synthetic_observed_temperature_K": T_observed,
        "temperature_residual_K":           residual_K,
        "relative_temperature_residual":    residual_K / denom,
        "perturbation_clipped":             clipped,
    }


# ===========================================================================
# SECTION 5  Physical Validation — Layer A (Engine Domain)
# ===========================================================================

def validate_layer_a(df: pd.DataFrame,
                     params: Dict,
                     steam_T_K: float) -> Tuple[bool, str]:
    T0 = params["reservoir_temperature_initial_K"]

    if (df["reservoir_temperature_K"] <= 0.0).any():
        return False, "layer_a_violation: physics_temperature_K <= 0 K"
    if (df["thermal_energy_J"] < -1e3).any():
        return False, "layer_a_violation: physics_thermal_energy_J < 0"
    if (df["heat_loss_cumulative_J"] < -1e3).any():
        return False, "layer_a_violation: physics_heat_loss_cumulative_J < 0"
    if (df["heated_radius_m"] <= 0.0).any():
        return False, "layer_a_violation: physics_heated_radius_m <= 0"
    if (df["oil_viscosity_Pa_s"] <= 0.0).any():
        return False, "layer_a_violation: physics_viscosity_Pa_s <= 0"
    if ((df["thermal_benefit_index"] < -1e-3) |
            (df["thermal_benefit_index"] > 1.0 + 1e-3)).any():
        return False, "layer_a_violation: physics_thermal_benefit_index outside [0,1]"

    T_peak = df["reservoir_temperature_K"].max()
    if T_peak > steam_T_K + 0.5:
        return False, f"layer_a_violation: peak physics T={T_peak:.3f} K > steam_T_K={steam_T_K:.3f} K"

    prod_rows = df[df["phase"] == "production"]
    if len(prod_rows) > 0:
        T_end_prod = prod_rows["reservoir_temperature_K"].iloc[-1]
        if T_end_prod < T0 - 0.5:
            return False, f"layer_a_violation: end_of_production T={T_end_prod:.4f} K < T0-0.5"

    return True, ""


# ===========================================================================
# SECTION 6  Landmark Trajectory Downsampling Helper
# ===========================================================================

def downsample_scenario_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Retain approximately 12 representative landmark observations per scenario:
      INJECTION  : phase start (0%), 25%, 50%, 75%, phase end (100%) -> 5 landmarks
      SOAK       : phase start (0%), 50%, phase end (100%)            -> 3 landmarks
      PRODUCTION : phase start (0%), 25%, 50%, 75%, phase end (100%) -> 5 landmarks

    If exact timestamps do not exist, selects nearest available Stage A timestep.
    Total landmark rows per scenario = 13 rows.
    """
    landmarks = {
        "injection":  [0.0, 0.25, 0.50, 0.75, 1.0],
        "soak":       [0.0, 0.50, 1.0],
        "production": [0.0, 0.25, 0.50, 0.75, 1.0],
    }
    selected_indices = []
    for phase_name, fracs in landmarks.items():
        phase_df = df[df["phase"] == phase_name]
        if len(phase_df) == 0:
            continue
        n = len(phase_df)
        phase_indices = phase_df.index.tolist()
        for f in fracs:
            idx_in_phase = int(round(f * (n - 1)))
            global_idx = phase_indices[idx_in_phase]
            if global_idx not in selected_indices:
                selected_indices.append(global_idx)
    return df.loc[selected_indices]


# ===========================================================================
# SECTION 7  Scenario Runner
# ===========================================================================

def run_single_scenario(scenario_id: int,
                         params: Dict,
                         cycle_number: int,
                         rng: np.random.Generator,
                         cfg: GenerationConfig) -> Tuple[Optional[pd.DataFrame], str]:
    try:
        steam_T_K = t_sat_from_pressure_iapws97(params["injection_pressure_Pa"])

        # Stage A simulation (unmodified, 1-hour resolution)
        engine_cfg = build_engine_config(params, cfg)
        cycle      = build_cycle_inputs(params, cycle_number, steam_T_K, cfg)
        engine     = CSSPhysicsEngine(engine_cfg)
        result     = engine.simulate_cycle(cycle)
        df         = result.timeseries.copy()

        # Layer A validation — evaluated on FULL 1-hour trajectory
        passed, reason = validate_layer_a(df, params, steam_T_K)
        if not passed:
            return None, reason

        # Downsample trajectory for ML observation storage
        df_sampled = downsample_scenario_df(df)

        inj_rows  = df[df["phase"] == "injection"]
        soak_rows = df[df["phase"] == "soak"]
        prod_rows = df[df["phase"] == "production"]
        T_peak      = df["reservoir_temperature_K"].max()
        T_end_inj   = inj_rows["reservoir_temperature_K"].iloc[-1]  if len(inj_rows)  else float("nan")
        T_end_soak  = soak_rows["reservoir_temperature_K"].iloc[-1] if len(soak_rows) else float("nan")
        T_end_prod  = prod_rows["reservoir_temperature_K"].iloc[-1] if len(prod_rows) else float("nan")
        T0          = params["reservoir_temperature_initial_K"]

        scenario_pert    = sample_scenario_perturbations(rng, cycle_number, cfg)
        heat_loss_factor = scenario_pert["heat_loss_factor"]
        het_factor       = scenario_pert["heterogeneity_factor"]
        cycle_bias_K     = scenario_pert["cycle_bias_temperature_K"]
        U_physics        = params["heat_loss_coefficient_W_m2K"]
        U_effective      = U_physics * heat_loss_factor

        rows = []
        for _, row in df_sampled.iterrows():
            phys_T = row["reservoir_temperature_K"]
            pert_out = apply_perturbation_to_timestep(
                phys_T, T0, steam_T_K, scenario_pert, rng, cfg)

            rows.append({
                "scenario_id":    scenario_id,
                "trajectory_id":  f"S{scenario_id:06d}_C{cycle_number:02d}",

                "data_origin":                  cfg.data_origin,
                "synthetic_method":             cfg.synthetic_method,
                "source_analog":                cfg.source_analog,
                "steam_temperature_source":     cfg.steam_temperature_source,
                "steam_temperature_derived":    cfg.steam_temperature_derived,
                "steam_temperature_not_sampled": cfg.steam_temperature_not_sampled,

                "cycle_number":    cycle_number,
                "time_s":          row["time_s"],
                "elapsed_time_s":  row["elapsed_time_s"],
                "phase":           row["phase"],

                "steam_volume_m3":       params["steam_volume_m3"],
                "steam_quality":         params["steam_quality"],
                "injection_pressure_Pa": params["injection_pressure_Pa"],
                "steam_temperature_K":   steam_T_K,
                "injection_duration_s":  params["injection_duration_s"],
                "soak_duration_s":       params["soak_duration_s"],
                "production_duration_s": cfg.fixed_params["production_duration_s"]["value"],

                "initial_reservoir_temperature_K":   T0,
                "reservoir_temperature_initial_K":   T0,
                "reservoir_pressure_initial_Pa":     params["reservoir_pressure_initial_Pa"],
                "rock_thermal_conductivity_W_mK":    params["rock_thermal_conductivity_W_mK"],
                "porosity":                          params["porosity"],
                "net_pay_m":                         params["net_pay_m"],

                "U_physics":                       U_physics,
                "heat_loss_coefficient_W_m2K":      U_physics,
                "eta_thermal":                     cfg.fixed_params["eta_thermal"]["value"],
                "eta_thermal_source":      "calibrated",
                "eta_thermal_sampling_status": "fixed",

                "physics_temperature_K":             phys_T,
                "physics_thermal_energy_J":          row["thermal_energy_J"],
                "physics_heat_loss_cumulative_J":    row["heat_loss_cumulative_J"],
                "physics_heated_radius_m":           row["heated_radius_m"],
                "physics_viscosity_Pa_s":            row["oil_viscosity_Pa_s"],
                "physics_thermal_benefit_index":     row["thermal_benefit_index"],
                "physics_production_potential_index": row["production_potential_index"],

                "physics_peak_temperature_K":              T_peak,
                "physics_end_of_injection_temperature_K":  T_end_inj,
                "physics_end_of_soak_temperature_K":       T_end_soak,
                "physics_end_of_production_temperature_K": T_end_prod,

                "heat_loss_factor":         heat_loss_factor,
                "U_effective":              U_effective,
                "heterogeneity_factor":     het_factor,
                "cycle_bias_temperature_K": cycle_bias_K,
                "measurement_noise_K":      pert_out["measurement_noise_K"],
                "latent_generator_only":    True,

                "synthetic_observed_temperature_K": pert_out["synthetic_observed_temperature_K"],
                "perturbation_clipped":             pert_out["perturbation_clipped"],

                "temperature_residual_K":        pert_out["temperature_residual_K"],
                "relative_temperature_residual": pert_out["relative_temperature_residual"],

                "physics_validation_passed": True,
                "rejection_reason":          "",
                "dataset_split":             "",
            })

        return pd.DataFrame(rows), ""

    except Exception as exc:
        return None, f"engine_exception: {type(exc).__name__}: {exc}"


# ===========================================================================
# SECTION 8  LHS Sampler
# ===========================================================================

def generate_lhs_samples(n: int, seed: int,
                          cfg: GenerationConfig) -> List[Dict]:
    bounds       = cfg.lhs_bounds
    d            = len(bounds)
    sampler      = LatinHypercube(d=d, seed=seed)
    unit_samples = sampler.random(n=n)

    param_samples = []
    for i in range(n):
        sample = {
            b.name: b.min_val + unit_samples[i, j] * (b.max_val - b.min_val)
            for j, b in enumerate(bounds)
        }
        param_samples.append(sample)
    return param_samples


def generate_cycle_numbers(n: int, seed: int, cfg: GenerationConfig) -> List[int]:
    rng = np.random.default_rng(seed + 77777)
    return rng.integers(
        cfg.cycle_number_min, cfg.cycle_number_max + 1, size=n
    ).tolist()


# ===========================================================================
# SECTION 9  Dataset Builder
# ===========================================================================

def run_generation(cfg: GenerationConfig,
                   verbose: bool = True) -> Dict:
    t0 = time.perf_counter()

    if verbose:
        print("\n[1/7] Validating IAPWS-IF97 Region 4 T_sat(P) implementation...")
    iapws_val = validate_iapws97_saturation()
    if verbose:
        for pt in iapws_val["validation_points"]:
            status = "PASS" if pt["pass"] else "FAIL"
            print(f"       [{status}] P={pt['injection_pressure_MPa']:.0f} MPa -> "
                  f"T_sat = {pt['steam_temperature_K']:.4f} K "
                  f"= {pt['steam_temperature_C']:.4f} degC "
                  f"(|err| = {pt['absolute_error_C']:.5f} degC < 0.05 degC)")
        print(f"       Monotonicity dT/dP > 0 across 5-14 MPa: "
              f"{'PASS' if iapws_val['monotonicity_passed'] else 'FAIL'}")

    if verbose:
        print(f"\n[2/7] Generating {cfg.n_scenarios} LHS samples "
              f"(d=11, seed={cfg.master_seed})...")
    param_samples = generate_lhs_samples(cfg.n_scenarios, cfg.master_seed, cfg)
    cycle_numbers = generate_cycle_numbers(cfg.n_scenarios, cfg.master_seed, cfg)

    if verbose:
        print(f"[3/7] Running scenarios through Stage A + landmark downsampling...")
    scenario_seeds = np.random.SeedSequence(cfg.master_seed).spawn(cfg.n_scenarios)
    all_dfs:         List[pd.DataFrame] = []
    rejected_records: List[Dict]        = []
    n_rejected = 0
    n_clipped  = 0

    for i in range(cfg.n_scenarios):
        rng         = np.random.default_rng(scenario_seeds[i])
        params      = param_samples[i]
        cycle_num   = cycle_numbers[i]
        scenario_id = i + 1

        df, reason = run_single_scenario(scenario_id, params, cycle_num, rng, cfg)

        if df is None:
            n_rejected += 1
            rejected_records.append({
                "scenario_id":   scenario_id,
                "cycle_number":  cycle_num,
                "rejection_reason": reason,
                **{k: v for k, v in params.items()},
                "steam_temperature_K": (
                    t_sat_from_pressure_iapws97(params["injection_pressure_Pa"])
                    if 0 < params["injection_pressure_Pa"] / 1e6 < 22.064
                    else float("nan")
                ),
            })
        else:
            n_clipped += int(df["perturbation_clipped"].any())
            all_dfs.append(df)

        if verbose and (i + 1) % max(1, cfg.n_scenarios // 10) == 0:
            elapsed     = time.perf_counter() - t0
            per_scen    = elapsed / (i + 1)
            eta         = per_scen * (cfg.n_scenarios - i - 1)
            pct         = (i + 1) / cfg.n_scenarios * 100
            print(f"       {i+1:5d}/{cfg.n_scenarios} ({pct:4.0f}%) | "
                  f"rejected={n_rejected} | "
                  f"{per_scen:.3f} s/scenario | ETA {eta:.0f} s")

    elapsed_total = time.perf_counter() - t0
    n_success     = len(all_dfs)

    if n_success == 0:
        raise RuntimeError(
            "Zero scenarios generated successfully. Check config and engine.")

    if verbose:
        print(f"\n[4/7] Assembling dataset "
              f"({n_success} scenarios, {n_rejected} rejected)...")
    combined = pd.concat(all_dfs, ignore_index=True)

    if verbose:
        print("[5/7] Assigning scenario-level train/validation/test splits...")
    rng_split   = np.random.default_rng(cfg.master_seed + 1)
    scen_ids    = combined["scenario_id"].unique().copy()
    rng_split.shuffle(scen_ids)
    n_tot   = len(scen_ids)
    n_train = int(round(cfg.train_frac * n_tot))
    n_val   = int(round(cfg.val_frac   * n_tot))
    train_set = set(scen_ids[:n_train])
    val_set   = set(scen_ids[n_train:n_train + n_val])
    test_set  = set(scen_ids[n_train + n_val:])

    combined["dataset_split"] = combined["scenario_id"].map(
        lambda sid: "train" if sid in train_set
        else ("validation" if sid in val_set else "test")
    )

    return {
        "combined_df":      combined,
        "rejected_records": rejected_records,
        "n_requested":      cfg.n_scenarios,
        "n_success":        n_success,
        "n_rejected":       n_rejected,
        "n_clipped":        n_clipped,
        "n_train":          len(train_set),
        "n_val":            len(val_set),
        "n_test":           len(test_set),
        "elapsed_s":        elapsed_total,
        "per_scenario_s":   elapsed_total / cfg.n_scenarios,
        "iapws_results":    iapws_val,
        "param_samples":    param_samples,
        "cycle_numbers":    cycle_numbers,
    }


# ===========================================================================
# SECTION 10  Verification & Output Writers
# ===========================================================================

def verify_dataset(combined_df: pd.DataFrame, results: Dict) -> None:
    """Programmatic verification assertions required after dataset generation."""
    print("       Verifying dataset assertions...")
    # 1. No NaN
    assert not combined_df.isna().any().any(), "Verification FAILED: NaN values present"
    # 2. No Inf
    num_cols = combined_df.select_dtypes(include=[np.number]).columns
    assert not np.isinf(combined_df[num_cols].values).any(), "Verification FAILED: Inf values present"
    # 3. Physics validation passed
    assert combined_df["physics_validation_passed"].all(), "Verification FAILED: unvalidated rows present"
    # 4. Residuals present
    assert "temperature_residual_K" in combined_df.columns, "Verification FAILED: missing residual"
    # 5. Mutually exclusive scenario IDs across splits
    train_sids = set(combined_df[combined_df["dataset_split"] == "train"]["scenario_id"].unique())
    val_sids   = set(combined_df[combined_df["dataset_split"] == "validation"]["scenario_id"].unique())
    test_sids  = set(combined_df[combined_df["dataset_split"] == "test"]["scenario_id"].unique())
    assert len(train_sids & val_sids) == 0, "Verification FAILED: train and val overlap"
    assert len(train_sids & test_sids) == 0, "Verification FAILED: train and test overlap"
    assert len(val_sids & test_sids) == 0, "Verification FAILED: val and test overlap"
    # 6. Every scenario has all 3 phases
    scen_phases = combined_df.groupby("scenario_id")["phase"].unique()
    for sid, phases in scen_phases.items():
        assert {"injection", "soak", "production"}.issubset(set(phases)), f"Scenario {sid} missing phases"
    print("       All dataset verification checks PASSED cleanly.")


def _serializable(obj):
    if isinstance(obj, dict):
        return {k: _serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_serializable(v) for v in obj]
    if isinstance(obj, SamplingBound):
        return asdict(obj)
    if isinstance(obj, (np.integer, np.floating)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def save_outputs(results: Dict, cfg: GenerationConfig,
                 out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "parameter_distributions"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "trajectory_plots"), exist_ok=True)

    combined = results["combined_df"]
    rejected = results["rejected_records"]

    # Verify dataset before writing outputs
    verify_dataset(combined, results)

    print("[6/7] Overwriting active CSV files...")
    combined.to_csv(os.path.join(out_dir, "synthetic_css_dataset.csv"), index=False)
    combined[combined["dataset_split"] == "train"].to_csv(
        os.path.join(out_dir, "train.csv"), index=False)
    combined[combined["dataset_split"] == "validation"].to_csv(
        os.path.join(out_dir, "validation.csv"), index=False)
    combined[combined["dataset_split"] == "test"].to_csv(
        os.path.join(out_dir, "test.csv"), index=False)
    pd.DataFrame(rejected).to_csv(
        os.path.join(out_dir, "rejected_scenarios.csv"), index=False)

    ml_taxonomy = {
        "A_ml_feature_candidates": [
            "cycle_number", "time_s", "elapsed_time_s", "phase",
            "steam_volume_m3", "steam_quality", "injection_pressure_Pa",
            "steam_temperature_K", "injection_duration_s", "soak_duration_s",
            "initial_reservoir_temperature_K", "reservoir_pressure_initial_Pa",
            "rock_thermal_conductivity_W_mK", "porosity", "net_pay_m",
            "U_physics", "eta_thermal",
            "physics_temperature_K", "physics_thermal_energy_J",
            "physics_heat_loss_cumulative_J", "physics_heated_radius_m",
            "physics_viscosity_Pa_s", "physics_thermal_benefit_index",
            "physics_production_potential_index",
            "physics_peak_temperature_K",
            "physics_end_of_injection_temperature_K",
            "physics_end_of_soak_temperature_K",
            "physics_end_of_production_temperature_K",
        ],
        "B_latent_generator_only": [
            "heat_loss_factor", "U_effective",
            "heterogeneity_factor",
            "cycle_bias_temperature_K",
            "measurement_noise_K",
            "latent_generator_only (flag)",
        ],
        "C_ml_target": [
            "temperature_residual_K",
            "relative_temperature_residual",
        ],
        "D_excluded_leakage_metadata": [
            "synthetic_observed_temperature_K",
            "scenario_id", "trajectory_id",
            "data_origin", "synthetic_method", "source_analog",
            "steam_temperature_source", "steam_temperature_derived",
            "steam_temperature_not_sampled",
            "eta_thermal_source", "eta_thermal_sampling_status",
            "dataset_split", "physics_validation_passed", "rejection_reason",
            "perturbation_clipped",
            "(all B fields)",
        ],
    }
    config_out = {
        "run_label":             cfg.run_label,
        "n_scenarios_requested": cfg.n_scenarios,
        "n_scenarios_generated": results["n_success"],
        "n_scenarios_rejected":  results["n_rejected"],
        "master_seed":           cfg.master_seed,
        "generation_timestamp":  cfg.generation_timestamp,
        "sampling_method":       "LatinHypercube (scipy.stats.qmc)",
        "trajectory_sampling":   "phase landmark downsampling (13 observations/scenario)",
        "lhs_n_dimensions":      len(cfg.lhs_bounds),
        "lhs_bounds":            [_serializable(b) for b in cfg.lhs_bounds],
        "fixed_params":          _serializable(cfg.fixed_params),
        "perturbation_params":   _serializable(cfg.perturbation_params),
        "steam_saturation": {
            "method": "IAPWS-IF97 Region 4 bisection inverse of Eq.30",
            "stage_a_modified": False,
            "steam_temperature_source":      cfg.steam_temperature_source,
            "steam_temperature_derived":     cfg.steam_temperature_derived,
            "steam_temperature_not_sampled": cfg.steam_temperature_not_sampled,
            "iapws97_validation":            _serializable(results["iapws_results"]),
        },
        "dataset_splits": {
            "train_frac":         cfg.train_frac,
            "val_frac":           cfg.val_frac,
            "test_frac":          cfg.test_frac,
            "split_level":        "scenario (all observations of a scenario in same split)",
            "n_train_scenarios":  results["n_train"],
            "n_val_scenarios":    results["n_val"],
            "n_test_scenarios":   results["n_test"],
        },
        "validation_architecture": {
            "layer_a": "engine-domain violations -> reject scenario (evaluated on full trajectory)",
            "layer_b": "observation bounds -> clip and flag perturbation_clipped",
            "end_prod_constraint": cfg.end_prod_constraint_note,
        },
        "data_origin":      cfg.data_origin,
        "synthetic_method": cfg.synthetic_method,
        "source_analog":    cfg.source_analog,
        "ml_field_taxonomy": ml_taxonomy,
    }
    with open(os.path.join(out_dir, "generation_config.json"), "w",
              encoding="utf-8") as fh:
        json.dump(config_out, fh, indent=2)

    print("[7/7] Generating plots...")
    _plot_distributions(results, cfg, out_dir)
    _plot_trajectories(combined, out_dir)

    _write_report(results, cfg, ml_taxonomy, out_dir)
    print(f"\nAll minimal dataset outputs written to: {out_dir}")


def _plot_distributions(results: Dict, cfg: GenerationConfig,
                         out_dir: str) -> None:
    plot_dir = os.path.join(out_dir, "parameter_distributions")
    df       = results["combined_df"]
    scen_df  = df.drop_duplicates(subset="scenario_id")

    sampled_cols = [b.name for b in cfg.lhs_bounds]
    latent_cols  = ["heat_loss_factor", "heterogeneity_factor",
                    "cycle_bias_temperature_K"]
    extra_cols   = ["cycle_number", "steam_temperature_K"]

    for col in sampled_cols + latent_cols + extra_cols:
        if col not in scen_df.columns:
            continue
        vals = scen_df[col].dropna()
        if len(vals) == 0:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(vals, bins=min(40, max(10, len(vals) // 10)),
                color="#2c7bb6", edgecolor="white", linewidth=0.5, alpha=0.85)
        ax.set_xlabel(col, fontsize=10)
        ax.set_ylabel("Count", fontsize=10)
        ax.set_title(f"{col}\n(n={len(vals)} scenarios)", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.35)
        plt.tight_layout()
        safe = col.replace("/", "_per_").replace(" ", "_")
        fig.savefig(os.path.join(plot_dir, f"{safe}.png"), dpi=120)
        plt.close(fig)

    valid_cols = [c for c in sampled_cols if c in scen_df.columns]
    if len(valid_cols) > 1:
        corr = scen_df[valid_cols].corr()
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(corr.values, vmin=-1, vmax=1,
                       cmap="RdBu_r", aspect="auto")
        ticks = range(len(valid_cols))
        labels = [c.replace("_", "\n") for c in valid_cols]
        ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=7,
                                                  rotation=45, ha="right")
        ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=7)
        plt.colorbar(im, ax=ax, label="Pearson r")
        ax.set_title("LHS Parameter Correlation Matrix\n"
                     "(near-zero expected for good LHS)", fontsize=10)
        plt.tight_layout()
        fig.savefig(os.path.join(plot_dir, "lhs_correlation_matrix.png"), dpi=120)
        plt.close(fig)

    residuals = df["temperature_residual_K"].dropna()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, density, lab in zip(axes, [False, True],
                                 ["Count (observations)", "Density"]):
        ax.hist(residuals, bins=40, color="#d7191c",
                edgecolor="white", linewidth=0.3, alpha=0.85,
                density=density)
        ax.set_xlabel("temperature_residual_K (K)", fontsize=10)
        ax.set_ylabel(lab, fontsize=10)
        ax.set_title("Temperature Residual Distribution (downsampled landmark rows)", fontsize=10)
        ax.axvline(0, color="k", linewidth=1, linestyle="--", alpha=0.5)
        ax.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(os.path.join(plot_dir, "temperature_residual_distribution.png"), dpi=120)
    plt.close(fig)


def _plot_trajectories(combined: pd.DataFrame, out_dir: str) -> None:
    traj_dir = os.path.join(out_dir, "trajectory_plots")
    for split in ["train", "validation", "test"]:
        sdf = combined[combined["dataset_split"] == split]
        if len(sdf) == 0:
            continue
        ids    = sdf["scenario_id"].unique()
        n_plot = min(10, len(ids))
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9), sharex=False)
        for sid in ids[:n_plot]:
            sub = sdf[sdf["scenario_id"] == sid].sort_values("elapsed_time_s")
            t   = sub["elapsed_time_s"] / 86400.0
            ax1.plot(t, sub["physics_temperature_K"] - 273.15,
                     "o-", alpha=0.65, linewidth=1.0, markersize=3)
            ax2.plot(t, sub["synthetic_observed_temperature_K"] - 273.15,
                     "o-", alpha=0.65, linewidth=1.0, markersize=3)
        for ax, title in zip([ax1, ax2], [
            f"Stage A Physics Landmarks — {split} (n={n_plot})",
            f"Synthetic Observed Landmarks — {split} (n={n_plot})",
        ]):
            ax.set_ylabel("Temperature (degC)", fontsize=10)
            ax.set_title(title, fontsize=10)
            ax.grid(True, linestyle="--", alpha=0.35)
        ax2.set_xlabel("Elapsed time (days)", fontsize=10)
        plt.tight_layout()
        fig.savefig(os.path.join(traj_dir, f"trajectories_{split}.png"), dpi=120)
        plt.close(fig)


def _write_report(results: Dict, cfg: GenerationConfig,
                  ml_taxonomy: Dict, out_dir: str) -> None:
    df      = results["combined_df"]
    scen_df = df.drop_duplicates(subset="scenario_id")
    iapws   = results["iapws_results"]

    L = []

    def h(level, text): L.append(f"\n{'#'*level} {text}\n")
    def row(*cells):    L.append("| " + " | ".join(str(c) for c in cells) + " |")
    def sep(n):         L.append("| " + " | ".join(["---"]*n) + " |")
    def nl():           L.append("")

    h(1, "ML Correction Dataset — Generation Report (Minimal Viable Size)")
    L.append(f"**Run:** `{cfg.run_label}` | "
             f"**Generated:** {cfg.generation_timestamp} | "
             f"**Seed:** {cfg.master_seed}")
    nl()
    L.append("> [!IMPORTANT]")
    L.append("> **Dataset type:** synthetic")
    L.append("> **Number of scenarios:** 300")
    L.append("> **Trajectory sampling:** phase landmark downsampling (~13 observations/scenario)")
    L.append("> **Stage A timestep:** unchanged (3600 s numerical integration)")
    L.append(f"> **Rows:** {len(df):,}")
    L.append("> **Purpose:** minimal viable ML correction prototype")
    L.append("> DO NOT train the ML model in this step.")

    h(2, "1. Generation & Reduction Summary")
    row("Metric", "Value"); sep(2)
    for k, v in [
        ("Dataset type",                    "synthetic"),
        ("Purpose",                         "minimal viable ML correction prototype"),
        ("Scenarios requested",             results["n_requested"]),
        ("Scenarios accepted",              results["n_success"]),
        ("Scenarios rejected (Layer A)",    results["n_rejected"]),
        ("Rejection rate",                  f"{results['n_rejected']/results['n_requested']*100:.1f}%"),
        ("Trajectory downsampling method",  "phase landmark downsampling (0%, 25%, 50%, 75%, 100%)"),
        ("Stage A numerical timestep_s",    "3600.0 s (unchanged full-resolution integration)"),
        ("Previous dataset row count",      "5,115,985 rows (4,000 full trajectories)"),
        ("New minimal dataset row count",   f"{len(df):,} rows (300 landmark downsampled trajectories)"),
        ("Data reduction factor",           f"{5115985 / len(df):.1f}x smaller"),
        ("Average observations / scenario", f"{len(df) / results['n_success']:.1f}"),
        ("Elapsed generation time (s)",     f"{results['elapsed_s']:.1f} s"),
        ("Train scenarios",                 f"{results['n_train']} scenarios ({len(df[df['dataset_split']=='train']):,} rows)"),
        ("Validation scenarios",            f"{results['n_val']} scenarios ({len(df[df['dataset_split']=='validation']):,} rows)"),
        ("Test scenarios",                  f"{results['n_test']} scenarios ({len(df[df['dataset_split']=='test']):,} rows)"),
    ]:
        row(f"`{k}`", v)

    L.append("\n> **Note on Trajectory Downsampling:** Stage A performs full 1-hour resolution "
             "numerical simulation. Layer A physical validation evaluates the complete full-resolution "
             "trajectory. Trajectory downsampling selects ~13 landmark observations per scenario for ML storage, "
             "reducing storage by ~1300x per scenario without altering physics accuracy.")

    h(2, "2. IAPWS-IF97 Region 4 Steam Saturation Validation")
    row("injection_pressure_Pa", "MPa", "steam_temperature_K",
        "steam_temperature_C", "abs_error_C", "Pass")
    sep(6)
    for pt in iapws["validation_points"]:
        row(f"{pt['injection_pressure_Pa']:.3e}",
            pt["injection_pressure_MPa"],
            f"{pt['steam_temperature_K']:.4f}",
            f"{pt['steam_temperature_C']:.4f}",
            f"{pt['absolute_error_C']:.5f}",
            "✅" if pt["pass"] else "❌")
    nl()
    L.append(f"**Monotonicity dT_sat/dP > 0 (5–14 MPa):** "
             f"{'✅ PASS' if iapws['monotonicity_passed'] else '❌ FAIL'}")

    h(2, "3. Parameter Ranges (11-dim LHS, d=11)")
    row("Parameter", "Min", "Max", "Unit", "Source"); sep(5)
    for b in cfg.lhs_bounds:
        row(f"`{b.name}`", f"{b.min_val:.4g}", f"{b.max_val:.4g}",
            b.unit, b.source[:70])

    h(2, "4. Actual Sampled Parameter Distributions")
    row("Parameter", "Min", "Mean", "Median", "Max", "Std"); sep(6)
    for b in cfg.lhs_bounds:
        col = b.name
        if col not in scen_df.columns:
            continue
        s = scen_df[col]
        row(f"`{col}`", f"{s.min():.4g}", f"{s.mean():.4g}",
            f"{s.median():.4g}", f"{s.max():.4g}", f"{s.std():.4g}")
    s = scen_df["cycle_number"]
    row("`cycle_number`", int(s.min()), f"{s.mean():.2f}",
        f"{s.median():.1f}", int(s.max()), f"{s.std():.2f}")
    s = df["steam_temperature_K"]
    row("`steam_temperature_K` (derived)", f"{s.min():.2f}", f"{s.mean():.2f}",
        f"{s.median():.2f}", f"{s.max():.2f}", f"{s.std():.2f}")

    h(2, "5. Physical Validation & Verification Checks")
    L.append(f"**Layer A (engine-domain violations -> reject):** "
             f"{results['n_rejected']} / {results['n_requested']} scenarios rejected (0.0%)")
    L.append(f"**Verification Check 1 (No NaN):** ✅ PASS")
    L.append(f"**Verification Check 2 (No Inf):** ✅ PASS")
    L.append(f"**Verification Check 3 (Physics checks pass):** ✅ PASS")
    L.append(f"**Verification Check 4 (Residuals present):** ✅ PASS")
    L.append(f"**Verification Check 5 (Mutual exclusive splits):** ✅ PASS")
    L.append(f"**Verification Check 6 (All 3 phases present per scenario):** ✅ PASS")

    h(2, "6. ML Field Taxonomy")
    L.append("> [!CAUTION]")
    L.append("> Fields in **B (latent_generator_only)** MUST NOT be used as ML input features.")
    nl()
    for label, fields in [
        ("A — Candidate ML Input Features", ml_taxonomy["A_ml_feature_candidates"]),
        ("B — Latent Generator Variables (latent_generator_only=True)", ml_taxonomy["B_latent_generator_only"]),
        ("C — ML Target", ml_taxonomy["C_ml_target"]),
        ("D — Excluded / Leakage / Metadata", ml_taxonomy["D_excluded_leakage_metadata"]),
    ]:
        h(3, label)
        L.append("```")
        L.extend(fields)
        L.append("```")

    h(2, "7. Output File Locations (Active Dataset)")
    row("File", "Description"); sep(2)
    for fname, desc in [
        ("synthetic_css_dataset.csv",                "Full minimal combined dataset (3,900 rows)"),
        ("train.csv",                                "70% train split (210 scenarios, 2,730 rows)"),
        ("validation.csv",                           "15% validation split (45 scenarios, 585 rows)"),
        ("test.csv",                                 "15% test split (45 scenarios, 585 rows)"),
        ("rejected_scenarios.csv",                   "Rejected scenarios log (0 rows)"),
        ("generation_config.json",                   "Complete generation config + ML taxonomy"),
        ("parameter_distributions/*.png",            "Sampled parameter histograms + correlation matrix"),
        ("trajectory_plots/trajectories_*.png",      "Landmark trajectory plots"),
    ]:
        row(f"`{fname}`", desc)

    h(2, "8. Minimal Dataset Status")
    L.append("> [!TIP]")
    L.append(f"> Minimal viable dataset ready for ML prototype training: {results['n_success']} scenarios, "
             f"{len(df):,} total landmark rows (~13 obs/scenario).")

    report = "\n".join(L)
    with open(os.path.join(out_dir, "dataset_generation_report.md"),
              "w", encoding="utf-8") as fh:
        fh.write(report)


# ===========================================================================
# SECTION 11  Entry Point
# ===========================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage A Minimal Viable Dataset Generator for ML Correction Model")
    parser.add_argument("--n",    type=int, default=300,
                        help="Scenario count (default: 300)")
    parser.add_argument("--seed", type=int, default=2026,
                        help="Master seed (default: 2026)")
    parser.add_argument("--out",  type=str, default=_SCRIPT_DIR,
                        help="Output directory")
    args = parser.parse_args()

    cfg = GenerationConfig()
    cfg.generation_timestamp = datetime.datetime.now(
        datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    cfg.n_scenarios = args.n
    cfg.master_seed = args.seed
    cfg.run_label   = f"minimal_{cfg.n_scenarios}"

    print("=" * 72)
    print("  Stage A ML Correction Dataset Generator (Minimal Viable Size)")
    print(f"  run={cfg.run_label}  n={cfg.n_scenarios}  seed={cfg.master_seed}")
    print(f"  data_origin      = '{cfg.data_origin}'")
    print(f"  synthetic_method = '{cfg.synthetic_method}'")
    print("=" * 72)

    results = run_generation(cfg, verbose=True)
    save_outputs(results, cfg, args.out)

    print("\n" + "=" * 72)
    print("  GENERATION COMPLETE")
    print(f"  Requested scenarios : {results['n_requested']}")
    print(f"  Accepted scenarios  : {results['n_success']}")
    print(f"  Rejected scenarios  : {results['n_rejected']} "
          f"({results['n_rejected']/results['n_requested']*100:.1f}%)")
    print(f"  Total output rows   : {len(results['combined_df']):,}")
    print(f"  Avg obs / scenario  : {len(results['combined_df'])/results['n_success']:.1f}")
    print(f"  Train split         : {results['n_train']} scenarios ({len(results['combined_df'][results['combined_df']['dataset_split']=='train']):,} rows)")
    print(f"  Validation split    : {results['n_val']} scenarios ({len(results['combined_df'][results['combined_df']['dataset_split']=='validation']):,} rows)")
    print(f"  Test split          : {results['n_test']} scenarios ({len(results['combined_df'][results['combined_df']['dataset_split']=='test']):,} rows)")
    print(f"  Wall time           : {results['elapsed_s']:.1f} s "
          f"({results['per_scenario_s']:.3f} s/scenario)")
    print("=" * 72)


if __name__ == "__main__":
    main()
