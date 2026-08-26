"""
features.py
-----------
Feature engineering for the CSS thermal ML residual-correction model.

Architecture
------------
The ML model learns:
    R(t) = T_synthetic_observed(t) - T_physics(t)

and predicts:
    R_hat(t) = f(X(t))

Then:
    T_corrected = T_physics + R_hat

Stage A physics engine remains authoritative and unmodified.

CRITICAL: Forbidden columns (latent generator variables, targets,
          identifiers) must NEVER appear in the feature matrix.
"""
from __future__ import annotations

from typing import List, Optional
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Forbidden columns — leakage prevention
# MUST NOT appear in the ML feature matrix under any circumstances.
# ---------------------------------------------------------------------------
FORBIDDEN_COLUMNS: List[str] = [
    # ML targets (direct leakage of what we want to predict)
    "temperature_residual_K",
    "relative_temperature_residual",
    "synthetic_observed_temperature_K",

    # Latent generator variables (would leak the synthetic perturbation process)
    "heat_loss_factor",
    "U_effective",
    "heterogeneity_factor",
    "cycle_bias_temperature_K",
    "cycle_bias_factor",   # alias
    "measurement_noise_K",
    "latent_generator_only",

    # Identifiers and metadata (not inference-time observables)
    "scenario_id",
    "trajectory_id",
    "data_origin",
    "synthetic_method",
    "source_analog",
    "steam_temperature_source",
    "steam_temperature_derived",
    "steam_temperature_not_sampled",
    "eta_thermal_source",
    "eta_thermal_sampling_status",
    "dataset_split",
    "physics_validation_passed",
    "rejection_reason",
    "perturbation_clipped",

    # Duplicate reservoir temperature column (keep only one)
    "reservoir_temperature_initial_K",
]

# ---------------------------------------------------------------------------
# Candidate raw feature columns (from actual dataset schema)
# ---------------------------------------------------------------------------
RAW_FEATURE_COLUMNS: List[str] = [
    # Temporal / cycle context
    "cycle_number",
    "time_s",
    "elapsed_time_s",

    # Operational parameters
    "steam_volume_m3",
    "steam_quality",
    "injection_pressure_Pa",
    "steam_temperature_K",
    "injection_duration_s",
    "soak_duration_s",
    "production_duration_s",

    # Reservoir parameters
    "initial_reservoir_temperature_K",
    "reservoir_pressure_initial_Pa",
    "rock_thermal_conductivity_W_mK",
    "porosity",
    "net_pay_m",

    # Model parameters
    "U_physics",
    "eta_thermal",

    # Stage A physics outputs
    "physics_temperature_K",
    "physics_thermal_energy_J",
    "physics_heat_loss_cumulative_J",
    "physics_heated_radius_m",
    "physics_viscosity_Pa_s",
    "physics_thermal_benefit_index",
    "physics_production_potential_index",
    "physics_peak_temperature_K",
    "physics_end_of_injection_temperature_K",
    "physics_end_of_soak_temperature_K",
    "physics_end_of_production_temperature_K",
]

# Phase categories (one-hot encoded)
PHASE_VALUES = ["injection", "soak", "production"]

# Derived feature names
DERIVED_FEATURE_COLUMNS: List[str] = [
    "delta_T_physics",
    "normalized_thermal_state",
    "temperature_headroom",
    "delta_T_from_injection_end",
    "delta_T_from_soak_end",
    "phase_injection",
    "phase_soak",
    "phase_production",
]

# Final ordered feature list used for training and inference
FINAL_FEATURE_COLUMNS: List[str] = (
    RAW_FEATURE_COLUMNS + DERIVED_FEATURE_COLUMNS
)

# Target columns
TARGET_ABSOLUTE = "temperature_residual_K"
TARGET_RELATIVE = "relative_temperature_residual"

_EPS = 1.0  # denominator floor to avoid division by zero


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute derived physics-informed features in place (returns new df).

    All derived features are computable at inference time from observable
    inputs and Stage A physics outputs. No latent generator variables used.
    """
    df = df.copy()

    T0 = df["initial_reservoir_temperature_K"]
    T_phys = df["physics_temperature_K"]
    T_steam = df["steam_temperature_K"]

    # Temperature rise above reservoir baseline
    df["delta_T_physics"] = T_phys - T0

    # Normalised thermal state: fraction of max possible temperature rise
    denom_norm = (T_steam - T0).clip(lower=_EPS)
    df["normalized_thermal_state"] = (T_phys - T0) / denom_norm

    # Remaining headroom before steam temperature ceiling
    df["temperature_headroom"] = T_steam - T_phys

    # How far below end-of-injection temperature are we?
    T_end_inj = df.get("physics_end_of_injection_temperature_K",
                        pd.Series(np.nan, index=df.index))
    df["delta_T_from_injection_end"] = T_phys - T_end_inj

    # How far below end-of-soak temperature are we?
    T_end_soak = df.get("physics_end_of_soak_temperature_K",
                         pd.Series(np.nan, index=df.index))
    df["delta_T_from_soak_end"] = T_phys - T_end_soak

    # Phase one-hot encoding (avoids ordinal encoding for tree models)
    for ph in PHASE_VALUES:
        df[f"phase_{ph}"] = (df["phase"] == ph).astype(int)

    return df


def get_feature_matrix(df: pd.DataFrame,
                       feature_list: Optional[List[str]] = None) -> pd.DataFrame:
    """Return the feature matrix X from a dataframe.

    Args:
        df: Input dataframe (must already have derived features added).
        feature_list: Optional explicit feature list; defaults to FINAL_FEATURE_COLUMNS.

    Returns:
        pd.DataFrame of features only, with no forbidden columns.
    """
    if feature_list is None:
        feature_list = FINAL_FEATURE_COLUMNS

    # Safety: strip forbidden columns
    clean = [c for c in feature_list
             if c not in FORBIDDEN_COLUMNS and c in df.columns]

    # Warn about missing columns
    missing = [c for c in feature_list
               if c not in FORBIDDEN_COLUMNS and c not in df.columns]
    if missing:
        import warnings
        warnings.warn(f"Requested features not in dataframe: {missing}", stacklevel=2)

    return df[clean].copy()


def check_no_leakage(X: pd.DataFrame) -> None:
    """Assert that no forbidden columns are present in the feature matrix.

    Raises:
        ValueError: If any forbidden column is found.
    """
    leakers = [c for c in X.columns if c in FORBIDDEN_COLUMNS]
    if leakers:
        raise ValueError(
            f"FEATURE LEAKAGE DETECTED: forbidden columns in feature matrix: {leakers}"
        )


def reconstruct_absolute_from_relative(
    relative_pred: np.ndarray,
    T_physics: np.ndarray,
    T_initial: np.ndarray,
) -> np.ndarray:
    """Convert relative residual prediction to absolute temperature residual.

    R_hat = r_hat * max(T_physics - T_initial, eps)
    """
    denom = np.maximum(T_physics - T_initial, _EPS)
    return relative_pred * denom
