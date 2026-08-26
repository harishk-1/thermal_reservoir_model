"""
test_ml_correction.py
---------------------
Tests for Stage B ML Physics-Correction model integrity and functional constraints:
1. Feature leakage check
2. Target correctness check
3. Split integrity check
4. Prediction identity check (B0 model)
5. Physical constraint behavior check
6. Reproducibility check
"""
import os
import sys
import numpy as np
import pandas as pd

TEST_ROOT = os.path.dirname(os.path.abspath(__file__)) # tests/ml_correction
TRM_ROOT = os.path.abspath(os.path.join(TEST_ROOT, "..", "..")) # thermal_reservoir_model
SRC_ROOT = os.path.join(TRM_ROOT, "src")

for p in [SRC_ROOT, TRM_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

from ml_correction.features import (
    FORBIDDEN_COLUMNS,
    add_derived_features,
    check_no_leakage,
    get_feature_matrix,
)
from ml_correction.models import PhysicsOnlyModel, XGBoostResidualModel, ModelConfig
from ml_correction.evaluate import apply_physical_constraints

DATA_DIR = os.path.join(TRM_ROOT, "data", "synthetic")


def test_feature_leakage_detection():
    """Verify that check_no_leakage raises ValueError if forbidden columns are present."""
    bad_df = pd.DataFrame({
        "cycle_number": [1],
        "physics_temperature_K": [350.0],
        "heat_loss_factor": [1.1],  # forbidden!
    })

    raised = False
    try:
        check_no_leakage(bad_df)
    except ValueError as e:
        if "FEATURE LEAKAGE DETECTED" in str(e):
            raised = True
    assert raised, "check_no_leakage failed to raise ValueError on forbidden columns!"


def test_target_correctness():
    """Verify that temperature_residual_K == synthetic_observed_temperature_K - physics_temperature_K."""
    df_path = os.path.join(DATA_DIR, "synthetic_css_dataset.csv")
    if not os.path.exists(df_path):
        print("Skipping test_target_correctness (dataset missing)")
        return

    df = pd.read_csv(df_path)
    calc_res = df["synthetic_observed_temperature_K"] - df["physics_temperature_K"]
    diff = np.abs(df["temperature_residual_K"] - calc_res)

    assert (diff < 1e-4).all(), f"Target mismatch detected! Max diff: {diff.max()}"


def test_split_integrity():
    """Verify that scenario IDs in train, val, test splits are mutually exclusive."""
    train_path = os.path.join(DATA_DIR, "train.csv")
    val_path = os.path.join(DATA_DIR, "validation.csv")
    test_path = os.path.join(DATA_DIR, "test.csv")

    if not (os.path.exists(train_path) and os.path.exists(val_path) and os.path.exists(test_path)):
        print("Skipping test_split_integrity (split files missing)")
        return

    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)
    df_test = pd.read_csv(test_path)

    train_scenarios = set(df_train["scenario_id"].unique())
    val_scenarios = set(df_val["scenario_id"].unique())
    test_scenarios = set(df_test["scenario_id"].unique())

    assert len(train_scenarios & val_scenarios) == 0, "Train & Val scenarios overlap!"
    assert len(train_scenarios & test_scenarios) == 0, "Train & Test scenarios overlap!"
    assert len(val_scenarios & test_scenarios) == 0, "Val & Test scenarios overlap!"


def test_prediction_identity_b0():
    """Verify that Physics-Only baseline returns zero residual and uncorrected physics temperature."""
    b0 = PhysicsOnlyModel()
    X = pd.DataFrame({"cycle_number": [1, 2], "physics_temperature_K": [350.0, 400.0]})
    res = b0.predict(X)

    assert (res == 0.0).all(), "Physics-only model must predict 0 residual"


def test_physical_constraint_behavior():
    """Verify physical constraint layer clips temperatures below T_init - 5K or above T_steam + 10K."""
    T_phys = np.array([350.0, 500.0, 310.0])
    T_init = np.array([313.15, 313.15, 313.15])
    T_steam = np.array([550.0, 550.0, 550.0])

    res = np.array([-50.0, 100.0, 0.0])

    T_raw, T_constrained, constraint_applied = apply_physical_constraints(
        T_phys, T_init, T_steam, res
    )

    assert abs(T_constrained[0] - 308.15) < 1e-4, "Floor clipping failed"
    assert abs(T_constrained[1] - 560.0) < 1e-4, "Ceiling clipping failed"
    assert abs(T_constrained[2] - 310.0) < 1e-4, "Unclipped value altered"

    assert constraint_applied[0] == True
    assert constraint_applied[1] == True
    assert constraint_applied[2] == False


def test_reproducibility():
    """Verify that training XGBoost with the same seed yields identical predictions."""
    X = pd.DataFrame({
        "cycle_number": np.random.randint(1, 7, 50),
        "physics_temperature_K": np.random.uniform(320, 500, 50),
        "steam_temperature_K": np.random.uniform(500, 600, 50),
        "initial_reservoir_temperature_K": np.full(50, 313.15),
        "time_s": np.random.uniform(0, 1e6, 50),
        "elapsed_time_s": np.random.uniform(0, 1e6, 50),
        "steam_volume_m3": np.random.uniform(500, 3000, 50),
        "steam_quality": np.random.uniform(0.7, 0.95, 50),
        "injection_pressure_Pa": np.random.uniform(5e6, 14e6, 50),
        "injection_duration_s": np.random.uniform(1e5, 1e6, 50),
        "soak_duration_s": np.random.uniform(1e5, 5e5, 50),
        "production_duration_s": np.random.uniform(1e6, 5e6, 50),
        "reservoir_pressure_initial_Pa": np.full(50, 1.1e7),
        "rock_thermal_conductivity_W_mK": np.full(50, 2.1),
        "porosity": np.full(50, 0.22),
        "net_pay_m": np.full(50, 14.0),
        "U_physics": np.full(50, 2.0),
        "eta_thermal": np.full(50, 0.60),
        "physics_thermal_energy_J": np.random.uniform(1e11, 1e12, 50),
        "physics_heat_loss_cumulative_J": np.random.uniform(1e10, 1e11, 50),
        "physics_heated_radius_m": np.random.uniform(5, 30, 50),
        "physics_viscosity_Pa_s": np.random.uniform(0.01, 10, 50),
        "physics_thermal_benefit_index": np.random.uniform(0, 1, 50),
        "physics_production_potential_index": np.random.uniform(0, 1, 50),
        "physics_peak_temperature_K": np.random.uniform(400, 550, 50),
        "physics_end_of_injection_temperature_K": np.random.uniform(400, 550, 50),
        "physics_end_of_soak_temperature_K": np.random.uniform(350, 500, 50),
        "physics_end_of_production_temperature_K": np.random.uniform(320, 400, 50),
        "delta_T_physics": np.random.uniform(10, 150, 50),
        "normalized_thermal_state": np.random.uniform(0, 1, 50),
        "temperature_headroom": np.random.uniform(0, 150, 50),
        "delta_T_from_injection_end": np.random.uniform(-50, 0, 50),
        "delta_T_from_soak_end": np.random.uniform(-50, 0, 50),
        "phase_injection": np.zeros(50),
        "phase_soak": np.zeros(50),
        "phase_production": np.ones(50),
    })
    y = np.random.normal(0, 5, 50)

    cfg = ModelConfig("xgboost", "temperature_residual_K", list(X.columns), seed=2026)
    m1 = XGBoostResidualModel(cfg=cfg, seed=2026)
    m1.fit(X, y)
    p1 = m1.predict(X)

    m2 = XGBoostResidualModel(cfg=cfg, seed=2026)
    m2.fit(X, y)
    p2 = m2.predict(X)

    np.testing.assert_allclose(p1, p2, rtol=1e-5, atol=1e-5)
