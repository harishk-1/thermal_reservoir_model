"""
evaluate.py
-----------
Evaluation metrics and constraint layer for the CSS ML correction model.

Physical Constraint Layer:
    T_corrected >= T_initial - 5 K
    T_corrected <= T_steam + 10 K

These are Stage A observation bounds; never silently clip without recording.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    label: str = "") -> Dict[str, float]:
    """Compute MAE, RMSE, R², and mean bias for a set of predictions."""
    residuals = y_pred - y_true
    n = len(y_true)
    mae  = float(np.mean(np.abs(residuals)))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1.0 - np.sum(residuals ** 2) / ss_tot) if ss_tot > 1e-12 else float("nan")
    bias = float(np.mean(residuals))
    return {"label": label, "n": n, "mae": mae, "rmse": rmse, "r2": r2, "bias": bias}


def pct_improvement(error_physics: float, error_corrected: float) -> float:
    """Percentage improvement: (err_phys - err_corrected) / err_phys * 100."""
    if abs(error_physics) < 1e-12:
        return float("nan")
    return (error_physics - error_corrected) / error_physics * 100.0


def evaluate_temperature_correction(
    df: pd.DataFrame,
    T_corrected_col: str = "corrected_temperature_K",
) -> Dict[str, float]:
    """Evaluate final temperature correction vs physics baseline.

    Compares T_corrected against T_synthetic_observed as the 'truth'.
    Also computes T_physics error as the baseline.

    Returns dict with both physics and corrected metrics plus % improvement.
    """
    T_true   = df["synthetic_observed_temperature_K"].values
    T_phys   = df["physics_temperature_K"].values
    T_corr   = df[T_corrected_col].values

    phys_m = compute_metrics(T_true, T_phys,   label="physics_only")
    corr_m = compute_metrics(T_true, T_corr,   label="corrected")

    return {
        "physics_mae":    phys_m["mae"],
        "corrected_mae":  corr_m["mae"],
        "physics_rmse":   phys_m["rmse"],
        "corrected_rmse": corr_m["rmse"],
        "physics_r2":     phys_m["r2"],
        "corrected_r2":   corr_m["r2"],
        "physics_bias":   phys_m["bias"],
        "corrected_bias": corr_m["bias"],
        "mae_improvement_pct":  pct_improvement(phys_m["mae"],  corr_m["mae"]),
        "rmse_improvement_pct": pct_improvement(phys_m["rmse"], corr_m["rmse"]),
        "n": len(df),
    }


# ---------------------------------------------------------------------------
# Physical constraint layer
# ---------------------------------------------------------------------------

def apply_physical_constraints(
    T_physics: np.ndarray,
    T_initial: np.ndarray,
    T_steam: np.ndarray,
    predicted_residual: np.ndarray,
    floor_below_baseline_K: float = 5.0,
    ceiling_above_steam_K:  float = 10.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply physical constraint layer to predicted corrected temperatures.

    Constraints:
        T_corrected >= T_initial - 5.0  (floor)
        T_corrected <= T_steam + 10.0   (ceiling)

    Never silently clips. Returns three arrays:
        T_corrected_raw   — unconstrained prediction (T_physics + residual)
        T_corrected       — after constraint clipping
        constraint_applied — boolean array: True where a constraint was active

    Args:
        T_physics:         Stage A physics temperature [K]
        T_initial:         Reservoir initial temperature [K]
        T_steam:           Injection steam saturation temperature [K]
        predicted_residual: ML predicted residual [K]
        floor_below_baseline_K: Floor = T_initial - this value
        ceiling_above_steam_K:  Ceiling = T_steam + this value
    """
    T_raw = T_physics + predicted_residual
    T_floor   = T_initial - floor_below_baseline_K
    T_ceiling = T_steam   + ceiling_above_steam_K

    constraint_applied = (T_raw < T_floor) | (T_raw > T_ceiling)
    T_constrained = np.clip(T_raw, T_floor, T_ceiling)

    return T_raw, T_constrained, constraint_applied


# ---------------------------------------------------------------------------
# Phase-wise evaluation
# ---------------------------------------------------------------------------

def evaluate_by_phase(
    df: pd.DataFrame,
    T_corrected_col: str = "corrected_temperature_K",
) -> pd.DataFrame:
    """Per-phase evaluation of temperature correction vs physics."""
    rows = []
    for phase in ["injection", "soak", "production"]:
        sub = df[df["phase"] == phase]
        if len(sub) == 0:
            continue
        m = evaluate_temperature_correction(sub, T_corrected_col=T_corrected_col)
        m["phase"] = phase
        rows.append(m)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Cycle-wise evaluation
# ---------------------------------------------------------------------------

def evaluate_by_cycle(
    df: pd.DataFrame,
    T_corrected_col: str = "corrected_temperature_K",
) -> pd.DataFrame:
    """Per-cycle evaluation of temperature correction vs physics."""
    rows = []
    for cycle in sorted(df["cycle_number"].unique()):
        sub = df[df["cycle_number"] == cycle]
        if len(sub) == 0:
            continue
        m = evaluate_temperature_correction(sub, T_corrected_col=T_corrected_col)
        m["cycle_number"] = int(cycle)
        rows.append(m)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Residual-target metrics (directly on predicted vs true residual)
# ---------------------------------------------------------------------------

def evaluate_residual_prediction(
    df: pd.DataFrame,
    pred_col: str = "predicted_temperature_residual_K",
    true_col: str = "temperature_residual_K",
) -> Dict[str, float]:
    """Evaluate the raw residual prediction accuracy."""
    y_true = df[true_col].values
    y_pred = df[pred_col].values
    return compute_metrics(y_true, y_pred, label="residual_prediction")


# ---------------------------------------------------------------------------
# Permutation feature importance
# ---------------------------------------------------------------------------

def permutation_importance(
    model,
    X: pd.DataFrame,
    y: np.ndarray,
    metric: str = "mae",
    n_repeats: int = 5,
    rng: Optional[np.random.Generator] = None,
) -> pd.Series:
    """Model-agnostic permutation importance.

    Computes increase in error when each feature is randomly permuted.
    Higher = more important.

    Args:
        model:     Fitted model with .predict(X) method.
        X:         Feature DataFrame.
        y:         True target values.
        metric:    "mae" | "rmse".
        n_repeats: Number of permutations per feature.
        rng:       Optional random number generator for reproducibility.

    Returns:
        pd.Series of mean importance scores, sorted descending.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    baseline_pred = model.predict(X)
    if metric == "mae":
        def err(pred): return float(np.mean(np.abs(pred - y)))
    else:
        def err(pred): return float(np.sqrt(np.mean((pred - y) ** 2)))

    baseline_error = err(baseline_pred)

    importances = {}
    X_arr = X.values.copy()
    cols   = list(X.columns)

    for j, col in enumerate(cols):
        scores = []
        for _ in range(n_repeats):
            X_perm = X_arr.copy()
            X_perm[:, j] = rng.permutation(X_perm[:, j])
            perm_df = pd.DataFrame(X_perm, columns=cols)
            perm_pred = model.predict(perm_df)
            scores.append(err(perm_pred) - baseline_error)
        importances[col] = float(np.mean(scores))

    return pd.Series(importances, name="permutation_importance").sort_values(ascending=False)
