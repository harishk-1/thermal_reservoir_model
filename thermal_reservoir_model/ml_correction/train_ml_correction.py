"""
train_ml_correction.py
----------------------
Main execution script for training, evaluating, and validating the Stage B ML
Physics-Correction model for the CSS thermal engine.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Path setup to import engine and ml_correction modules
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) # thermal_reservoir_model/ml_correction
TRM_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..")) # thermal_reservoir_model
SRC_DIR = os.path.join(TRM_DIR, "src")

for p in [SRC_DIR, TRM_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from ml_correction.features import (
    FINAL_FEATURE_COLUMNS,
    FORBIDDEN_COLUMNS,
    TARGET_ABSOLUTE,
    TARGET_RELATIVE,
    add_derived_features,
    check_no_leakage,
    get_feature_matrix,
    reconstruct_absolute_from_relative,
)
from ml_correction.models import (
    BaseResidualModel,
    HistGBResidualModel,
    MeanResidualModel,
    ModelConfig,
    PhysicsOnlyModel,
    RidgeResidualModel,
    XGBoostResidualModel,
    make_model,
    save_model,
)
from ml_correction.evaluate import (
    apply_physical_constraints,
    compute_metrics,
    evaluate_by_cycle,
    evaluate_by_phase,
    evaluate_residual_prediction,
    evaluate_temperature_correction,
    permutation_importance,
)

DATA_DIR = os.path.join(TRM_DIR, "data", "synthetic")
OUTPUT_DIR = SCRIPT_DIR
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
REPORTS_DIR = os.path.join(TRM_DIR, "reports")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")

SEED = 2026


def load_and_preprocess_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, val, test splits and full dataset CSV, adding derived features."""
    train_path = os.path.join(DATA_DIR, "train.csv")
    val_path = os.path.join(DATA_DIR, "validation.csv")
    test_path = os.path.join(DATA_DIR, "test.csv")
    full_path = os.path.join(DATA_DIR, "synthetic_css_dataset.csv")

    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)
    df_test = pd.read_csv(test_path)
    df_full = pd.read_csv(full_path)

    df_train = add_derived_features(df_train)
    df_val = add_derived_features(df_val)
    df_test = add_derived_features(df_test)
    df_full = add_derived_features(df_full)

    return df_train, df_val, df_test, df_full


def run_model_comparison(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
) -> pd.DataFrame:
    """Train and evaluate baseline and candidate models on absolute & relative targets."""
    results = []

    X_train = get_feature_matrix(df_train)
    X_val = get_feature_matrix(df_val)

    check_no_leakage(X_train)
    check_no_leakage(X_val)

    y_train_abs = df_train[TARGET_ABSOLUTE].values
    y_val_abs = df_val[TARGET_ABSOLUTE].values

    y_train_rel = df_train[TARGET_RELATIVE].values
    y_val_rel = df_val[TARGET_RELATIVE].values

    models_to_test = [
        ("B0_Physics_Only", "physics_only", TARGET_ABSOLUTE, None),
        ("B1_Mean_Residual", "mean_residual", TARGET_ABSOLUTE, None),
        ("B2_Ridge_Abs", "ridge", TARGET_ABSOLUTE, ModelConfig("ridge", TARGET_ABSOLUTE, FINAL_FEATURE_COLUMNS, SEED, ridge_alpha=1.0)),
        ("B2_Ridge_Rel", "ridge", TARGET_RELATIVE, ModelConfig("ridge", TARGET_RELATIVE, FINAL_FEATURE_COLUMNS, SEED, ridge_alpha=1.0)),
        ("B3_XGBoost_Abs", "xgboost", TARGET_ABSOLUTE, ModelConfig("xgboost", TARGET_ABSOLUTE, FINAL_FEATURE_COLUMNS, SEED, xgb_n_estimators=300, xgb_max_depth=4, xgb_learning_rate=0.05)),
        ("B3_XGBoost_Rel", "xgboost", TARGET_RELATIVE, ModelConfig("xgboost", TARGET_RELATIVE, FINAL_FEATURE_COLUMNS, SEED, xgb_n_estimators=300, xgb_max_depth=4, xgb_learning_rate=0.05)),
        ("B4_HistGB_Abs", "hist_gb", TARGET_ABSOLUTE, ModelConfig("hist_gb", TARGET_ABSOLUTE, FINAL_FEATURE_COLUMNS, SEED, hgb_max_iter=300, hgb_max_depth=4, hgb_learning_rate=0.05)),
        ("B4_HistGB_Rel", "hist_gb", TARGET_RELATIVE, ModelConfig("hist_gb", TARGET_RELATIVE, FINAL_FEATURE_COLUMNS, SEED, hgb_max_iter=300, hgb_max_depth=4, hgb_learning_rate=0.05)),
    ]

    for name, mtype, target_type, cfg in models_to_test:
        model = make_model(mtype, target=target_type, seed=SEED, cfg=cfg)
        y_tr = y_train_abs if target_type == TARGET_ABSOLUTE else y_train_rel

        if mtype in ("xgboost", "xgb"):
            model.fit(X_train, y_tr, X_val, y_val_abs if target_type == TARGET_ABSOLUTE else y_val_rel)
        else:
            model.fit(X_train, y_tr)

        raw_pred = model.predict(X_val)
        if target_type == TARGET_RELATIVE:
            pred_abs = reconstruct_absolute_from_relative(
                raw_pred,
                df_val["physics_temperature_K"].values,
                df_val["initial_reservoir_temperature_K"].values,
            )
        else:
            pred_abs = raw_pred

        res_metrics = compute_metrics(y_val_abs, pred_abs, label=name)

        T_phys = df_val["physics_temperature_K"].values
        T_init = df_val["initial_reservoir_temperature_K"].values
        T_steam = df_val["steam_temperature_K"].values

        _, T_corr, _ = apply_physical_constraints(
            T_phys, T_init, T_steam, pred_abs
        )
        val_df_copy = df_val.copy()
        val_df_copy["corrected_temperature_K"] = T_corr
        temp_metrics = evaluate_temperature_correction(val_df_copy, "corrected_temperature_K")

        results.append({
            "model_name": name,
            "model_type": mtype,
            "target": target_type,
            "res_val_mae": res_metrics["mae"],
            "res_val_rmse": res_metrics["rmse"],
            "res_val_r2": res_metrics["r2"],
            "res_val_bias": res_metrics["bias"],
            "temp_val_mae": temp_metrics["corrected_mae"],
            "temp_val_rmse": temp_metrics["corrected_rmse"],
            "temp_val_r2": temp_metrics["corrected_r2"],
            "mae_improvement_pct": temp_metrics["mae_improvement_pct"],
        })

    return pd.DataFrame(results)


def run_generalization_experiment(df_full: pd.DataFrame) -> Dict[str, Any]:
    """Train on cycles 1-4, test on cycles 5-6 to evaluate out-of-cycle generalization."""
    train_c14 = df_full[df_full["cycle_number"].isin([1, 2, 3, 4])].copy()
    test_c56 = df_full[df_full["cycle_number"].isin([5, 6])].copy()

    X_tr = get_feature_matrix(train_c14)
    y_tr = train_c14[TARGET_ABSOLUTE].values

    X_te = get_feature_matrix(test_c56)
    y_te = test_c56[TARGET_ABSOLUTE].values

    cfg = ModelConfig("xgboost", TARGET_ABSOLUTE, FINAL_FEATURE_COLUMNS, SEED)
    gen_model = XGBoostResidualModel(cfg=cfg, seed=SEED, target=TARGET_ABSOLUTE)
    gen_model.fit(X_tr, y_tr)

    pred_res = gen_model.predict(X_te)

    T_phys = test_c56["physics_temperature_K"].values
    T_init = test_c56["initial_reservoir_temperature_K"].values
    T_steam = test_c56["steam_temperature_K"].values

    _, T_corr, _ = apply_physical_constraints(T_phys, T_init, T_steam, pred_res)
    test_c56["corrected_temperature_K"] = T_corr

    eval_results = evaluate_temperature_correction(test_c56, "corrected_temperature_K")

    return {
        "n_train_samples": len(train_c14),
        "n_test_samples": len(test_c56),
        "eval_results": eval_results,
    }


def analyze_latent_identifiability(df_full: pd.DataFrame) -> Dict[str, float]:
    """Diagnostic check: analyze how well observable features explain latent variables."""
    from sklearn.ensemble import RandomForestRegressor

    X = get_feature_matrix(df_full)
    latents = ["heat_loss_factor", "heterogeneity_factor", "cycle_bias_temperature_K"]

    r2_scores = {}
    for lat in latents:
        if lat in df_full.columns:
            y = df_full[lat].values
            rf = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=SEED, n_jobs=-1)
            rf.fit(X, y)
            r2_scores[lat] = float(rf.score(X, y))

    return r2_scores


def generate_plots(df_test: pd.DataFrame, comp_df: pd.DataFrame, perm_imp: pd.Series):
    """Generate visual diagnostics for the evaluation report."""
    os.makedirs(PLOTS_DIR, exist_ok=True)

    plt.figure(figsize=(7, 6))
    T_obs = df_test["synthetic_observed_temperature_K"]
    T_phys = df_test["physics_temperature_K"]
    T_corr = df_test["corrected_temperature_K"]

    plt.scatter(T_obs, T_phys, alpha=0.4, label="Physics Engine Only", color="tab:red", s=15)
    plt.scatter(T_obs, T_corr, alpha=0.4, label="ML Corrected Physics", color="tab:blue", s=15)
    plt.plot([T_obs.min(), T_obs.max()], [T_obs.min(), T_obs.max()], "k--", label="1:1 Line (Perfect)")
    plt.xlabel("Synthetic Observed Temperature (K)")
    plt.ylabel("Model Predicted Temperature (K)")
    plt.title("Stage B ML Correction: Observed vs Predicted Temperature")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "scatter_observed_vs_predicted.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(8, 6))
    top15 = perm_imp.head(15).iloc[::-1]
    plt.barh(top15.index, top15.values, color="teal")
    plt.xlabel("MAE Increase on Feature Permutation (K)")
    plt.title("Top 15 Permutation Feature Importances (XGBoost Residual Model)")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "feature_importance.png"), dpi=200)
    plt.close()


def main():
    print("==========================================================")
    print("STAGE B ML PHYSICS-CORRECTION MODEL TRAINING & EVALUATION")
    print("==========================================================")

    df_train, df_val, df_test, df_full = load_and_preprocess_data()
    print(f"Loaded splits -> Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}")

    X_train = get_feature_matrix(df_train)
    check_no_leakage(X_train)
    print("Leakage verification check passed: 0 forbidden columns in X_train.")

    print("\nRunning baseline & candidate model benchmark...")
    comp_df = run_model_comparison(df_train, df_val)
    print(comp_df[["model_name", "target", "temp_val_mae", "temp_val_rmse", "temp_val_r2", "mae_improvement_pct"]].to_string(index=False))

    best_row = comp_df.sort_values("temp_val_mae").iloc[0]
    best_name = best_row["model_name"]
    best_mtype = best_row["model_type"]
    best_target = best_row["target"]
    print(f"\nBest performing model on validation set: {best_name} (Val MAE: {best_row['temp_val_mae']:.4f} K)")

    cfg = ModelConfig(best_mtype, best_target, FINAL_FEATURE_COLUMNS, SEED)
    final_model = make_model(best_mtype, target=best_target, seed=SEED, cfg=cfg)

    y_train = df_train[best_target].values
    X_val = get_feature_matrix(df_val)
    y_val = df_val[best_target].values

    if best_mtype in ("xgboost", "xgb"):
        final_model.fit(X_train, y_train, X_val, y_val)
    else:
        final_model.fit(X_train, y_train)

    save_path = os.path.join(MODELS_DIR, "best_ml_correction_model.pkl")
    save_model(final_model, save_path)
    print(f"Saved final model to: {save_path}")

    X_test = get_feature_matrix(df_test)
    check_no_leakage(X_test)
    test_raw_pred = final_model.predict(X_test)

    if best_target == TARGET_RELATIVE:
        test_pred_abs = reconstruct_absolute_from_relative(
            test_raw_pred,
            df_test["physics_temperature_K"].values,
            df_test["initial_reservoir_temperature_K"].values,
        )
    else:
        test_pred_abs = test_raw_pred

    T_phys_test = df_test["physics_temperature_K"].values
    T_init_test = df_test["initial_reservoir_temperature_K"].values
    T_steam_test = df_test["steam_temperature_K"].values

    T_raw_corr, T_constrained_corr, constraint_applied = apply_physical_constraints(
        T_phys_test, T_init_test, T_steam_test, test_pred_abs
    )

    df_test["raw_ml_prediction"] = test_pred_abs
    df_test["predicted_temperature_residual_K"] = test_pred_abs
    df_test["corrected_temperature_K"] = T_constrained_corr
    df_test["constraint_applied"] = constraint_applied
    df_test["absolute_physics_error_K"] = np.abs(df_test["physics_temperature_K"] - df_test["synthetic_observed_temperature_K"])
    df_test["absolute_corrected_error_K"] = np.abs(df_test["corrected_temperature_K"] - df_test["synthetic_observed_temperature_K"])
    df_test["correction_clipped"] = constraint_applied

    overall_test_eval = evaluate_temperature_correction(df_test, "corrected_temperature_K")
    print("\n=== HELD-OUT TEST SET EVALUATION ===")
    print(f"Physics MAE:   {overall_test_eval['physics_mae']:.4f} K")
    print(f"Corrected MAE: {overall_test_eval['corrected_mae']:.4f} K  (Improvement: {overall_test_eval['mae_improvement_pct']:.2f}%)")
    print(f"Physics RMSE:   {overall_test_eval['physics_rmse']:.4f} K")
    print(f"Corrected RMSE: {overall_test_eval['corrected_rmse']:.4f} K  (Improvement: {overall_test_eval['rmse_improvement_pct']:.2f}%)")
    print(f"Physics R2:     {overall_test_eval['physics_r2']:.4f}")
    print(f"Corrected R2:   {overall_test_eval['corrected_r2']:.4f}")

    phase_eval = evaluate_by_phase(df_test, "corrected_temperature_K")
    cycle_eval = evaluate_by_cycle(df_test, "corrected_temperature_K")

    print("\n--- Phase-wise Performance ---")
    print(phase_eval[["phase", "physics_mae", "corrected_mae", "mae_improvement_pct"]].to_string(index=False))

    print("\n--- Cycle-wise Performance ---")
    print(cycle_eval[["cycle_number", "physics_mae", "corrected_mae", "mae_improvement_pct"]].to_string(index=False))

    print(f"\nPhysical Constraints Active Count: {constraint_applied.sum()} / {len(df_test)} ({constraint_applied.mean()*100:.2f}%)")

    gen_results = run_generalization_experiment(df_full)
    print("\n=== GENERALIZATION EXPERIMENT (Train: Cycles 1-4, Test: Cycles 5-6) ===")
    g_eval = gen_results["eval_results"]
    print(f"Physics MAE:   {g_eval['physics_mae']:.4f} K")
    print(f"Corrected MAE: {g_eval['corrected_mae']:.4f} K  (Improvement: {g_eval['mae_improvement_pct']:.2f}%)")

    print("\nComputing Permutation Feature Importance...")
    perm_imp = permutation_importance(final_model, X_test, df_test[best_target].values, metric="mae", n_repeats=5)
    print("Top 5 Important Features:")
    print(perm_imp.head(5).to_string())

    latent_r2 = analyze_latent_identifiability(df_full)
    print("\n--- Latent Identifiability R2 Scores ---")
    for k, v in latent_r2.items():
        print(f"  {k}: R2 = {v:.4f}")

    output_table_cols = [
        "trajectory_id", "scenario_id", "cycle_number", "time_s", "phase",
        "physics_temperature_K", "synthetic_observed_temperature_K",
        "temperature_residual_K", "predicted_temperature_residual_K",
        "corrected_temperature_K", "absolute_physics_error_K",
        "absolute_corrected_error_K", "correction_clipped"
    ]
    output_csv_path = os.path.join(OUTPUT_DIR, "ml_correction_test_predictions.csv")
    df_test[output_table_cols].to_csv(output_csv_path, index=False)
    print(f"\nSaved test predictions output table to: {output_csv_path}")

    generate_plots(df_test, comp_df, perm_imp)

    print("\nPipeline execution completed successfully.")


if __name__ == "__main__":
    main()
