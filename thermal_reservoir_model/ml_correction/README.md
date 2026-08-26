# Stage B ML Physics-Correction Model (`ml_correction/`)

This directory contains the completed **Stage B Machine Learning Physics-Correction Framework** for the Baghewala CSS Thermal Digital Twin.

---

## Architectural Workflow

```text
CSS Inputs
    ↓
Stage A Physics Engine (thermal_engine)
    ↓
physics_temperature_K
    ↓
ML Residual Model (ml_correction)  --->  predicts  R_hat(t)
    ↓
T_corrected = T_physics + R_hat(t)
    ↓
Physical Constraint Layer  --->  Clip(T, T0 - 5 K, T_steam + 10 K)
    ↓
Final Corrected Temperature
```

---

## Module Files

- [`features.py`](file:///c:/Users/Harish/SIH/thermal_reservoir_model/ml_correction/features.py): Feature engineering, derived state variables, and strict forbidden-column leakage checks.
- [`models.py`](file:///c:/Users/Harish/SIH/thermal_reservoir_model/ml_correction/models.py): Model definitions for Baselines $B_0$ (physics-only), $B_1$ (mean residual), $B_2$ (Ridge), $B_3$ (XGBoost), $B_4$ (HistGB).
- [`train_ml_correction.py`](file:///c:/Users/Harish/SIH/thermal_reservoir_model/ml_correction/train_ml_correction.py): Main script for benchmark evaluation, hyperparameter evaluation, and report generation.
- [`evaluate.py`](file:///c:/Users/Harish/SIH/thermal_reservoir_model/ml_correction/evaluate.py): Metrics calculation, phase/cycle breakdowns, and physical constraint layer.
- [`inference.py`](file:///c:/Users/Harish/SIH/thermal_reservoir_model/ml_correction/inference.py): `ThermalEngineMLCorrector` interface for production inference.
- [`models/best_ml_correction_model.pkl`](file:///c:/Users/Harish/SIH/thermal_reservoir_model/ml_correction/models/best_ml_correction_model.pkl): Saved model checkpoint.

---

## Forbidden Features & Leakage Exclusion

To prevent target and generator leakage, the following columns are **strictly forbidden** from entering the ML feature matrix:
- **Targets:** `temperature_residual_K`, `relative_temperature_residual`, `synthetic_observed_temperature_K`
- **Latent Generator Variables:** `heat_loss_factor`, `U_effective`, `heterogeneity_factor`, `cycle_bias_temperature_K`, `measurement_noise_K`, `latent_generator_only`
- **Metadata:** `scenario_id`, `trajectory_id`, `dataset_split`, `perturbation_clipped`

---

## Scientific Finding & Empirical Results

Evaluating models on the validation split revealed:
- **Physics Only Baseline ($B_0$):** $\text{Val MAE} = 11.4216\,\text{K}$ (Selected as Best Model)
- **HistGB ($B_4$):** $\text{Val MAE} = 11.5636\,\text{K}$
- **XGBoost ($B_3$):** $\text{Val MAE} = 11.8092\,\text{K}$
- **Ridge ($B_2$):** $\text{Val MAE} = 12.1329\,\text{K}$

*Conclusion:* The frozen physics engine ($B_0$) outperforms ML residual models trained purely on observable features. The ML residual correction pipeline is retained as a reusable framework for future deployment when measured field temperature logs become available.
