# System Architecture (`docs/architecture.md`)

This document outlines the high-level architecture of the **Baghewala CSS Thermal Digital Twin**.

---

## High-Level System Architecture

```text
+-----------------------------------------------------------------------------------+
|                                  OPERATIONAL INPUTS                               |
| (Steam Volume, Quality, Pressure, Injection/Soak/Production Durations, Reservoir T0) |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                        STAGE A: THERMAL & RESERVOIR PHYSICS ENGINE                 |
|                      (thermal_reservoir_model/src/thermal_engine/)                |
|                                                                                   |
|  * Steam Mass & Heat Enthalpy Balances (steam.py)                                 |
|  * Conductive / Convective Radial Heat Transfer (thermal.py)                       |
|  * Overburden / Underburden Newton Cooling Losses (heat_loss.py)                  |
|  * Temperature-Dependent Crude Viscosity (viscosity.py)                           |
|  * Pressure Buildup & Drawdown Mechanics (pressure.py)                            |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                           PHYSICS-DERIVED PREDICTIONS                             |
| (physics_temperature_K, physics_heated_radius_m, thermal_energy_J, viscosity_Pa_s)|
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                    STAGE B: ML PHYSICS-CORRECTION FRAMEWORK                       |
|                      (thermal_reservoir_model/ml_correction/)                     |
|                                                                                   |
|  * Feature Construction & Leakage Filter (features.py)                           |
|  * Residual Prediction Model R_hat(t) = f(X(t)) (models.py)                       |
|  * T_corrected = T_physics + R_hat(t)                                             |
|  * Physical Constraint Layer: Clip(T, T0 - 5 K, T_steam + 10 K) (evaluate.py)     |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                             FINAL OPTIMIZATION OUTPUTS                            |
|             (Corrected Temperature Profile, Viscosity Decline, Mobility)           |
+-----------------------------------------------------------------------------------+
```

---

## Subsystem Design Principles

1. **Physics Engine Authoritative:** The physics engine is the primary ground truth model. It is calibrated against Baghewala static anchors ($41^\circ\text{C}$ BHT, $1600\,\text{psi}$ initial pressure).
2. **Residual Learning:** Machine learning does not replace physics; it learns residual discrepancies $\Delta T = T_{\text{observed}} - T_{\text{physics}}$.
3. **Leakage Prevention:** Latent generator parameters (`heat_loss_factor`, `heterogeneity_factor`) and targets are strictly filtered from ML feature matrices.
4. **Physical Bounding:** Outputs are bounded by hard thermodynamic limits ($T_{\text{floor}} = T_0 - 5\,\text{K}$, $T_{\text{ceiling}} = T_{\text{steam}} + 10\,\text{K}$).

---

## Dual Model Validation & Field Data Requirement

### 1. Empirical Finding: Physics-Only vs. Physics + ML Correction
On the synthetic LHS dataset, benchmark evaluation demonstrated that the **Physics-Only model ($B_0$) achieves superior validation accuracy ($\text{MAE} = 11.4216\,\text{K}$)** compared to candidate ML residual models ($B_1 - B_4$, $\text{MAE} = 11.56\,\text{K} \text{ to } 12.38\,\text{K}$).

### 2. Why Real Field Data is Required for ML Correction
Synthetic datasets inject stochastic perturbations via latent parameters (`heat_loss_factor`, `heterogeneity_factor`). Under strict feature-leakage prevention rules, these latent variables are excluded from ML inputs. Because observable operational features cannot predict unobservable random noise, attempting to fit synthetic residuals introduces slight out-of-sample variance penalties.

**Actual on-field temperature logs (Distributed Temperature Sensing / bottomhole pressure-temperature gauges)** contain true physical system discrepancies (such as spatial heterogeneity, wellbore heat loss anomalies, and steam channeling) that correlate with operational history. Real field data is required to train a field-calibrated ML residual correction model.

### 3. Dual-Validation Architecture Provided
The project structure explicitly provides **both** modeling pathways side-by-side:
- **Baseline Physics Engine (`thermal_engine`):** Ready for standalone execution and immediate operational simulation.
- **ML Residual Correction Framework (`ml_correction`):** Complete residual pipeline with `ThermalEngineMLCorrector` inference class, ready to be retrained seamlessly as soon as field measurement logs are acquired.
