
# ML Correction Dataset — Generation Report (Minimal Viable Size)

**Run:** `minimal_300` | **Generated:** 2026-08-26T12:14:09Z | **Seed:** 2026

> [!IMPORTANT]
> **Dataset type:** synthetic
> **Number of scenarios:** 300
> **Trajectory sampling:** phase landmark downsampling (~13 observations/scenario)
> **Stage A timestep:** unchanged (3600 s numerical integration)
> **Rows:** 3,900
> **Purpose:** minimal viable ML correction prototype
> DO NOT train the ML model in this step.

## 1. Generation & Reduction Summary

| Metric | Value |
| --- | --- |
| `Dataset type` | synthetic |
| `Purpose` | minimal viable ML correction prototype |
| `Scenarios requested` | 300 |
| `Scenarios accepted` | 300 |
| `Scenarios rejected (Layer A)` | 0 |
| `Rejection rate` | 0.0% |
| `Trajectory downsampling method` | phase landmark downsampling (0%, 25%, 50%, 75%, 100%) |
| `Stage A numerical timestep_s` | 3600.0 s (unchanged full-resolution integration) |
| `Previous dataset row count` | 5,115,985 rows (4,000 full trajectories) |
| `New minimal dataset row count` | 3,900 rows (300 landmark downsampled trajectories) |
| `Data reduction factor` | 1311.8x smaller |
| `Average observations / scenario` | 13.0 |
| `Elapsed generation time (s)` | 26.3 s |
| `Train scenarios` | 210 scenarios (2,730 rows) |
| `Validation scenarios` | 45 scenarios (585 rows) |
| `Test scenarios` | 45 scenarios (585 rows) |

> **Note on Trajectory Downsampling:** Stage A performs full 1-hour resolution numerical simulation. Layer A physical validation evaluates the complete full-resolution trajectory. Trajectory downsampling selects ~13 landmark observations per scenario for ML storage, reducing storage by ~1300x per scenario without altering physics accuracy.

## 2. IAPWS-IF97 Region 4 Steam Saturation Validation

| injection_pressure_Pa | MPa | steam_temperature_K | steam_temperature_C | abs_error_C | Pass |
| --- | --- | --- | --- | --- | --- |
| 5.000e+06 | 5.0 | 537.0929 | 263.9429 | 0.02513 | ✅ |
| 1.000e+07 | 10.0 | 584.1495 | 310.9995 | 0.00049 | ✅ |
| 1.400e+07 | 14.0 | 609.8194 | 336.6694 | 0.00037 | ✅ |

**Monotonicity dT_sat/dP > 0 (5–14 MPa):** ✅ PASS

## 3. Parameter Ranges (11-dim LHS, d=11)

| Parameter | Min | Max | Unit | Source |
| --- | --- | --- | --- | --- |
| `steam_volume_m3` | 500 | 3000 | m3_CWE | calibration_engine.py ParameterEvidence preferred_range (500,3000) |
| `steam_quality` | 0.6 | 0.85 | fraction | ParameterEvidence preferred_range (0.60,0.85); Baghewala VIT spec 0.75 |
| `injection_pressure_Pa` | 5e+06 | 1.4e+07 | Pa | ParameterEvidence preferred_range (5e6,1.4e7); Cold Lake up to 14 MPa |
| `injection_duration_s` | 8.64e+05 | 1.814e+06 | s | ParameterEvidence preferred_range (604800,1814400) = 7-21 days |
| `soak_duration_s` | 4.32e+05 | 9.072e+05 | s | ParameterEvidence preferred_range (432000,907200) = 5-10.5 days |
| `reservoir_temperature_initial_K` | 313.1 | 325.1 | K | Baghewala Tier 1 BHT 40-42 degC (313.15-315.15 K); extended +/-5 K |
| `reservoir_pressure_initial_Pa` | 9.5e+06 | 1.3e+07 | Pa | Baghewala Tier 1 1600 psi = 11.032 MPa; +/-15% |
| `rock_thermal_conductivity_W_mK` | 1 | 2.5 | W/m/K | ParameterEvidence preferred_range (1.0,2.5); Athabasca analog |
| `porosity` | 0.18 | 0.25 | fraction | Baghewala core 20-25% / log 18-20% |
| `net_pay_m` | 5 | 23 | m | Baghewala Tier 1 full range 5-23 m |
| `heat_loss_coefficient_W_m2K` | 1 | 4 | W/m2/K | ParameterEvidence preferred_range (1.0,4.0); calibrated value 2.0 |

## 4. Actual Sampled Parameter Distributions

| Parameter | Min | Mean | Median | Max | Std |
| --- | --- | --- | --- | --- | --- |
| `steam_volume_m3` | 505.3 | 1750 | 1748 | 2993 | 722.6 |
| `steam_quality` | 0.6003 | 0.725 | 0.7251 | 0.8498 | 0.07229 |
| `injection_pressure_Pa` | 5.019e+06 | 9.5e+06 | 9.507e+06 | 1.398e+07 | 2.603e+06 |
| `injection_duration_s` | 8.668e+05 | 1.339e+06 | 1.34e+06 | 1.814e+06 | 2.748e+05 |
| `soak_duration_s` | 4.33e+05 | 6.696e+05 | 6.697e+05 | 9.064e+05 | 1.374e+05 |
| `reservoir_temperature_initial_K` | 313.2 | 319.1 | 319.2 | 325.1 | 3.47 |
| `reservoir_pressure_initial_Pa` | 9.501e+06 | 1.125e+07 | 1.125e+07 | 1.3e+07 | 1.012e+06 |
| `rock_thermal_conductivity_W_mK` | 1.004 | 1.75 | 1.75 | 2.498 | 0.4337 |
| `porosity` | 0.1802 | 0.215 | 0.215 | 0.2499 | 0.02024 |
| `net_pay_m` | 5.012 | 14 | 13.98 | 22.99 | 5.205 |
| `heat_loss_coefficient_W_m2K` | 1.008 | 2.5 | 2.496 | 3.998 | 0.8676 |
| `cycle_number` | 1 | 3.30 | 3.0 | 6 | 1.75 |
| `steam_temperature_K` (derived) | 537.33 | 578.18 | 580.45 | 609.71 | 20.63 |

## 5. Physical Validation & Verification Checks

**Layer A (engine-domain violations -> reject):** 0 / 300 scenarios rejected (0.0%)
**Verification Check 1 (No NaN):** ✅ PASS
**Verification Check 2 (No Inf):** ✅ PASS
**Verification Check 3 (Physics checks pass):** ✅ PASS
**Verification Check 4 (Residuals present):** ✅ PASS
**Verification Check 5 (Mutual exclusive splits):** ✅ PASS
**Verification Check 6 (All 3 phases present per scenario):** ✅ PASS

## 6. ML Field Taxonomy

> [!CAUTION]
> Fields in **B (latent_generator_only)** MUST NOT be used as ML input features.


### A — Candidate ML Input Features

```
cycle_number
time_s
elapsed_time_s
phase
steam_volume_m3
steam_quality
injection_pressure_Pa
steam_temperature_K
injection_duration_s
soak_duration_s
initial_reservoir_temperature_K
reservoir_pressure_initial_Pa
rock_thermal_conductivity_W_mK
porosity
net_pay_m
U_physics
eta_thermal
physics_temperature_K
physics_thermal_energy_J
physics_heat_loss_cumulative_J
physics_heated_radius_m
physics_viscosity_Pa_s
physics_thermal_benefit_index
physics_production_potential_index
physics_peak_temperature_K
physics_end_of_injection_temperature_K
physics_end_of_soak_temperature_K
physics_end_of_production_temperature_K
```

### B — Latent Generator Variables (latent_generator_only=True)

```
heat_loss_factor
U_effective
heterogeneity_factor
cycle_bias_temperature_K
measurement_noise_K
latent_generator_only (flag)
```

### C — ML Target

```
temperature_residual_K
relative_temperature_residual
```

### D — Excluded / Leakage / Metadata

```
synthetic_observed_temperature_K
scenario_id
trajectory_id
data_origin
synthetic_method
source_analog
steam_temperature_source
steam_temperature_derived
steam_temperature_not_sampled
eta_thermal_source
eta_thermal_sampling_status
dataset_split
physics_validation_passed
rejection_reason
perturbation_clipped
(all B fields)
```

## 7. Output File Locations (Active Dataset)

| File | Description |
| --- | --- |
| `synthetic_css_dataset.csv` | Full minimal combined dataset (3,900 rows) |
| `train.csv` | 70% train split (210 scenarios, 2,730 rows) |
| `validation.csv` | 15% validation split (45 scenarios, 585 rows) |
| `test.csv` | 15% test split (45 scenarios, 585 rows) |
| `rejected_scenarios.csv` | Rejected scenarios log (0 rows) |
| `generation_config.json` | Complete generation config + ML taxonomy |
| `parameter_distributions/*.png` | Sampled parameter histograms + correlation matrix |
| `trajectory_plots/trajectories_*.png` | Landmark trajectory plots |

## 8. Minimal Dataset Status

> [!TIP]
> Minimal viable dataset ready for ML prototype training: 300 scenarios, 3,900 total landmark rows (~13 obs/scenario).