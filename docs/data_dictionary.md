# Data Dictionary & Schema Taxonomy (`docs/data_dictionary.md`)

This document defines the complete schema for raw parameters, calibrated anchors, and synthetic trajectory datasets.

---

## 1. Raw Field Parameters (`data/raw/baghewala_reported_values.csv`)

| Parameter | Symbol | Unit | Value | Description |
| :--- | :---: | :---: | :---: | :--- |
| Initial Reservoir Temperature | $T_0$ | K (°C) | 314.15 (41.0) | Measured bottomhole static temperature |
| Initial Reservoir Pressure | $P_0$ | Pa (psi) | 1.103e7 (1600.0) | Measured initial reservoir pressure |
| Net Pay Thickness | $h$ | m | 14.0 | Jodhpur sandstone pay thickness |
| Porosity | $\phi$ | fraction | 0.22 | Effective matrix porosity |
| Crude Gravity | API | °API | 18.0 | Heavy crude oil gravity |
| Crude Viscosity @ 50°C | $\mu_{50}$ | Pa·s (cP) | 13.0 (13,000) | Dead oil reference viscosity |
| Rock Thermal Conductivity | $K_r$ | W/m·K | 2.1 | Formation thermal conductivity |

---

## 2. Synthetic Dataset Taxonomy (`data/synthetic/synthetic_css_dataset.csv`)

### Candidate ML Feature Columns (Observable)
- `cycle_number`: Discrete cycle count (1–6)
- `time_s`: Elapsed step time within current cycle [s]
- `elapsed_time_s`: Total cumulative simulation time [s]
- `phase`: Cycle phase (`"injection"`, `"soak"`, `"production"`)
- `steam_volume_m3`: Total cold water equivalent steam volume per cycle [m³ CWE]
- `steam_quality`: Injection steam quality [0.70–0.95]
- `injection_pressure_Pa`: Injection pressure [Pa]
- `steam_temperature_K`: Saturation temperature derived from pressure [K]
- `injection_duration_s`, `soak_duration_s`, `production_duration_s`: Phase durations [s]
- `initial_reservoir_temperature_K`: Baseline reservoir temperature [K]
- `physics_temperature_K`: Stage A physics predicted reservoir temperature [K]
- `physics_heated_radius_m`: Stage A physics heated zone radius [m]
- `physics_viscosity_Pa_s`: Stage A physics oil viscosity [Pa·s]

### Target Columns
- `temperature_residual_K`: Absolute residual $T_{\text{synthetic\_observed}} - T_{\text{physics}}$ [K]
- `relative_temperature_residual`: Relative residual $\frac{R(t)}{\max(T_{\text{physics}} - T_0, 1)}$

### Latent Generator Columns (FORBIDDEN FOR ML)
- `heat_loss_factor`: Latent multiplier on overburden heat loss
- `heterogeneity_factor`: Latent reservoir spatial variation factor
- `cycle_bias_temperature_K`: Latent multi-cycle thermal accumulation bias
- `measurement_noise_K`: Latent Gaussian observation noise
- `latent_generator_only`: Boolean flag identifying latent fields (`True`)
