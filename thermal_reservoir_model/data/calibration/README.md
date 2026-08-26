# Calibration Data Directory

Place measured field data, PVT laboratory reports, and historical CSS cycle time-series here to calibrate model parameters (`eta_thermal`, `heat_loss_coefficient_W_m2K`, `target_average_delta_T_fraction`, `viscosity_C_parameter`, pressure coefficients).

## Expected Schema

See `calibration_data_template.csv` for column headers.

| Column | Unit | Description |
|--------|------|-------------|
| `well_id` | - | Well ID (e.g. `BGW-01`) |
| `cycle_number` | - | CSS cycle index |
| `phase` | - | `injection`, `soak`, or `production` |
| `elapsed_time_s` | s | Total elapsed time |
| `steam_volume_m3` | m³ CWE | Cumulative steam volume injected |
| `reservoir_temperature_C` | °C | Measured bottomhole temperature |
| `oil_viscosity_cP` | cP | Measured crude oil viscosity |
| `reservoir_pressure_psi` | psi | Measured reservoir pressure |
