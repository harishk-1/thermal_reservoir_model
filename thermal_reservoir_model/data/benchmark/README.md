# Benchmark Data Directory

Place standardized benchmark target datasets here to evaluate model predictions and calculate MAE, RMSE, and R² scores.

## Benchmark Pipeline

When a CSV is present in this directory, the Colab notebook (`thermal_reservoir_model_colab.ipynb`) will automatically load it, run inference using `ThermalReservoirModelAdapter`, and report target evaluation metrics.

## Expected Schema

See `benchmark_data_template.csv` for column headers.
