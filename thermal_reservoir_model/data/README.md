# Authoritative Data Directory (`thermal_reservoir_model/data/`)

This directory is the **single source of truth** for all project data, including raw Baghewala field parameters, evidence calibration matrices, physics verification benchmarks, and synthetic ML correction datasets.

---

## Directory Organization

```text
data/
├── raw/                            # Measured Baghewala Field Data & References
│   ├── baghewala_reported_values.csv  # Tier 1 Static Reservoir Anchors
│   ├── css_operating_conditions.csv # Reported Operating Ranges
│   ├── thermal_properties.csv       # Rock & Fluid Heat Capacities
│   └── viscosity_temperature.csv    # Heavy Crude Temperature-Viscosity Data
├── calibration/                    # Parameter Evidence & Calibration
│   └── calibration_evidence_matrix.csv # Evidence Matrix & Confidence Weights
├── metadata/                       # Provenance & Source Registries
│   └── provenance.csv               # Data Source Registry
├── validation/                     # Physics Verification Benchmarks
│   └── level2_physics_verification_results.csv # Benchmark Outputs
├── sample/                         # Demonstration Input Data
│   └── sample_css_cycle_demo.csv   # Sample CSS Cycle Payload
└── synthetic/                      # Stage A Synthetic Dataset Generator & Data
    ├── generate_dataset.py         # 11D LHS Trajectory Generator Script
    ├── generation_config.json      # Dataset Taxonomy & Parameter Bounds
    ├── synthetic_css_dataset.csv   # Combined Minimal Dataset (300 Scenarios, 3,900 Rows)
    ├── train.csv                   # Train Split (210 Scenarios, 2,730 Rows)
    ├── validation.csv              # Validation Split (45 Scenarios, 585 Rows)
    ├── test.csv                   # Held-Out Test Split (45 Scenarios, 585 Rows)
    └── rejected_scenarios.csv      # Log of Physics-Rejected Scenarios (0 Rows)
```

---

## Synthetic Data Disclaimer & Provenance

> [!IMPORTANT]
> **SYNTHETIC DATA DISCLAIMER:**
> The dataset in `data/synthetic/` is **synthetic** and was generated using the frozen Stage A CSS Thermal Engine via 11-dimensional Latin Hypercube Sampling (LHS, master seed=2026).
> It is designed strictly for prototype model development, feature leakage validation, and residual learning pipeline verification.
> **It does not represent measured Baghewala temperature gauge observations.** Real field measurements are required for field-calibrated ML residual correction.

---

## Provenance & Seeds
- **Master Seed:** `2026`
- **Sampling Strategy:** 11-Dimensional Latin Hypercube Sampling (LHS)
- **Downsampling:** Phase Landmark Selection (13 observations per scenario)
- **Steam Temperature:** Derived via IAPWS-IF97 Region 4 Saturation Curve $T_{\text{sat}}(P)$
- **Splits:** Scenario-Level $70\% / 15\% / 15\%$ (Train / Validation / Test)
