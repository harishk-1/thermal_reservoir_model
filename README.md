# Digital Twin for Well-to-Surface Optimization of Cyclic Steam Stimulation (CSS) and Sucker Rod Pump (SRP) Operations for Heavy Oil Wells of Baghewala Field

**Smart India Hackathon (SIH 2026)**  
**Problem Statement #26120**

---

## Executive Summary

The **Baghewala Field** (Rajasthan, India) contains massive heavy oil reserves (~18 °API gravity, $13,000\,\text{cP}$ viscosity @ $50^\circ\text{C}$). Primary recovery is hindered by severe mobility ratios. **Cyclic Steam Stimulation (CSS)** is employed as a thermal enhanced oil recovery (EOR) process, alternating between steam injection, soak, and production phases.

This project delivers a **Digital Twin & Physics-Informed ML Framework** for well-to-surface modeling and optimization of Baghewala CSS operations.

---

## Key Capabilities & Current Prototype Status

- **Thermal & Reservoir Physics Engine (`thermal_reservoir_model/src/thermal_engine/`):** Reduced-order physical model calculating heat transfer, heated zone growth, energy conservation, pressure buildup/drawdown, and temperature-dependent viscosity using Arrhenius/Marx-Langenheim formalisms.
- **Evidence-Aware Calibration Framework (`data/calibration/`):** Calibrated against Baghewala Tier 1 static anchors ($41^\circ\text{C}$ BHT, $1600\,\text{psi}$ initial pressure, $14\,\text{m}$ net pay, $22\%$ porosity, $18^\circ\text{API}$ crude, $13,000\,\text{cP}$ @ $50^\circ\text{C}$).
- **Synthetic CSS Trajectory Generator (`data/synthetic/`):** Latin Hypercube Sampling (LHS) design ($N=300$ independent scenarios, $3,900$ landmark observations across 6 cycles) incorporating explicit IAPWS-IF97 steam saturation relations ($T_{\text{sat}}(P)$) and 2-layer physics validation.
- **Stage B ML Physics-Correction Framework (`ml_correction/`):** Residual learning architecture predicting $R(t) = T_{\text{observed}}(t) - T_{\text{physics}}(t)$ under strict feature-leakage exclusion.
- **Automated Verification:** **29/29 tests PASSING (100% success rate)** across energy conservation, multi-cycle state carryover, physical constraints, calibration anchors, and ML residual pipeline.

---

## Empirical ML Residual Benchmark Findings

Evaluating ML correction models against held-out validation trajectories revealed an important scientific result:
- **Baseline Physics Engine ($B_0$):** Achieves the best validation performance ($\text{MAE} = 11.4216\,\text{K}$, $\text{RMSE} = 17.0598\,\text{K}$, $R^2 = 0.7428$).
- **ML Residual Models ($B_1$ to $B_4$):** Achieving validation MAE between $11.56\,\text{K}$ and $12.38\,\text{K}$.
- **Conclusion:** Under strict feature-leakage prevention (excluding unobservable latent perturbation factors), attempting to fit irreducible noise with ML on pure observable features introduces slight variance penalty compared to the frozen physics baseline. The Stage A physics engine remains authoritative. Real field temperature measurements are required for field-calibrated ML correction.

---

## Repository Structure

```text
SIH/
├── README.md                           # Master Project Documentation
├── requirements.txt                    # Project Dependencies
├── .gitignore                          # Git Ignore File
│
├── thermal_reservoir_model/            # Thermal & Reservoir Physics Subsystem
│   ├── README.md                       # Subsystem Overview
│   ├── src/
│   │   └── thermal_engine/             # Core Physics Engine Python Package
│   ├── ml_correction/                  # Stage B ML Residual-Correction Framework
│   ├── data/                           # Single Source of Truth for Data
│   │   ├── raw/                        # Baghewala Field Data & Viscosity Curves
│   │   ├── calibration/                # Evidence Matrix & Calibration Anchors
│   │   ├── metadata/                   # Provenance Registries
│   │   ├── validation/                 # Verification Templates & Level 2 Results
│   │   └── synthetic/                  # 11D LHS Synthetic CSS Trajectory Dataset
│   ├── notebooks/                      # Colab Demonstration Notebook
│   ├── tests/                          # Automated Verification Suite (29 Tests)
│   ├── reports/                        # Verification, Calibration, & ML Reports
│   └── experiments/                    # Sensitivity Analysis & Visualizations
│
├── docs/                               # System Documentation
│   ├── architecture.md                 # System Architecture & Flowcharts
│   ├── methodology.md                  # Physical & ML Methodology
│   ├── data_dictionary.md              # Data Field Schema & Taxonomy
│   └── validation.md                   # Verification & Testing Framework
│
└── submission/                         # Hackathon Submission Package
    ├── README.md                       # Submission Guide
    ├── notebook/                       # Portable Submission Notebook
    └── dataset/                        # Standalone Dataset Package
```

---

## Quick Start & Reproduction

### 1. Installation
```bash
pip install -r requirements.txt
pip install -e thermal_reservoir_model/
```

### 2. Run Test Suite (29/29 PASSING)
```bash
python thermal_reservoir_model/tests/run_tests.py
```

### 3. Run ML Correction Benchmark
```bash
python thermal_reservoir_model/ml_correction/train_ml_correction.py
```

---

## Documentation Links

- [System Architecture](file:///c:/Users/Harish/SIH/docs/architecture.md)
- [Physical Methodology](file:///c:/Users/Harish/SIH/docs/methodology.md)
- [Data Dictionary](file:///c:/Users/Harish/SIH/docs/data_dictionary.md)
- [Validation & Verification](file:///c:/Users/Harish/SIH/docs/validation.md)
