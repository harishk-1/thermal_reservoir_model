# Thermal & Reservoir Physics Subsystem (`thermal_reservoir_model`)

This subsystem contains the reduced-order CSS thermal physics engine, calibration framework, synthetic dataset generation, ML residual-correction module, and verification suite for the Baghewala Field Digital Twin.

---

## Subsystem Architecture

```text
thermal_reservoir_model/
├── src/thermal_engine/             # Authoritative Physics Engine Package
│   ├── config.py                   # Input/Output Dataclasses & Parameter Types
│   ├── engine.py                   # Master Orchestrator (CSSPhysicsEngine)
│   ├── css_cycle.py                # Injection, Soak, Production Phase Mechanics
│   ├── thermal.py                  # Heated Radius & Thermal Energy Calculations
│   ├── heat_loss.py                # Overburden/Underburden Heat Loss Models
│   ├── viscosity.py                # Arrhenius Temperature-Viscosity Curve
│   ├── steam.py                    # Steam Volume & Mass Enthalpy Calculations
│   ├── pressure.py                 # Pressure Buildup & Drawdown Calculations
│   └── calibration_engine.py       # Evidence-Aware Parameter Calibration Framework
├── ml_correction/                  # Stage B ML Residual-Correction Framework
├── data/                           # Single Source of Truth for Data
├── notebooks/                      # Colab Demonstration Notebook
├── tests/                          # 29 Automated Unit & Verification Tests
├── reports/                        # Subsystem Scientific & Technical Reports
└── experiments/                    # Parameter Sensitivity Experiments
```

---

## Authoritative Physics Engine Usage

```python
from thermal_engine import CSSPhysicsEngine, build_baghewala_calibrated_config, build_baghewala_calibrated_cycle

# Build calibrated Baghewala configuration
config = build_baghewala_calibrated_config()
engine = CSSPhysicsEngine(config)

# Run Cycle 1
cycle1 = build_baghewala_calibrated_cycle(cycle_number=1, steam_volume_m3=1400.0)
result = engine.simulate_cycle(cycle1)

print("Peak Heated Radius:", result.summary["peak_heated_radius_m"], "m")
print("Peak Temperature:", result.summary["peak_temperature_K"], "K")
```

---

## Verification Test Runner

Run all 29 automated tests:
```bash
python thermal_reservoir_model/tests/run_tests.py
```
Expected output: `29/29 tests passed (100% success)`
