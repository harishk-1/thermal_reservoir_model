# Validation & Verification Framework (`docs/validation.md`)

This document outlines the testing, physical validation, and verification procedures for the Baghewala Digital Twin.

---

## 1. Automated Verification Test Suite (29/29 PASSING)

The subsystem includes 29 automated tests executed via `python thermal_reservoir_model/tests/run_tests.py`:

```text
PASS  test_energy.test_a_no_steam_no_heating
PASS  test_energy.test_b_higher_steam_volume_increases_peak_temperature
PASS  test_energy.test_g_energy_conservation
PASS  test_temperature.test_c_higher_conductivity_increases_heat_loss
PASS  test_temperature.test_d_longer_soak_more_cooling
PASS  test_viscosity.test_e_viscosity_decreases_with_temperature
PASS  test_viscosity.test_viscosity_positive_and_finite
PASS  test_cycles.test_f_multicycle_differs_from_isolated_cycle
PASS  test_cycles.test_f_state_carries_over_between_cycles
PASS  test_cycles.test_thermal_benefit_index_bounded
PASS  test_physical_constraints.test_all_states_physically_valid_across_cycles
PASS  test_physical_constraints.test_invalid_porosity_raises
PASS  test_physical_constraints.test_invalid_steam_quality_raises
PASS  test_physical_constraints.test_negative_duration_raises
PASS  test_audit_phase1.test_item1_injection_pressure_boost_timestep_invariance
PASS  test_audit_phase1.test_item1_injection_pressure_not_growing_linearly_with_steps
PASS  test_audit_phase1.test_item2_produced_enthalpy_proxy_default_zero
PASS  test_audit_phase1.test_item2_produced_enthalpy_proxy_non_zero_effect
PASS  test_calibration.test_baghewala_tier1_anchors
PASS  test_calibration.test_calibrated_cycle_simulation
PASS  test_calibration.test_evidence_matrix_completeness
PASS  test_calibration.test_pressure_floor_fraction_wired
PASS  test_calibration.test_tier2_density_derivation_from_api
PASS  test_ml_correction.test_feature_leakage_detection
PASS  test_ml_correction.test_physical_constraint_behavior
PASS  test_ml_correction.test_prediction_identity_b0
PASS  test_ml_correction.test_reproducibility
PASS  test_ml_correction.test_split_integrity
PASS  test_ml_correction.test_target_correctness

29/29 tests passed (100% success)
```

---

## 2. Two-Layer Physics Validation Protocol

During synthetic trajectory generation, every trajectory undergoes two validation layers:

### Layer A: Hard Physics Engine Domain Rejection
Scenario is rejected immediately if any of the following fail:
- $T_{\text{physics}} \le 0\,\text{K}$
- Thermal energy $< 0\,\text{J}$
- Heated radius $r_h \le 0\,\text{m}$
- Oil viscosity $\mu \le 0\,\text{Pa·s}$
- Peak temperature $T_{\text{peak}} > T_{\text{steam}} + 0.5\,\text{K}$
- End of production $T_{\text{prod\_end}} < T_0 - 0.5\,\text{K}$

*Result:* $0 / 300$ scenarios rejected ($0.0\%$ rejection rate).

### Layer B: Observation Boundary Clipping
Synthetic observations outside physical limits are clipped and flagged (`perturbation_clipped = True`):
$$T_{\text{floor}} = T_0 - 5.0\,\text{K} \le T_{\text{observed}} \le T_{\text{ceiling}} = T_{\text{steam}} + 10.0\,\text{K}$$

*Result:* $0 / 3,900$ rows clipped ($0.0\%$ clipping rate).
