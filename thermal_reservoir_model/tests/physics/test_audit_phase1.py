"""
tests/test_audit_phase1.py
----------------------------
Regression tests for Audit Phase 1 fixes:
- ITEM 1: Injection pressure boost accumulation (must be timestep-invariant and non-cumulative).
- ITEM 2: Produced-fluid enthalpy proxy (disabled by default, configurable via ModelConfig).
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from conftest import make_config, make_cycle
from thermal_engine.engine import CSSPhysicsEngine
from thermal_engine.config import Parameter


def test_item1_injection_pressure_boost_timestep_invariance():
    """Injection peak pressure must be identical regardless of step size (timestep_s)."""
    cfg_coarse = make_config()
    cfg_coarse.model.timestep_s = 7200.0  # 2-hour steps

    cfg_fine = make_config()
    cfg_fine.model.timestep_s = 3600.0    # 1-hour steps

    engine_coarse = CSSPhysicsEngine(cfg_coarse)
    engine_fine = CSSPhysicsEngine(cfg_fine)

    cycle = make_cycle()
    result_coarse = engine_coarse.simulate_cycle(cycle)
    result_fine = engine_fine.simulate_cycle(cycle)

    inj_coarse = result_coarse.timeseries[result_coarse.timeseries.phase == "injection"]
    inj_fine = result_fine.timeseries[result_fine.timeseries.phase == "injection"]

    p_peak_coarse = inj_coarse.reservoir_pressure_Pa.max()
    p_peak_fine = inj_fine.reservoir_pressure_Pa.max()

    # Peak pressures should agree within 1% (they should be exact)
    relative_diff = abs(p_peak_coarse - p_peak_fine) / p_peak_coarse
    assert relative_diff < 0.01, f"Peak pressures differ across timesteps: {p_peak_coarse} vs {p_peak_fine}"


def test_item1_injection_pressure_not_growing_linearly_with_steps():
    """Pressure must not accumulate linearly across injection timesteps."""
    cfg = make_config()
    cfg.model.timestep_s = 3600.0
    engine = CSSPhysicsEngine(cfg)

    cycle = make_cycle()  # 5 days = 120 steps
    result = engine.simulate_cycle(cycle)
    inj = result.timeseries[result.timeseries.phase == "injection"]

    p_first_step = inj.reservoir_pressure_Pa.iloc[0]
    p_last_step = inj.reservoir_pressure_Pa.iloc[-1]

    # Pressure during injection should be constant (near-wellbore bump), not growing per step
    assert abs(p_first_step - p_last_step) < 1e-3, (
        f"Pressure grew during injection from {p_first_step} to {p_last_step}"
    )

    # Initial pressure is 600 psi (~4.137e6 Pa). Boost fraction is 0.15.
    # Boosted pressure should be P_initial * (1 + 0.15) = 4.757e6 Pa, NOT 19x initial.
    p_initial = cfg.reservoir.reservoir_pressure_initial_Pa
    expected_boosted_p = p_initial * (1.0 + cfg.model.pressure_injection_boost_fraction.value)
    assert abs(p_first_step - expected_boosted_p) / expected_boosted_p < 0.01, (
        f"Boosted pressure {p_first_step} does not match expected {expected_boosted_p}"
    )


def test_item2_produced_enthalpy_proxy_default_zero():
    """produced_fluid_enthalpy_fraction must default to 0.0, disabling q_produced."""
    cfg = make_config()
    assert cfg.model.produced_fluid_enthalpy_fraction.value == 0.0, (
        f"Default produced_fluid_enthalpy_fraction should be 0.0, got {cfg.model.produced_fluid_enthalpy_fraction.value}"
    )

    engine = CSSPhysicsEngine(cfg)
    cycle = make_cycle()
    result = engine.simulate_cycle(cycle)
    prod = result.timeseries[result.timeseries.phase == "production"]


def test_item2_produced_enthalpy_proxy_non_zero_effect():
    """A non-zero produced_fluid_enthalpy_fraction must cause faster cooling (lower final T)."""
    cfg_zero = make_config()
    cfg_zero.model.produced_fluid_enthalpy_fraction = Parameter(0.0, "-")

    cfg_nonzero = make_config()
    cfg_nonzero.model.produced_fluid_enthalpy_fraction = Parameter(0.05, "-")

    engine_zero = CSSPhysicsEngine(cfg_zero)
    engine_nonzero = CSSPhysicsEngine(cfg_nonzero)

    cycle = make_cycle()
    res_zero = engine_zero.simulate_cycle(cycle)
    res_nonzero = engine_nonzero.simulate_cycle(cycle)

    t_end_zero = res_zero.summary["temperature_at_end_of_production_K"]
    t_end_nonzero = res_nonzero.summary["temperature_at_end_of_production_K"]

    assert t_end_nonzero < t_end_zero, (
        f"Non-zero produced fluid enthalpy proxy should cause faster cooling: {t_end_nonzero} K vs {t_end_zero} K"
    )
