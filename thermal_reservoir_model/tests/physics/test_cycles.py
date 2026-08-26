"""
tests/test_cycles.py
---------------------
Test F - Multi-cycle: the second cycle must start from the thermal state
left by the first cycle (not reset to the original baseline). We verify
this two ways:
  1. The reservoir temperature at the START of cycle 2's injection phase
     is warmer than the original baseline (proves state carried over).
  2. Running cycle 2 standalone (from a fresh engine at baseline) gives a
     different result than running it as the second of two cycles, proving
     cycle 1's leftover heat actually influences cycle 2's outcome.
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from conftest import make_config, make_cycle
from thermal_engine.engine import CSSPhysicsEngine


def test_f_state_carries_over_between_cycles():
    cfg = make_config()
    engine = CSSPhysicsEngine(cfg)
    T0 = cfg.reservoir.reservoir_temperature_initial_K

    cycle1 = make_cycle(cycle_number=1)
    cycle2 = make_cycle(cycle_number=2)

    result1 = engine.simulate_cycle(cycle1)
    # reservoir should NOT have returned all the way to baseline after cycle 1
    assert result1.final_state.reservoir_temperature_K > T0

    # cycle 2 starts from cycle 1's leftover state, not from baseline
    first_injection_temp_cycle2 = engine.simulate_cycle(cycle2).timeseries.iloc[0].reservoir_temperature_K
    assert first_injection_temp_cycle2 > T0


def test_f_multicycle_differs_from_isolated_cycle():
    cfg_multi = make_config()
    engine_multi = CSSPhysicsEngine(cfg_multi)
    cycles = [make_cycle(cycle_number=1), make_cycle(cycle_number=2)]
    results_multi = engine_multi.simulate_cycles(cycles)
    cycle2_as_second = results_multi[1].summary["maximum_temperature_K"]

    cfg_isolated = make_config()
    engine_isolated = CSSPhysicsEngine(cfg_isolated)
    cycle2_isolated_result = engine_isolated.simulate_cycle(make_cycle(cycle_number=2))
    cycle2_isolated = cycle2_isolated_result.summary["maximum_temperature_K"]

    # Running cycle 2 after cycle 1's residual heat should differ from
    # running an identical cycle-2 recipe from a cold reservoir.
    assert cycle2_as_second != cycle2_isolated


def test_thermal_benefit_index_bounded():
    cfg = make_config()
    engine = CSSPhysicsEngine(cfg)
    cycles = [make_cycle(cycle_number=i) for i in range(1, 4)]
    results = engine.simulate_cycles(cycles)
    for res in results:
        assert (res.timeseries.thermal_benefit_index >= -1e-6).all()
        assert (res.timeseries.thermal_benefit_index <= 1.0 + 1e-6).all()
