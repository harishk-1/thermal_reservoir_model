"""
tests/test_temperature.py
--------------------------
Test C - Higher thermal conductivity => more heat spreading/loss (lower
          retained peak/soak-end temperature, given same energy input).
Test D - Longer soak => more thermal redistribution/loss (lower temperature
          at end of soak than a shorter soak, all else equal).
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from conftest import make_config, make_cycle
from thermal_engine.engine import CSSPhysicsEngine


def test_c_higher_conductivity_increases_heat_loss():
    cfg_low_k = make_config(rock_thermal_conductivity=1.0)
    cfg_high_k = make_config(rock_thermal_conductivity=4.0)

    engine_low = CSSPhysicsEngine(cfg_low_k)
    engine_high = CSSPhysicsEngine(cfg_high_k)

    cycle = make_cycle()
    result_low = engine_low.simulate_cycle(cycle)
    result_high = engine_high.simulate_cycle(cycle)

    assert result_high.summary["cumulative_heat_loss_J"] >= result_low.summary["cumulative_heat_loss_J"]


def test_d_longer_soak_more_cooling():
    cfg_short = make_config()
    cfg_long = make_config()
    engine_short = CSSPhysicsEngine(cfg_short)
    engine_long = CSSPhysicsEngine(cfg_long)

    cycle_short = make_cycle()
    cycle_short.soak_duration_s = 1 * 86400

    cycle_long = make_cycle()
    cycle_long.soak_duration_s = 10 * 86400

    result_short = engine_short.simulate_cycle(cycle_short)
    result_long = engine_long.simulate_cycle(cycle_long)

    T_end_soak_short = result_short.summary["temperature_at_end_of_soak_K"]
    T_end_soak_long = result_long.summary["temperature_at_end_of_soak_K"]

    assert T_end_soak_long <= T_end_soak_short
