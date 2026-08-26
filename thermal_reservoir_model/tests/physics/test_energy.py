"""
tests/test_energy.py
---------------------
Test A - No steam: zero steam volume must not heat the reservoir.
Test B - Higher steam volume: more steam => more thermal energy & higher peak T.
Test G - Energy conservation: injected effective energy ~= stored + lost.
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from conftest import make_config, make_cycle
from thermal_engine.engine import CSSPhysicsEngine


def test_a_no_steam_no_heating():
    cfg = make_config()
    engine = CSSPhysicsEngine(cfg)
    cycle = make_cycle(steam_volume_m3=0.0)
    result = engine.simulate_cycle(cycle)
    T0 = cfg.reservoir.reservoir_temperature_initial_K
    # temperature should never exceed baseline (no source of heat)
    assert result.timeseries.reservoir_temperature_K.max() <= T0 + 1e-6
    assert result.summary["thermal_energy_injected_J"] == 0.0


def test_b_higher_steam_volume_increases_peak_temperature():
    cfg_low = make_config()
    cfg_high = make_config()
    engine_low = CSSPhysicsEngine(cfg_low)
    engine_high = CSSPhysicsEngine(cfg_high)

    result_low = engine_low.simulate_cycle(make_cycle(steam_volume_m3=200.0))
    result_high = engine_high.simulate_cycle(make_cycle(steam_volume_m3=800.0))

    assert result_high.summary["thermal_energy_injected_J"] > result_low.summary["thermal_energy_injected_J"]
    assert result_high.summary["maximum_temperature_K"] >= result_low.summary["maximum_temperature_K"]


def test_g_energy_conservation():
    cfg = make_config()
    engine = CSSPhysicsEngine(cfg)
    cycle = make_cycle(steam_volume_m3=477.0)
    result = engine.simulate_cycle(cycle)

    from thermal_engine.steam import compute_steam_energy
    steam_result = compute_steam_energy(cycle, cfg.fluid, cfg.model)

    q_effective = steam_result.q_effective_J
    stored = result.final_state.thermal_energy_remaining_J
    lost = result.final_state.cumulative_heat_loss_J

    # Q_effective (energy that entered the reservoir) should approximately
    # equal what remains stored plus what has been lost to the surroundings,
    # within a small numerical tolerance (discretization error).
    balance_error = abs(q_effective - (stored + lost)) / q_effective
    assert balance_error < 0.02, f"Energy balance error too large: {balance_error:.4f}"
