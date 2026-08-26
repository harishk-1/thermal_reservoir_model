"""
tests/test_physical_constraints.py
------------------------------------
Section 27 - physical sanity constraints must hold across a full simulation,
and invalid inputs must raise loudly rather than being silently corrected.
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

try:
    import pytest
    HAVE_PYTEST = True
except ImportError:
    HAVE_PYTEST = False

    class _RaisesShim:
        """Minimal stand-in for pytest.raises when pytest isn't installed,
        used only by run_tests.py (the offline manual runner)."""
        def __init__(self, exc_type):
            self.exc_type = exc_type
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc_val, exc_tb):
            if exc_type is None:
                raise AssertionError(f"Expected {self.exc_type.__name__} to be raised")
            if not issubclass(exc_type, self.exc_type):
                return False
            return True

    class _PytestShim:
        raises = staticmethod(lambda exc_type: _RaisesShim(exc_type))

    pytest = _PytestShim()

from conftest import make_config, make_cycle
from thermal_engine.engine import CSSPhysicsEngine
from thermal_engine.config import CSSCycleInputs
from thermal_engine.units import c_to_k, psi_to_pa


def test_all_states_physically_valid_across_cycles():
    cfg = make_config()
    engine = CSSPhysicsEngine(cfg)
    cycles = [make_cycle(cycle_number=i) for i in range(1, 4)]
    results = engine.simulate_cycles(cycles)

    for res in results:
        df = res.timeseries
        assert (df.reservoir_temperature_K > 0).all()
        assert (df.oil_viscosity_Pa_s > 0).all()
        assert (df.oil_mobility >= 0).all()
        assert (df.thermal_energy_J >= -1e-6).all()
        assert (df.heated_radius_m >= cfg.geometry.wellbore_radius_m).all()
        assert (df.thermal_benefit_index >= -1e-6).all()
        assert (df.thermal_benefit_index <= 1.0 + 1e-6).all()
        # temperature must never exceed the injected steam temperature
        # (cannot be hotter than the heat source - hard physical bound)
        assert (df.reservoir_temperature_K <= c_to_k(220) + 1e-3).all()


def test_invalid_steam_quality_raises():
    cfg = make_config()
    engine = CSSPhysicsEngine(cfg)
    bad_cycle = make_cycle()
    bad_cycle.steam_quality = 1.5
    with pytest.raises(ValueError):
        engine.simulate_cycle(bad_cycle)


def test_invalid_porosity_raises():
    from thermal_engine.config import ReservoirInputs, EngineConfig
    cfg = make_config()
    cfg.reservoir.porosity = 1.5
    with pytest.raises(ValueError):
        CSSPhysicsEngine(cfg)


def test_negative_duration_raises():
    cfg = make_config()
    engine = CSSPhysicsEngine(cfg)
    bad_cycle = make_cycle()
    bad_cycle.injection_duration_s = -1000
    with pytest.raises(ValueError):
        engine.simulate_cycle(bad_cycle)
