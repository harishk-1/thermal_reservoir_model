"""
tests/test_calibration.py
--------------------------
Unit and regression tests for Evidence-Aware Calibration of the Thermal/Reservoir Model.
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from thermal_engine.calibration_engine import (
    build_baghewala_calibrated_config, build_baghewala_calibrated_cycle, build_parameter_evidence_matrix
)
from thermal_engine.engine import CSSPhysicsEngine
from thermal_engine.units import k_to_c, pa_to_psi
from thermal_engine.viscosity import ViscosityModel


def test_baghewala_tier1_anchors():
    """Verify that Baghewala Tier 1 measured anchors are strictly respected."""
    cfg = build_baghewala_calibrated_config()
    res = cfg.reservoir
    fluid = cfg.fluid

    # Reservoir Initial Temperature: 41 °C = 314.15 K
    assert abs(k_to_c(res.reservoir_temperature_initial_K) - 41.0) < 1e-4, "Initial temp anchor must be 41.0 °C"

    # Reservoir Initial Pressure: 1600 psi = 11.032 MPa
    assert abs(pa_to_psi(res.reservoir_pressure_initial_Pa) - 1600.0) < 1.0, "Initial pressure anchor must be 1600 psi"

    # Net Pay: 14 m
    assert abs(res.net_pay_m - 14.0) < 1e-4, "Net pay anchor must be 14.0 m"

    # Porosity: 0.22 (22%)
    assert abs(res.porosity - 0.22) < 1e-4, "Porosity core anchor must be 0.22"

    # API Gravity: 18.0 °API
    assert abs(fluid.oil_API - 18.0) < 1e-4, "API anchor must be 18.0 °API"

    # Viscosity Anchor: 13,000 cP at 50 °C (13.0 Pa.s at 323.15 K)
    assert abs(fluid.oil_viscosity_reference_Pa_s - 13.0) < 1e-4, "Reference viscosity anchor must be 13.0 Pa.s"
    assert abs(k_to_c(fluid.viscosity_ref_temperature_K) - 50.0) < 1e-4, "Viscosity reference temp anchor must be 50 °C"

    visc_model = ViscosityModel(fluid=fluid)
    mu_at_50c = visc_model.mu(fluid.viscosity_ref_temperature_K)
    assert abs(mu_at_50c - 13.0) < 1e-3, f"Viscosity model at 50 °C should be 13.0 Pa.s, got {mu_at_50c}"


def test_tier2_density_derivation_from_api():
    """Verify oil density is derived directly from API gravity and not desynchronized."""
    cfg = build_baghewala_calibrated_config()
    api = cfg.fluid.oil_API
    sg = 141.5 / (api + 131.5)
    expected_density = sg * 1000.0
    assert abs(cfg.fluid.oil_density_kgm3 - expected_density) < 1e-4, (
        f"Oil density {cfg.fluid.oil_density_kgm3} desynchronized from API {api}"
    )


def test_pressure_floor_fraction_wired():
    """Verify pressure_floor_fraction is cleanly wired into ModelConfig."""
    cfg = build_baghewala_calibrated_config()
    assert hasattr(cfg.model, "pressure_floor_fraction"), "ModelConfig must have pressure_floor_fraction parameter"
    assert cfg.model.pressure_floor_fraction.value == 0.3, "Default pressure floor fraction must be 0.3"

    engine = CSSPhysicsEngine(cfg)
    cycle = build_baghewala_calibrated_cycle()
    result = engine.simulate_cycle(cycle)
    prod_df = result.timeseries[result.timeseries.phase == "production"]

    P_floor_expected = cfg.reservoir.reservoir_pressure_initial_Pa * cfg.model.pressure_floor_fraction.value
    assert (prod_df.reservoir_pressure_Pa >= P_floor_expected - 1.0).all(), (
        f"Production pressure fell below configured floor {P_floor_expected}"
    )


def test_evidence_matrix_completeness():
    """Verify parameter evidence matrix is fully populated."""
    matrix = build_parameter_evidence_matrix()
    assert len(matrix) >= 50, f"Evidence matrix should cover all parameters, got {len(matrix)}"
    for item in matrix:
        assert item.parameter_name != ""
        assert item.calibration_status != ""
        assert item.confidence in ["HIGH", "MEDIUM", "LOW", "UNKNOWN"]
        assert item.transferability in ["DIRECT", "HIGH", "MODERATE", "LOW", "NOT_TRANSFERABLE"]


def test_calibrated_cycle_simulation():
    """Verify execution of full Baghewala calibrated cycle."""
    cfg = build_baghewala_calibrated_config()
    cycle = build_baghewala_calibrated_cycle()
    engine = CSSPhysicsEngine(cfg)
    result = engine.simulate_cycle(cycle)

    # State physical sanity
    assert result.summary["maximum_temperature_K"] > cfg.reservoir.reservoir_temperature_initial_K
    assert result.summary["thermal_energy_injected_J"] > 0
    assert result.summary["cumulative_heat_loss_J"] > 0
    assert result.summary["minimum_viscosity_Pa_s"] < cfg.fluid.oil_viscosity_reference_Pa_s
