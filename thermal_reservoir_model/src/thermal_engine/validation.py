"""
validation.py
--------------
Physical sanity constraints (Section 27). These raise ValueError rather
than silently correcting bad inputs - a digital twin that quietly
"fixes" nonsensical input is more dangerous than one that stops loudly.
"""
from __future__ import annotations
from .config import EngineConfig, CSSCycleInputs


def validate_config(cfg: EngineConfig) -> None:
    r = cfg.reservoir
    if r.reservoir_temperature_initial_K <= 0:
        raise ValueError("reservoir_temperature_initial_K must be > 0 K")
    if not (0.0 <= r.porosity <= 1.0):
        raise ValueError("porosity must be in [0,1]")
    if not (0.0 <= r.water_saturation <= 1.0):
        raise ValueError("water_saturation must be in [0,1]")
    if not (0.0 <= r.oil_saturation <= 1.0):
        raise ValueError("oil_saturation must be in [0,1]")
    if r.water_saturation + r.oil_saturation > 1.0001:
        raise ValueError("water_saturation + oil_saturation must be <= 1")
    if r.permeability_m2 < 0:
        raise ValueError("permeability must be >= 0")
    if r.rock_thermal_conductivity_W_mK <= 0:
        raise ValueError("rock_thermal_conductivity must be > 0")

    g = cfg.geometry
    if g.effective_heated_radius_initial_m < g.wellbore_radius_m:
        raise ValueError("heated radius must be >= wellbore radius")
    if g.drainage_radius_m <= g.wellbore_radius_m:
        raise ValueError("drainage_radius must be > wellbore_radius")

    m = cfg.model
    if not (0.0 <= m.eta_thermal.value <= 1.0):
        raise ValueError("eta_thermal must be in [0,1]")


def validate_cycle_inputs(cycle: CSSCycleInputs) -> None:
    if cycle.steam_volume_m3 < 0:
        raise ValueError("steam_volume must be >= 0")
    if not (0.0 <= cycle.steam_quality <= 1.0):
        raise ValueError("steam_quality must be in [0,1]")
    if cycle.injection_duration_s < 0 or cycle.soak_duration_s < 0 \
            or cycle.production_duration_s < 0:
        raise ValueError("phase durations must be >= 0")
    if cycle.steam_temperature_K <= 0:
        raise ValueError("steam_temperature_K must be > 0 K")


def validate_state(temperature_K: float, viscosity_Pa_s: float,
                    mobility: float, thermal_energy_J: float,
                    heated_radius_m: float, wellbore_radius_m: float,
                    thermal_benefit_index: float) -> None:
    if temperature_K <= 0:
        raise ValueError("temperature must be > 0 K")
    if viscosity_Pa_s <= 0:
        raise ValueError("viscosity must be > 0")
    if mobility < 0:
        raise ValueError("mobility must be >= 0")
    if thermal_energy_J < -1e-6:
        raise ValueError("thermal energy must be >= 0")
    if heated_radius_m < wellbore_radius_m - 1e-9:
        raise ValueError("heated radius must be >= wellbore radius")
    if not (-1e-6 <= thermal_benefit_index <= 1.0 + 1e-6):
        raise ValueError("thermal_benefit_index must be in [0,1]")
