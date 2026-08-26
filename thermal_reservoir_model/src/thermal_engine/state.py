"""
state.py
--------
Persistent reservoir thermal state carried between CSS cycles.

This is the object that gets handed from Cycle N's end to Cycle N+1's start,
and is also the clean interface downstream models (Production Prediction,
SRP, Joint Optimization) should consume instead of reaching into engine
internals.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class ThermalState:
    reservoir_temperature_K: float
    heated_radius_m: float
    thermal_energy_remaining_J: float      # energy above baseline currently stored
    thermal_energy_injected_cumulative_J: float
    cumulative_heat_loss_J: float
    cycle_number: int
    time_since_injection_s: float
    thermal_benefit_index: float           # 0-1
    oil_viscosity_Pa_s: float
    oil_mobility: float                    # k*kro/mu  [m2/(Pa*s)]
    reservoir_pressure_Pa: float
    production_potential_index: float      # unitless interpretable index

    def copy(self) -> "ThermalState":
        return ThermalState(**self.__dict__)
