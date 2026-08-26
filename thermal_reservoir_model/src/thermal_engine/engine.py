"""
engine.py
---------
Public API for the CSS thermal physics engine.

    engine = CSSPhysicsEngine(config)
    result = engine.simulate_cycle(cycle_inputs)          # single cycle
    results = engine.simulate_cycles([cycle1, cycle2, ...])  # multi-cycle,
                                                            #   thermal state
                                                            #   carries over

IMPORTANT LIMITATION (Section 30): this is a reduced-order CSS thermal
physics engine for a digital twin, not a full commercial-grade reservoir
simulator. See README.md / Model Card for scope.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional
import pandas as pd

from .config import EngineConfig, CSSCycleInputs
from .state import ThermalState
from .thermal import bulk_volumetric_heat_capacity, heated_volume_m3
from .viscosity import ViscosityModel
from .mobility import oil_mobility
from .validation import validate_config, validate_cycle_inputs, validate_state
from .css_cycle import simulate_injection, simulate_soak, simulate_production


@dataclass
class CycleResult:
    cycle_number: int
    timeseries: pd.DataFrame
    final_state: ThermalState
    summary: dict


class CSSPhysicsEngine:
    def __init__(self, config: EngineConfig):
        validate_config(config)
        self.config = config
        self._T_peak_tracker = [config.reservoir.reservoir_temperature_initial_K]
        self.state = self._initial_state()

    def _initial_state(self) -> ThermalState:
        reservoir, fluid, model = self.config.reservoir, self.config.fluid, self.config.model
        visc_model = ViscosityModel(fluid=fluid)
        mu0 = visc_model.mu(reservoir.reservoir_temperature_initial_K)
        mob0 = oil_mobility(reservoir, model, mu0)
        return ThermalState(
            reservoir_temperature_K=reservoir.reservoir_temperature_initial_K,
            heated_radius_m=self.config.geometry.effective_heated_radius_initial_m,
            thermal_energy_remaining_J=0.0,
            thermal_energy_injected_cumulative_J=0.0,
            cumulative_heat_loss_J=0.0,
            cycle_number=0,
            time_since_injection_s=0.0,
            thermal_benefit_index=0.0,
            oil_viscosity_Pa_s=mu0,
            oil_mobility=mob0,
            reservoir_pressure_Pa=reservoir.reservoir_pressure_initial_Pa,
            production_potential_index=0.0,
        )

    def simulate_cycle(self, cycle: CSSCycleInputs,
                        starting_state: Optional[ThermalState] = None) -> CycleResult:
        validate_cycle_inputs(cycle)
        state = (starting_state or self.state).copy()
        state.cycle_number = cycle.cycle_number

        all_records = []

        inj_records, state = simulate_injection(state, self.config, cycle, self._T_peak_tracker)
        all_records += inj_records

        soak_records, state = simulate_soak(state, self.config, cycle, self._T_peak_tracker)
        all_records += soak_records

        prod_records, state = simulate_production(state, self.config, cycle, self._T_peak_tracker)
        all_records += prod_records

        validate_state(state.reservoir_temperature_K, state.oil_viscosity_Pa_s,
                        state.oil_mobility, state.thermal_energy_remaining_J,
                        state.heated_radius_m, self.config.geometry.wellbore_radius_m,
                        state.thermal_benefit_index)

        df = pd.DataFrame(all_records)
        # cumulative elapsed time across phases for convenient plotting
        df["elapsed_time_s"] = _cumulative_phase_time(df)

        summary = _summarize(df, state)

        self.state = state
        return CycleResult(cycle_number=cycle.cycle_number, timeseries=df,
                            final_state=state, summary=summary)

    def simulate_cycles(self, cycles: List[CSSCycleInputs]) -> List[CycleResult]:
        results = []
        for cycle in cycles:
            results.append(self.simulate_cycle(cycle))
        return results


def _cumulative_phase_time(df: pd.DataFrame) -> pd.Series:
    """Recompute a monotonically increasing elapsed-time column since each
    phase's `time_s` resets/accumulates locally within that phase."""
    elapsed = []
    offset = 0.0
    last_phase = None
    last_t = 0.0
    for _, row in df.iterrows():
        phase = row["phase"]
        t = row["time_s"]
        if phase != last_phase:
            offset += last_t if last_phase is not None else 0.0
            last_phase = phase
        elapsed.append(offset + t)
        last_t = t
    return pd.Series(elapsed, index=df.index)


def _summarize(df: pd.DataFrame, final_state: ThermalState) -> dict:
    soak_df = df[df.phase == "soak"]
    prod_df = df[df.phase == "production"]
    return dict(
        maximum_temperature_K=df.reservoir_temperature_K.max(),
        temperature_at_end_of_soak_K=(soak_df.reservoir_temperature_K.iloc[-1]
                                       if len(soak_df) else None),
        temperature_at_end_of_production_K=(prod_df.reservoir_temperature_K.iloc[-1]
                                             if len(prod_df) else None),
        maximum_heated_radius_m=df.heated_radius_m.max(),
        thermal_energy_injected_J=final_state.thermal_energy_injected_cumulative_J,
        thermal_energy_remaining_J=final_state.thermal_energy_remaining_J,
        cumulative_heat_loss_J=final_state.cumulative_heat_loss_J,
        minimum_viscosity_Pa_s=df.oil_viscosity_Pa_s.min(),
        final_viscosity_Pa_s=df.oil_viscosity_Pa_s.iloc[-1],
        thermal_benefit_at_end=final_state.thermal_benefit_index,
    )
