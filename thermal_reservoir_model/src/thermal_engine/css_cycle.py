"""
css_cycle.py
------------
Implements the three CSS phases as explicit time-stepping simulators:
    simulate_injection()
    simulate_soak()
    simulate_production()

Each returns (list_of_timestep_records, updated ThermalState).
Baseline/far-field temperature is taken as the reservoir's original
initial temperature (T_surr for heat-loss purposes, and T_base for the
Thermal Benefit Index).

Production-phase thermal effect: cooling during production is represented
via the same Newton-cooling heat-loss term PLUS an additional
"produced-fluid enthalpy removal" term (hot fluids leaving the reservoir
carry sensible heat with them). This is a configurable assumption
(Section 14) rather than a full multiphase energy-balance solution.
"""
from __future__ import annotations
import math
from typing import List, Dict
from .config import EngineConfig, CSSCycleInputs
from .state import ThermalState
from .steam import compute_steam_energy
from .thermal import (thermal_diffusivity, bulk_volumetric_heat_capacity,
                       heated_volume_m3, grow_heated_radius_diffusive,
                       radius_for_target_energy)
from .heat_loss import compute_heat_loss_J
from .viscosity import ViscosityModel
from .mobility import oil_mobility
from .pressure import (pressure_injection_step, pressure_soak_step,
                        pressure_production_step)


def _thermal_benefit_index(T_K: float, T_base_K: float, T_peak_K: float) -> float:
    """TBI = (T - T_base) / (T_peak - T_base), clipped to [0,1].

    1 = at peak achieved temperature this cycle-history, 0 = back to
    original baseline reservoir temperature.
    """
    denom = max(T_peak_K - T_base_K, 1e-6)
    val = (T_K - T_base_K) / denom
    return min(max(val, 0.0), 1.0)


def _production_potential_index(mobility: float, mobility_ref: float,
                                 P_Pa: float, P_min_Pa: float,
                                 tbi: float) -> float:
    """Normalized, interpretable index (NOT an oil rate).

    PPI = (mobility/mobility_ref) * (P-P_min)/P_min_positive-part * TBI-weighted
    Kept in a bounded, monotonic, dimensionless form so the downstream
    Production Prediction Model can use it as a feature.
    """
    mob_term = mobility / mobility_ref if mobility_ref > 0 else 0.0
    p_term = max(P_Pa - P_min_Pa, 0.0) / max(P_min_Pa, 1.0)
    p_term = min(p_term, 5.0)  # bound extreme values
    return mob_term * (0.5 + 0.5 * tbi) * min(p_term, 1.0) if p_term <= 1.0 else mob_term * (0.5 + 0.5 * tbi)


def _make_record(t_s, phase, state: ThermalState, extra: Dict = None) -> Dict:
    rec = dict(
        time_s=t_s,
        phase=phase,
        reservoir_temperature_K=state.reservoir_temperature_K,
        heated_radius_m=state.heated_radius_m,
        thermal_energy_J=state.thermal_energy_remaining_J,
        heat_loss_cumulative_J=state.cumulative_heat_loss_J,
        oil_viscosity_Pa_s=state.oil_viscosity_Pa_s,
        oil_mobility=state.oil_mobility,
        reservoir_pressure_Pa=state.reservoir_pressure_Pa,
        production_potential_index=state.production_potential_index,
        thermal_benefit_index=state.thermal_benefit_index,
    )
    if extra:
        rec.update(extra)
    return rec


def simulate_injection(state: ThermalState, cfg: EngineConfig,
                        cycle: CSSCycleInputs, T_peak_tracker: List[float]
                        ) -> "tuple[List[Dict], ThermalState]":
    reservoir, fluid, model = cfg.reservoir, cfg.fluid, cfg.model
    T_base = reservoir.reservoir_temperature_initial_K
    dt = model.timestep_s
    n_steps = max(int(math.ceil(cycle.injection_duration_s / dt)), 1)
    actual_dt = cycle.injection_duration_s / n_steps if n_steps > 0 else 0.0

    steam_result = compute_steam_energy(cycle, fluid, model)
    q_eff_per_step = steam_result.q_effective_J / n_steps if n_steps > 0 else 0.0

    c_vol = bulk_volumetric_heat_capacity(reservoir, fluid)
    visc_model = ViscosityModel(fluid=fluid)
    mobility_ref = reservoir.permeability_m2 * model.relative_permeability_oil.value / \
        visc_model.mu(reservoir.reservoir_temperature_initial_K)

    delta_T_target = model.target_average_delta_T_fraction.value * max(
        cycle.steam_temperature_K - T_base, 0.0)
    drainage_r = cfg.geometry.drainage_radius_m

    state.reservoir_pressure_Pa = pressure_injection_step(
        state.reservoir_pressure_Pa, reservoir.reservoir_pressure_initial_Pa, model)

    records = []
    t_local = 0.0
    for i in range(n_steps):
        # 1. Add this step's effective energy to the stored-energy state.
        state.thermal_energy_remaining_J += q_eff_per_step
        state.thermal_energy_injected_cumulative_J += q_eff_per_step

        # 2. Grow the heated footprint from the energy balance (or hold
        #    fixed if dynamic radius mode is off).
        if model.dynamic_radius_mode:
            state.heated_radius_m = radius_for_target_energy(
                state.thermal_energy_remaining_J, c_vol, reservoir.net_pay_m,
                delta_T_target, r_min_m=state.heated_radius_m, r_max_m=drainage_r)
        v_bulk = heated_volume_m3(state.heated_radius_m, reservoir.net_pay_m)

        # 3. Temperature follows directly from stored energy / volume, hard
        #    capped at the steam temperature (cannot exceed the heat source).
        T_est = T_base + state.thermal_energy_remaining_J / (c_vol * v_bulk)
        state.reservoir_temperature_K = min(T_est, cycle.steam_temperature_K)

        # 4. Continuous formation heat loss this step, removed from stored energy.
        q_loss = compute_heat_loss_J(state.reservoir_temperature_K, T_base,
                                      state.heated_radius_m, reservoir.net_pay_m,
                                      model, actual_dt)
        state.thermal_energy_remaining_J = max(state.thermal_energy_remaining_J - q_loss, 0.0)
        state.cumulative_heat_loss_J += q_loss

        # 5. Re-derive temperature after the loss (same footprint).
        T_after_loss = T_base + state.thermal_energy_remaining_J / (c_vol * v_bulk)
        state.reservoir_temperature_K = min(T_after_loss, cycle.steam_temperature_K)

        t_local += actual_dt

        state.oil_viscosity_Pa_s = visc_model.mu(state.reservoir_temperature_K)
        state.oil_mobility = oil_mobility(reservoir, model, state.oil_viscosity_Pa_s)

        T_peak_tracker[0] = max(T_peak_tracker[0], state.reservoir_temperature_K)
        state.thermal_benefit_index = _thermal_benefit_index(
            state.reservoir_temperature_K, T_base, T_peak_tracker[0])
        state.production_potential_index = _production_potential_index(
            state.oil_mobility, mobility_ref, state.reservoir_pressure_Pa,
            reservoir.reservoir_pressure_initial_Pa * 0.3, state.thermal_benefit_index)

        state.time_since_injection_s = 0.0
        records.append(_make_record(t_local, "injection", state,
                                     {"q_effective_step_J": q_eff_per_step,
                                      "q_loss_step_J": q_loss}))
    return records, state


def simulate_soak(state: ThermalState, cfg: EngineConfig, cycle: CSSCycleInputs,
                   T_peak_tracker: List[float]) -> "tuple[List[Dict], ThermalState]":
    reservoir, fluid, model = cfg.reservoir, cfg.fluid, cfg.model
    T_base = reservoir.reservoir_temperature_initial_K
    dt = model.timestep_s
    n_steps = max(int(math.ceil(cycle.soak_duration_s / dt)), 1)
    actual_dt = cycle.soak_duration_s / n_steps if n_steps > 0 else 0.0
    c_vol = bulk_volumetric_heat_capacity(reservoir, fluid)
    visc_model = ViscosityModel(fluid=fluid)
    mobility_ref = reservoir.permeability_m2 * model.relative_permeability_oil.value / \
        visc_model.mu(reservoir.reservoir_temperature_initial_K)

    records = []
    t_local = 0.0
    for i in range(n_steps):
        state.time_since_injection_s += actual_dt
        t_local += actual_dt

        # Passive diffusive spreading of the footprint (no new energy input).
        if model.dynamic_radius_mode:
            state.heated_radius_m = grow_heated_radius_diffusive(
                state.heated_radius_m, state.time_since_injection_s, reservoir, model,
                cfg.geometry.wellbore_radius_m, cfg.geometry.drainage_radius_m)
        v_bulk = heated_volume_m3(state.heated_radius_m, reservoir.net_pay_m)

        # Formation heat loss removes energy from the (possibly now larger) footprint.
        q_loss = compute_heat_loss_J(state.reservoir_temperature_K, T_base,
                                      state.heated_radius_m, reservoir.net_pay_m,
                                      model, actual_dt)
        state.thermal_energy_remaining_J = max(state.thermal_energy_remaining_J - q_loss, 0.0)
        state.cumulative_heat_loss_J += q_loss

        # Temperature is stored energy spread over the (possibly larger)
        # footprint - this naturally captures "redistribution" (Section 13):
        # same energy, bigger volume => lower average temperature.
        state.reservoir_temperature_K = T_base + state.thermal_energy_remaining_J / (c_vol * v_bulk)

        state.reservoir_pressure_Pa = pressure_soak_step(
            state.reservoir_pressure_Pa, reservoir.reservoir_pressure_initial_Pa,
            actual_dt, model)

        state.oil_viscosity_Pa_s = visc_model.mu(state.reservoir_temperature_K)
        state.oil_mobility = oil_mobility(reservoir, model, state.oil_viscosity_Pa_s)
        state.thermal_benefit_index = _thermal_benefit_index(
            state.reservoir_temperature_K, T_base, T_peak_tracker[0])
        state.production_potential_index = _production_potential_index(
            state.oil_mobility, mobility_ref, state.reservoir_pressure_Pa,
            reservoir.reservoir_pressure_initial_Pa * 0.3, state.thermal_benefit_index)

        records.append(_make_record(t_local, "soak", state,
                                     {"q_loss_step_J": q_loss}))
    return records, state


def simulate_production(state: ThermalState, cfg: EngineConfig, cycle: CSSCycleInputs,
                         T_peak_tracker: List[float]) -> "tuple[List[Dict], ThermalState]":
    reservoir, fluid, model = cfg.reservoir, cfg.fluid, cfg.model
    T_base = reservoir.reservoir_temperature_initial_K
    dt = model.timestep_s
    n_steps = max(int(math.ceil(cycle.production_duration_s / dt)), 1)
    actual_dt = cycle.production_duration_s / n_steps if n_steps > 0 else 0.0
    c_vol = bulk_volumetric_heat_capacity(reservoir, fluid)
    visc_model = ViscosityModel(fluid=fluid)
    mobility_ref = reservoir.permeability_m2 * model.relative_permeability_oil.value / \
        visc_model.mu(reservoir.reservoir_temperature_initial_K)
    P_min = reservoir.reservoir_pressure_initial_Pa * model.pressure_floor_fraction.value  # configurable floor

    records = []
    t_local = 0.0
    for i in range(n_steps):
        state.time_since_injection_s += actual_dt
        t_local += actual_dt

        # Footprint frozen during production (no active heat input, and we
        # don't model produced-zone contraction) - a documented simplification.
        v_bulk = heated_volume_m3(state.heated_radius_m, reservoir.net_pay_m)

        q_loss = compute_heat_loss_J(state.reservoir_temperature_K, T_base,
                                      state.heated_radius_m, reservoir.net_pay_m,
                                      model, actual_dt)
        # Additional produced-fluid enthalpy removal, proportional to current
        # mobility (higher mobility => more hot fluid produced => faster
        # cooling). Configurable assumption, Section 14 - ILLUSTRATIVE fraction.
        produced_fluid_loss_fraction = model.produced_fluid_enthalpy_fraction.value
        q_produced = produced_fluid_loss_fraction * q_loss * (
            state.oil_mobility / mobility_ref if mobility_ref > 0 else 0.0)

        total_loss = q_loss + q_produced
        state.thermal_energy_remaining_J = max(state.thermal_energy_remaining_J - total_loss, 0.0)
        state.cumulative_heat_loss_J += total_loss

        state.reservoir_temperature_K = T_base + state.thermal_energy_remaining_J / (c_vol * v_bulk)

        state.oil_viscosity_Pa_s = visc_model.mu(state.reservoir_temperature_K)
        state.oil_mobility = oil_mobility(reservoir, model, state.oil_viscosity_Pa_s)

        state.reservoir_pressure_Pa = pressure_production_step(
            state.reservoir_pressure_Pa, state.oil_mobility / mobility_ref if mobility_ref > 0 else 0.0,
            actual_dt, model, P_min)

        state.thermal_benefit_index = _thermal_benefit_index(
            state.reservoir_temperature_K, T_base, T_peak_tracker[0])
        state.production_potential_index = _production_potential_index(
            state.oil_mobility, mobility_ref, state.reservoir_pressure_Pa,
            P_min, state.thermal_benefit_index)

        records.append(_make_record(t_local, "production", state,
                                     {"q_loss_step_J": total_loss}))
    return records, state
