"""
thermal.py
----------
Reservoir thermal balance: heated-zone geometry, bulk thermal capacity,
temperature response to injected energy, thermal diffusivity, and the
optional dynamic heated-radius model.

Equations
---------
V_bulk = pi * r_heated^2 * h_net                      [m^3]
    Bulk (rock+fluid) volume of the cylindrical heated control volume.
    Assumption: uniform net pay, cylindrical symmetry about the wellbore.
    Limitation: ignores vertical heat override / gravity segregation.

C_vol = (1-phi)*rho_rock*Cp_rock
        + phi*[Sw*rho_w*Cp_w + So*rho_o*Cp_o]          [J/m3/K]
    Bulk volumetric heat capacity, rock matrix + pore fluids weighted by
    saturation. Assumption: Sw+So ~= 1 (no significant free gas).

dT = Q_effective / (C_vol * V_bulk)                    [K]
    Lumped (single-node) temperature rise from effective injected energy.
    Limitation: no internal spatial gradient - the whole heated volume is
    assumed isothermal at each timestep.

alpha = k_rock / (rho_rock * Cp_rock)                  [m^2/s]
    Thermal diffusivity, used to bound how fast the heated front can
    physically move (t_diffusion = r_heated^2 / alpha).

Dynamic heated radius (calibratable, reduced-order):
    r_heated(t) = r0 + f_cal * sqrt(alpha * t)
    This is the classic diffusion length-scale sqrt(alpha*t) scaled by a
    calibration factor f_cal (captures convective steam-front effects not
    resolved by pure conduction). It is explicitly NOT claimed to be an
    exact steam-chamber geometry - see engine docstring / model card.
    The radius growth is also capped so that the energy implied by the
    resulting volume x dT does not exceed cumulative injected energy
    (energy-conservation guard).
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from .config import ReservoirInputs, FluidProperties, ModelConfig


def thermal_diffusivity(reservoir: ReservoirInputs) -> float:
    return reservoir.rock_thermal_conductivity_W_mK / (
        reservoir.rock_density_kgm3 * reservoir.rock_heat_capacity_J_kgK)


def bulk_volumetric_heat_capacity(reservoir: ReservoirInputs,
                                   fluid: FluidProperties) -> float:
    phi = reservoir.porosity
    sw = reservoir.water_saturation
    so = reservoir.oil_saturation
    rock_term = (1.0 - phi) * reservoir.rock_density_kgm3 * reservoir.rock_heat_capacity_J_kgK
    fluid_term = phi * (sw * fluid.water_density_kgm3 * fluid.water_specific_heat_J_kgK
                         + so * fluid.oil_density_kgm3 * fluid.oil_specific_heat_J_kgK)
    return rock_term + fluid_term


def heated_volume_m3(r_heated_m: float, net_pay_m: float) -> float:
    return math.pi * r_heated_m ** 2 * net_pay_m


def grow_heated_radius_diffusive(r_current_m: float, elapsed_time_since_injection_s: float,
                                  reservoir: ReservoirInputs, model: ModelConfig,
                                  wellbore_radius_m: float, drainage_radius_m: float) -> float:
    """Passive diffusive spreading, used during soak/production when no new
    energy is being added. r_heated(t) = r0 + f_cal*sqrt(alpha*t). Radius is
    monotonically non-decreasing and capped at the drainage radius (cannot
    physically heat past the drainage boundary in this reduced-order model).
    """
    alpha = thermal_diffusivity(reservoir)
    f_cal = model.heated_radius_growth_factor.value
    r_diffusive = wellbore_radius_m + f_cal * math.sqrt(max(alpha * elapsed_time_since_injection_s, 0.0))
    r_new = max(r_diffusive, r_current_m, wellbore_radius_m)
    return min(r_new, drainage_radius_m)


def radius_for_target_energy(thermal_energy_remaining_J: float, c_vol: float,
                              net_pay_m: float, delta_T_target_K: float,
                              r_min_m: float, r_max_m: float) -> float:
    """Energy-balance-driven heated-footprint sizing, used during injection.

    Solves V from: C_vol * V * delta_T_target = E_stored
    then r = sqrt(V / (pi*h)). This is the primary radius-growth mechanism:
    as more energy is injected, the footprint grows to keep the *average*
    heated-zone temperature rise near delta_T_target (a calibratable
    fraction of steam-to-baseline temperature difference), rather than
    letting a fixed small volume absorb unlimited energy (which would be
    physically impossible - temperature cannot exceed the heat source).

    Radius is enforced non-decreasing (r_min_m = current radius) and capped
    at r_max_m (drainage radius boundary).
    """
    if delta_T_target_K <= 0 or thermal_energy_remaining_J <= 0:
        return r_min_m
    v_target = thermal_energy_remaining_J / (c_vol * delta_T_target_K)
    r_target = math.sqrt(max(v_target, 0.0) / (math.pi * net_pay_m))
    return min(max(r_target, r_min_m), r_max_m)


@dataclass
class ThermalStepResult:
    temperature_K: float
    heated_radius_m: float
    c_vol_J_m3K: float
    v_bulk_m3: float
