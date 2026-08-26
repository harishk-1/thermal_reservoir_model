"""
steam.py
--------
Steam / injected thermal energy model.

Equations
---------
Q_sensible = m_steam * Cp_water * (T_steam - T_ref)
    m       = mass of injected water/steam [kg]
    Cp_water= water specific heat [J/kg/K]
    T_steam = saturation temperature at injection pressure [K]
    T_ref   = reference temperature baseline [K]

Q_latent = m_steam * X_steam * h_fg
    X_steam = steam quality [0-1], fraction of mass that is vapor
    h_fg    = latent heat of vaporization [J/kg]

Q_injected = Q_sensible + Q_latent

Assumption: steam volume is given as cold-water-equivalent (CWE), the
standard petroleum-industry convention, so mass = volume * water_density.

Limitation: does not model pressure-dependent h_fg or T_sat directly -
these must be supplied consistently (e.g. from steam tables) as inputs.
"""
from __future__ import annotations
from dataclasses import dataclass
from .config import CSSCycleInputs, FluidProperties, ModelConfig


@dataclass
class SteamEnergyResult:
    mass_kg: float
    q_sensible_J: float
    q_latent_J: float
    q_injected_J: float
    q_effective_J: float          # after eta_thermal applied
    q_immediate_loss_J: float     # (1-eta_thermal) portion - wellbore/mechanical


def compute_steam_energy(cycle: CSSCycleInputs, fluid: FluidProperties,
                          model: ModelConfig) -> SteamEnergyResult:
    if not (0.0 <= cycle.steam_quality <= 1.0):
        raise ValueError("steam_quality must be in [0,1]")

    mass_kg = cycle.steam_volume_m3 * fluid.water_density_kgm3

    q_sensible = mass_kg * fluid.water_specific_heat_J_kgK * max(
        cycle.steam_temperature_K - model.reference_temperature_K, 0.0)

    q_latent = mass_kg * cycle.steam_quality * fluid.latent_heat_vaporization_J_kg

    q_injected = q_sensible + q_latent

    eta = model.eta_thermal.value
    if not (0.0 <= eta <= 1.0):
        raise ValueError("eta_thermal must be in [0,1]")

    q_effective = eta * q_injected
    q_immediate_loss = (1.0 - eta) * q_injected

    return SteamEnergyResult(
        mass_kg=mass_kg,
        q_sensible_J=q_sensible,
        q_latent_J=q_latent,
        q_injected_J=q_injected,
        q_effective_J=q_effective,
        q_immediate_loss_J=q_immediate_loss,
    )
