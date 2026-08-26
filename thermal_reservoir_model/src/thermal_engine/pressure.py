"""
pressure.py
-----------
REDUCED-ORDER pressure response model - explicitly NOT a pressure-transient
simulator. Isolated from the thermal model so it can later be swapped for a
rigorous reservoir-flow (e.g. material balance / numerical) model without
touching thermal.py.

Behavior modeled
-----------------
Injection phase:
    P += pressure_injection_boost_fraction * P_initial   (near-wellbore bump)

Soak phase (relaxation toward P_initial, representing pressure
equilibration/dissipation away from the wellbore):
    dP/dt = -k_relax * (P - P_initial)

Production phase (depletion, lumped compressibility-driven decline):
    dP/dt = -k_decline * q_prod_relative

    where q_prod_relative is taken proportional to current oil mobility
    (a higher-mobility reservoir is assumed to be produced faster given a
    fixed choke/pump setting - a simplification, not a rate solution).

Limitation: no explicit pore-volume compressibility, no aquifer support,
no interference between wells. Provides a plausible, bounded, monotonic
qualitative trend only.
"""
from __future__ import annotations
from .config import ModelConfig


def pressure_injection_step(P_current_Pa: float, P_initial_Pa: float,
                             model: ModelConfig) -> float:
    boost = model.pressure_injection_boost_fraction.value * P_initial_Pa
    return P_current_Pa + boost


def pressure_soak_step(P_current_Pa: float, P_initial_Pa: float,
                        dt_s: float, model: ModelConfig) -> float:
    k_relax = model.pressure_relaxation_rate.value
    dP = -k_relax * (P_current_Pa - P_initial_Pa) * dt_s
    return P_current_Pa + dP


def pressure_production_step(P_current_Pa: float, mobility_relative: float,
                              dt_s: float, model: ModelConfig,
                              P_floor_Pa: float) -> float:
    k_decline = model.pressure_decline_coefficient.value
    dP = -k_decline * mobility_relative * dt_s
    P_new = P_current_Pa + dP
    return max(P_new, P_floor_Pa)
