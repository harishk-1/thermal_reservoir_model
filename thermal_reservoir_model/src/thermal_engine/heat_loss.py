"""
heat_loss.py
------------
Formation heat-loss model, applied continuously during injection, soak,
and production phases (distinct from the one-time immediate wellbore loss
captured by eta_thermal in steam.py).

Equation
--------
Q_loss = U * A_surf * (T_reservoir - T_surrounding) * dt

    U        = lumped overall heat-transfer coefficient [W/m2/K]
               (represents conduction through the heated-zone boundary
               into cooler surrounding rock/over-underburden)
    A_surf   = characteristic heat-loss surface area [m2]
               (lateral cylinder surface: 2*pi*r_heated*h_net, plus
               top/bottom caps: 2*pi*r_heated^2)
    T_res, T_surr = reservoir (heated zone) and surrounding-formation
               temperatures [K]
    dt       = timestep [s]

Physical basis: Newton's law of cooling, a standard reduced-order
substitute for solving the full heat-conduction PDE at the heated-zone
boundary. U is calibratable and should be validated/tuned once soak-phase
cooling-rate field data becomes available (Section 24/33 - not an
arbitrary exponential decay, it has an explicit physical interpretation
as a lumped conduction coefficient).

Limitation: assumes a single effective U for both lateral and vertical
losses; does not distinguish overburden vs underburden thermal properties.
"""
from __future__ import annotations
import math
from .config import ModelConfig


def heat_loss_surface_area_m2(r_heated_m: float, net_pay_m: float) -> float:
    lateral = 2.0 * math.pi * r_heated_m * net_pay_m
    caps = 2.0 * math.pi * r_heated_m ** 2
    return lateral + caps


def compute_heat_loss_J(t_reservoir_K: float, t_surrounding_K: float,
                         r_heated_m: float, net_pay_m: float,
                         model: ModelConfig, dt_s: float) -> float:
    if t_reservoir_K <= t_surrounding_K:
        return 0.0
    U = model.heat_loss_coefficient_W_m2K.value
    A = heat_loss_surface_area_m2(r_heated_m, net_pay_m)
    q_loss = U * A * (t_reservoir_K - t_surrounding_K) * dt_s
    return max(q_loss, 0.0)
