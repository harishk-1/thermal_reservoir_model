"""
units.py
--------
Unit conversion utilities. All internal engine calculations use SI units:
    length      -> m
    volume      -> m^3
    pressure    -> Pa
    temperature -> K
    permeability-> m^2
    mass        -> kg
    energy      -> J
    time        -> s

User-facing convenience functions convert common petroleum-industry units
(bbl, psi, ft, md, degF, degC) into SI so field engineers can enter numbers
the way they normally think about them.
"""
from __future__ import annotations

# --- Length ---
FT_TO_M = 0.3048
IN_TO_M = 0.0254


def ft_to_m(x: float) -> float:
    return x * FT_TO_M


def m_to_ft(x: float) -> float:
    return x / FT_TO_M


# --- Volume ---
BBL_TO_M3 = 0.158987294928


def bbl_to_m3(x: float) -> float:
    return x * BBL_TO_M3


def m3_to_bbl(x: float) -> float:
    return x / BBL_TO_M3


# --- Pressure ---
PSI_TO_PA = 6894.757293168


def psi_to_pa(x: float) -> float:
    return x * PSI_TO_PA


def pa_to_psi(x: float) -> float:
    return x / PSI_TO_PA


# --- Temperature ---
def f_to_c(x: float) -> float:
    return (x - 32.0) * 5.0 / 9.0


def c_to_f(x: float) -> float:
    return x * 9.0 / 5.0 + 32.0


def c_to_k(x: float) -> float:
    return x + 273.15


def k_to_c(x: float) -> float:
    return x - 273.15


def f_to_k(x: float) -> float:
    return c_to_k(f_to_c(x))


def k_to_f(x: float) -> float:
    return c_to_f(k_to_c(x))


# --- Permeability ---
# 1 darcy = 9.869233e-13 m^2 ; 1 millidarcy = 1e-3 darcy
MD_TO_M2 = 9.869233e-16


def md_to_m2(x: float) -> float:
    return x * MD_TO_M2


def m2_to_md(x: float) -> float:
    return x / MD_TO_M2


# --- Density (API gravity -> kg/m3) ---
def api_to_density_kgm3(api: float) -> float:
    """Standard API gravity -> specific gravity -> density conversion.

    SG = 141.5 / (API + 131.5)
    rho [kg/m3] = SG * 1000 (water density at reference conditions)

    Assumption: reference water density = 1000 kg/m3 (fresh water, ~15degC).
    Limitation: does not correct for reservoir temperature/pressure.
    """
    sg = 141.5 / (api + 131.5)
    return sg * 1000.0
