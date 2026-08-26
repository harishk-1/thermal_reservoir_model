"""
viscosity.py
------------
Temperature-dependent heavy-oil viscosity model.

Equation (Arrhenius-type)
--------------------------
mu(T) = mu_ref * exp[ C * (1/T - 1/T_ref) ]

    mu_ref = reference viscosity at T_ref [Pa.s]
    T, T_ref = temperature, reference temperature [K]
    C      = Arrhenius activation-energy-like constant [K]
             (fit from at least two viscosity-temperature data points;
              larger C => viscosity more sensitive to temperature, typical
              of heavy/asphaltenic crude)

Assumption: single-parameter Arrhenius form is adequate for the
20-120 degC range relevant to CSS (steam rarely pushes reservoir rock
above steam saturation temperature at injection pressure).

Limitation: does not capture non-Newtonian / shear-thinning behavior or
asphaltene-precipitation viscosity spikes at low temperature - both are
known issues for Baghewala-type crude and are flagged as future work.

The function is replaceable: pass a different callable into
ViscosityModel(correlation=...) to swap in e.g. an Andrade or a
field-calibrated polynomial fit without touching the rest of the engine.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Callable
from .config import FluidProperties


def arrhenius_viscosity(T_K: float, mu_ref: float, T_ref_K: float, C: float) -> float:
    if T_K <= 0:
        raise ValueError("Temperature must be > 0 K")
    mu = mu_ref * math.exp(C * (1.0 / T_K - 1.0 / T_ref_K))
    return max(mu, 1e-6)  # sanity floor, never non-positive


@dataclass
class ViscosityModel:
    fluid: FluidProperties
    correlation: Callable[[float, float, float, float], float] = arrhenius_viscosity

    def mu(self, T_K: float) -> float:
        return self.correlation(
            T_K,
            self.fluid.oil_viscosity_reference_Pa_s,
            self.fluid.viscosity_ref_temperature_K,
            self.fluid.viscosity_C_parameter,
        )
