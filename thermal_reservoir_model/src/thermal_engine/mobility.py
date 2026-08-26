"""
mobility.py
-----------
Oil mobility, lambda_o = k_abs * k_ro / mu_o   [m2 / (Pa.s)]

    k_abs = absolute permeability [m2]
    k_ro  = relative permeability to oil [-] (simplified scalar; a real
            Sw-dependent curve is not available for Baghewala and should
            NOT be invented - see config.py ModelConfig.relative_permeability_oil)
    mu_o  = oil viscosity at current temperature [Pa.s]

Limitation: a constant k_ro ignores saturation-dependent effects (e.g.
water-cut evolution during production). Clearly labeled simplification,
replace with a real Corey/LET curve once lab or analog data is available.
"""
from __future__ import annotations
from .config import ReservoirInputs, ModelConfig


def oil_mobility(reservoir: ReservoirInputs, model: ModelConfig, mu_o_Pa_s: float) -> float:
    if mu_o_Pa_s <= 0:
        raise ValueError("Oil viscosity must be > 0")
    k_ro = model.relative_permeability_oil.value
    return reservoir.permeability_m2 * k_ro / mu_o_Pa_s
