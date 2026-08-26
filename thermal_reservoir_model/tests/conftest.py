"""
tests/conftest.py
------------------
Shared test fixtures - illustrative config used only for validating physical
behavior and directional correctness.
"""
import os
import sys

TEST_ROOT = os.path.dirname(os.path.abspath(__file__))
TRM_ROOT = os.path.abspath(os.path.join(TEST_ROOT, ".."))
SRC_ROOT = os.path.join(TRM_ROOT, "src")

for p in [SRC_ROOT, TRM_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import pytest
    HAVE_PYTEST = True
except ImportError:
    HAVE_PYTEST = False

from thermal_engine.config import (
    EngineConfig, ReservoirInputs, FluidProperties,
    GeometryInputs, ModelConfig, CSSCycleInputs, Parameter
)
from thermal_engine.units import c_to_k, psi_to_pa, api_to_density_kgm3


def make_config(rock_thermal_conductivity=2.0, dynamic_radius=True):
    reservoir = ReservoirInputs(
        reservoir_temperature_initial_K=c_to_k(47.0),
        reservoir_pressure_initial_Pa=psi_to_pa(600),
        reservoir_depth_m=450.0,
        net_pay_m=9.0,
        porosity=0.28,
        permeability_m2=8e-13,
        water_saturation=0.30,
        oil_saturation=0.70,
        rock_density_kgm3=2600.0,
        rock_heat_capacity_J_kgK=920.0,
        rock_thermal_conductivity_W_mK=rock_thermal_conductivity,
        formation_volume_factor=1.03,
    )
    fluid = FluidProperties(
        oil_API=18.0,
        oil_density_kgm3=api_to_density_kgm3(18.0),
        oil_specific_heat_J_kgK=1880.0,
        water_density_kgm3=971.0,
        water_specific_heat_J_kgK=4200.0,
        latent_heat_vaporization_J_kg=1.9e6,
        oil_viscosity_reference_Pa_s=2.0,
        viscosity_ref_temperature_K=c_to_k(47.0),
        viscosity_C_parameter=4200.0,
    )
    geometry = GeometryInputs(
        drainage_radius_m=200.0,
        wellbore_radius_m=0.1,
        effective_heated_radius_initial_m=3.0,
    )
    model = ModelConfig(
        eta_thermal=Parameter(0.55, "-"),
        heat_loss_coefficient_W_m2K=Parameter(2.5, "W/m2/K"),
        relative_permeability_oil=Parameter(0.35, "-"),
        heated_radius_growth_factor=Parameter(1.2, "-"),
        dynamic_radius_mode=dynamic_radius,
        timestep_s=3600.0,
    )
    return EngineConfig(reservoir=reservoir, fluid=fluid, geometry=geometry, model=model)


def make_cycle(steam_volume_m3=477.0, cycle_number=1, steam_quality=0.7):
    return CSSCycleInputs(
        steam_volume_m3=steam_volume_m3,
        steam_injection_rate_m3_s=steam_volume_m3 / (5 * 86400) if steam_volume_m3 > 0 else 0.0,
        injection_duration_s=5 * 86400,
        steam_quality=steam_quality,
        steam_temperature_K=c_to_k(220),
        injection_pressure_Pa=psi_to_pa(1200),
        soak_duration_s=3 * 86400,
        production_duration_s=10 * 86400,
        cycle_number=cycle_number,
        time_since_previous_cycle_s=0.0,
    )


if HAVE_PYTEST:
    @pytest.fixture
    def base_config():
        return make_config()
