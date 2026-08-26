"""
example.py
----------
Example Baghewala-LIKE heavy-oil configuration and a 3-cycle CSS simulation.

ALL numeric values below are ILLUSTRATIVE / NOT FIELD MEASURED unless noted
as coming from the general Baghewala reservoir description (temperature
range, API gravity range) given in the project brief. Everything else
(thermal conductivity, heat-loss coefficient, viscosity C parameter, etc.)
is a literature-typical placeholder for heavy-oil sandstone reservoirs and
MUST be calibrated once real data / analog-field curves are available.
"""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

from .config import (EngineConfig, ReservoirInputs, FluidProperties,
                      GeometryInputs, ModelConfig, CSSCycleInputs, Parameter)
from .units import bbl_to_m3, ft_to_m, md_to_m2, c_to_k, psi_to_pa, api_to_density_kgm3
from .engine import CSSPhysicsEngine
from .visualization import (plot_temperature, plot_viscosity, plot_thermal_energy,
                             plot_heated_radius, plot_thermal_benefit_index,
                             plot_temperature_and_viscosity, plot_multi_cycle_comparison)


def build_baghewala_like_config() -> EngineConfig:
    reservoir = ReservoirInputs(
        # -- from project brief (general field description) --
        reservoir_temperature_initial_K=c_to_k(47.0),      # 46-48 degC range given
        reservoir_pressure_initial_Pa=psi_to_pa(600),       # ILLUSTRATIVE / NOT FIELD MEASURED
        reservoir_depth_m=ft_to_m(1500),                    # ILLUSTRATIVE
        net_pay_m=ft_to_m(30),                              # ILLUSTRATIVE
        porosity=0.28,                                      # ILLUSTRATIVE (typical sandstone)
        permeability_m2=md_to_m2(800),                      # ILLUSTRATIVE
        water_saturation=0.30,                               # ILLUSTRATIVE
        oil_saturation=0.70,                                 # ILLUSTRATIVE
        rock_density_kgm3=2600.0,                            # literature (sandstone)
        rock_heat_capacity_J_kgK=920.0,                      # literature (sandstone)
        rock_thermal_conductivity_W_mK=2.0,                  # literature (sandstone, needs calibration)
        formation_volume_factor=1.03,                        # ILLUSTRATIVE
    )

    fluid = FluidProperties(
        oil_API=18.0,                                        # brief: 17-19 API
        oil_density_kgm3=api_to_density_kgm3(18.0),
        oil_specific_heat_J_kgK=1880.0,                       # literature, heavy oil
        water_density_kgm3=971.0,                             # water at ~saturation conditions
        water_specific_heat_J_kgK=4200.0,
        latent_heat_vaporization_J_kg=1.9e6,                  # literature, ~ saturation steam
        oil_viscosity_reference_Pa_s=2.0,                     # ILLUSTRATIVE: 2000 cP at reservoir T
        viscosity_ref_temperature_K=c_to_k(47.0),
        viscosity_C_parameter=4200.0,                         # ILLUSTRATIVE - NEEDS LAB PVT CALIBRATION
    )

    geometry = GeometryInputs(
        drainage_radius_m=200.0,                              # ILLUSTRATIVE
        wellbore_radius_m=0.1,
        effective_heated_radius_initial_m=3.0,                # ILLUSTRATIVE starting heated zone
    )

    model = ModelConfig(
        eta_thermal=Parameter(0.55, "-", source="literature", confidence="low",
                               note="Typical CSS range 0.4-0.7"),
        heat_loss_coefficient_W_m2K=Parameter(2.5, "W/m2/K", source="assumption",
                                               confidence="low"),
        relative_permeability_oil=Parameter(0.35, "-", source="assumption", confidence="low"),
        heated_radius_growth_factor=Parameter(1.2, "-", source="assumption", confidence="low"),
        dynamic_radius_mode=True,
        timestep_s=3600.0,
    )

    return EngineConfig(reservoir=reservoir, fluid=fluid, geometry=geometry, model=model)


def build_example_cycles():
    cycles = []
    for i in range(1, 4):
        cycles.append(CSSCycleInputs(
            steam_volume_m3=bbl_to_m3(3000),         # ILLUSTRATIVE steam volume, CWE
            steam_injection_rate_m3_s=bbl_to_m3(3000) / (5 * 86400),
            injection_duration_s=5 * 86400,           # 5-day injection
            steam_quality=0.7,                        # ILLUSTRATIVE
            steam_temperature_K=c_to_k(220),           # ILLUSTRATIVE saturation temp at inj. pressure
            injection_pressure_Pa=psi_to_pa(1200),
            soak_duration_s=3 * 86400,                 # 3-day soak
            production_duration_s=30 * 86400,          # 30-day production
            cycle_number=i,
            time_since_previous_cycle_s=0.0,
        ))
    return cycles


def run_example(output_dir: str = "example_output"):
    os.makedirs(output_dir, exist_ok=True)
    config = build_baghewala_like_config()
    engine = CSSPhysicsEngine(config)
    cycles = build_example_cycles()
    results = engine.simulate_cycles(cycles)

    for res in results:
        print(f"\n--- Cycle {res.cycle_number} summary ---")
        for k, v in res.summary.items():
            print(f"  {k}: {v}")

    # single-cycle plots (last cycle)
    last_df = results[-1].timeseries

    ax1 = plot_temperature(last_df); plt.tight_layout()
    ax1.figure.savefig(f"{output_dir}/01_temperature.png", dpi=120)

    ax2 = plot_viscosity(last_df); plt.tight_layout()
    ax2.figure.savefig(f"{output_dir}/02_viscosity.png", dpi=120)

    ax3 = plot_thermal_energy(last_df); plt.tight_layout()
    ax3.figure.savefig(f"{output_dir}/03_thermal_energy.png", dpi=120)

    ax4 = plot_heated_radius(last_df); plt.tight_layout()
    ax4.figure.savefig(f"{output_dir}/04_heated_radius.png", dpi=120)

    ax5 = plot_thermal_benefit_index(last_df); plt.tight_layout()
    ax5.figure.savefig(f"{output_dir}/05_thermal_benefit_index.png", dpi=120)

    fig6 = plot_temperature_and_viscosity(last_df)
    fig6.savefig(f"{output_dir}/06_temp_and_viscosity.png", dpi=120)

    cycle_dfs = {res.cycle_number: res.timeseries for res in results}
    ax7 = plot_multi_cycle_comparison(cycle_dfs)
    plt.tight_layout()
    ax7.figure.savefig(f"{output_dir}/07_multi_cycle_comparison.png", dpi=120)

    plt.close("all")

    print(f"\nPlots written to {output_dir}/")
    return results


if __name__ == "__main__":
    run_example()
