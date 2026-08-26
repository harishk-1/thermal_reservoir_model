"""
run_experiments.py
------------------
Level 2 Physics Verification Experiments Harness.
Executes Experiments A, B, C, D without modifying any core engine files.
Saves CSV data, PNG plots, SVG plots, and consolidated experiment_results.csv.
"""
from __future__ import annotations
import sys
import os
import math
import pandas as pd
import numpy as np

# Try importing matplotlib
HAVE_MATPLOTLIB = False
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MATPLOTLIB = True
except ImportError:
    HAVE_MATPLOTLIB = False

# Ensure thermal_engine package is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from thermal_engine.config import (EngineConfig, ReservoirInputs, FluidProperties,
                                    GeometryInputs, ModelConfig, CSSCycleInputs, Parameter)
from thermal_engine.units import bbl_to_m3, ft_to_m, md_to_m2, c_to_k, psi_to_pa, api_to_density_kgm3, k_to_c
from thermal_engine.engine import CSSPhysicsEngine
from thermal_engine.viscosity import ViscosityModel


def pa_s_to_cp(x: float) -> float:
    return x * 1000.0


def get_base_config() -> EngineConfig:
    reservoir = ReservoirInputs(
        reservoir_temperature_initial_K=c_to_k(47.0),
        reservoir_pressure_initial_Pa=psi_to_pa(600),
        reservoir_depth_m=ft_to_m(1500),
        net_pay_m=ft_to_m(30),
        porosity=0.28,
        permeability_m2=md_to_m2(800),
        water_saturation=0.30,
        oil_saturation=0.70,
        rock_density_kgm3=2600.0,
        rock_heat_capacity_J_kgK=920.0,
        rock_thermal_conductivity_W_mK=2.0,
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
        dynamic_radius_mode=True,
        timestep_s=3600.0,
    )
    return EngineConfig(reservoir=reservoir, fluid=fluid, geometry=geometry, model=model)


def get_base_cycle(steam_volume_m3: float = 300.0, soak_days: float = 3.0) -> CSSCycleInputs:
    return CSSCycleInputs(
        steam_volume_m3=steam_volume_m3,
        steam_injection_rate_m3_s=steam_volume_m3 / (5 * 86400) if steam_volume_m3 > 0 else 0.0,
        injection_duration_s=5 * 86400,
        steam_quality=0.7,
        steam_temperature_K=c_to_k(220),
        injection_pressure_Pa=psi_to_pa(1200),
        soak_duration_s=soak_days * 86400,
        production_duration_s=30 * 86400,
        cycle_number=1,
        time_since_previous_cycle_s=0.0,
    )


def save_svg_plot(lines: list, xlabel: str, ylabel: str, title: str, filename: str):
    """Simple pure-python SVG plotter."""
    width, height = 700, 450
    margin_l, margin_r, margin_t, margin_b = 70, 30, 50, 60
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b

    all_x = [x for _, xs, ys in lines for x in xs]
    all_y = [y for _, xs, ys in lines for y in ys]
    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    
    if max_x == min_x: max_x += 1.0
    if max_y == min_y: max_y += 1.0

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

    svg = [f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg" style="background-color:white; font-family:sans-serif;">']
    svg.append(f'<text x="{width/2}" y="{margin_t/2}" text-anchor="middle" font-size="16" font-weight="bold">{title}</text>')
    
    # Axes
    svg.append(f'<line x1="{margin_l}" y1="{margin_t}" x2="{margin_l}" y2="{margin_t+plot_h}" stroke="#333" stroke-width="2"/>')
    svg.append(f'<line x1="{margin_l}" y1="{margin_t+plot_h}" x2="{margin_l+plot_w}" y2="{margin_t+plot_h}" stroke="#333" stroke-width="2"/>')
    
    # Grid & ticks
    for i in range(6):
        ty = margin_t + plot_h - i * (plot_h / 5)
        val_y = min_y + i * (max_y - min_y) / 5
        svg.append(f'<line x1="{margin_l}" y1="{ty}" x2="{margin_l+plot_w}" y2="{ty}" stroke="#eee" stroke-width="1"/>')
        svg.append(f'<text x="{margin_l-8}" y="{ty+4}" text-anchor="end" font-size="11">{val_y:.1f}</text>')
        
        tx = margin_l + i * (plot_w / 5)
        val_x = min_x + i * (max_x - min_x) / 5
        svg.append(f'<line x1="{tx}" y1="{margin_t+plot_h}" x2="{tx}" y2="{margin_t+plot_h+5}" stroke="#333" stroke-width="1"/>')
        svg.append(f'<text x="{tx}" y="{margin_t+plot_h+20}" text-anchor="middle" font-size="11">{val_x:.1f}</text>')

    # Axis Labels
    svg.append(f'<text x="{margin_l + plot_w/2}" y="{height-15}" text-anchor="middle" font-size="13">{xlabel}</text>')
    svg.append(f'<text x="{18}" y="{margin_t + plot_h/2}" text-anchor="middle" font-size="13" transform="rotate(-90, 18, {margin_t + plot_h/2})">{ylabel}</text>')

    # Plot Lines
    for idx, (label, xs, ys) in enumerate(lines):
        color = colors[idx % len(colors)]
        pts = []
        for x, y in zip(xs, ys):
            px = margin_l + (x - min_x) / (max_x - min_x) * plot_w
            py = margin_t + plot_h - (y - min_y) / (max_y - min_y) * plot_h
            pts.append(f"{px:.1f},{py:.1f}")
        svg.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        
        # Legend item
        leg_x = margin_l + 20 + idx * 150
        leg_y = margin_t + 20
        svg.append(f'<line x1="{leg_x}" y1="{leg_y}" x2="{leg_x+25}" y2="{leg_y}" stroke="{color}" stroke-width="3"/>')
        svg.append(f'<text x="{leg_x+30}" y="{leg_y+4}" font-size="11">{label}</text>')

    svg.append('</svg>')
    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(svg))


def run_experiment_a(output_dir: str) -> pd.DataFrame:
    """Experiment A — Steam volume sweep: 100, 200, 300 m³"""
    print("\n--- Running Experiment A: Steam Volume Sweep ---")
    volumes = [100.0, 200.0, 300.0]
    records = []
    plot_lines = []
    
    if HAVE_MATPLOTLIB:
        fig, ax = plt.subplots(figsize=(8, 5))

    for vol in volumes:
        cfg = get_base_config()
        engine = CSSPhysicsEngine(cfg)
        cycle = get_base_cycle(steam_volume_m3=vol)
        res = engine.simulate_cycle(cycle)
        df = res.timeseries
        
        inj_df = df[df.phase == "injection"]
        soak_df = df[df.phase == "soak"]
        prod_df = df[df.phase == "production"]
        
        T_inj_end = inj_df.reservoir_temperature_K.iloc[-1] if len(inj_df) else np.nan
        T_soak_end = soak_df.reservoir_temperature_K.iloc[-1] if len(soak_df) else np.nan
        T_prod_end = prod_df.reservoir_temperature_K.iloc[-1] if len(prod_df) else np.nan
        
        records.append({
            "experiment": "Exp_A_Steam_Volume",
            "steam_volume_m3": vol,
            "injected_thermal_energy_J": res.summary["thermal_energy_injected_J"],
            "peak_reservoir_temperature_K": res.summary["maximum_temperature_K"],
            "peak_reservoir_temperature_C": k_to_c(res.summary["maximum_temperature_K"]),
            "end_of_injection_temperature_K": T_inj_end,
            "end_of_soak_temperature_K": T_soak_end,
            "end_of_production_temperature_K": T_prod_end,
            "total_heat_loss_J": res.summary["cumulative_heat_loss_J"],
            "remaining_thermal_energy_J": res.summary["thermal_energy_remaining_J"],
        })
        
        t_days = (df["elapsed_time_s"] / 86400.0).tolist()
        t_degc = (df["reservoir_temperature_K"] - 273.15).tolist()
        plot_lines.append((f"V_steam = {vol} m³", t_days, t_degc))
        
        if HAVE_MATPLOTLIB:
            ax.plot(t_days, t_degc, label=f"V_steam = {vol} m³")
        
    save_svg_plot(plot_lines, "Elapsed Time (days)", "Reservoir Temperature (°C)",
                  "Experiment A: Temperature vs Steam Volume",
                  os.path.join(output_dir, "exp_a_steam_volume_temperature.svg"))

    if HAVE_MATPLOTLIB:
        ax.set_xlabel("Elapsed Time (days)")
        ax.set_ylabel("Reservoir Temperature (°C)")
        ax.set_title("Experiment A: Temperature Trajectory vs Steam Volume")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()
        plt.tight_layout()
        fig.savefig(os.path.join(output_dir, "exp_a_steam_volume_temperature.png"), dpi=150)
        plt.close(fig)
    
    exp_df = pd.DataFrame(records)
    exp_df.to_csv(os.path.join(output_dir, "exp_a_results.csv"), index=False)
    return exp_df


def run_experiment_b(output_dir: str) -> pd.DataFrame:
    """Experiment B — Heat-loss coefficient sweep: low (0.5), medium (2.5), high (10.0) W/m²K"""
    print("\n--- Running Experiment B: Heat Loss Coefficient Sweep ---")
    u_values = [0.5, 2.5, 10.0]
    records = []
    plot_lines = []
    
    if HAVE_MATPLOTLIB:
        fig, ax = plt.subplots(figsize=(8, 5))

    for u in u_values:
        cfg = get_base_config()
        cfg.model.heat_loss_coefficient_W_m2K = Parameter(u, "W/m2/K")
        engine = CSSPhysicsEngine(cfg)
        cycle = get_base_cycle(steam_volume_m3=300.0)
        res = engine.simulate_cycle(cycle)
        df = res.timeseries
        
        soak_df = df[df.phase == "soak"]
        prod_df = df[df.phase == "production"]
        
        T_soak_end = soak_df.reservoir_temperature_K.iloc[-1] if len(soak_df) else np.nan
        T_prod_end = prod_df.reservoir_temperature_K.iloc[-1] if len(prod_df) else np.nan
        
        records.append({
            "experiment": "Exp_B_Heat_Loss_Coeff",
            "heat_loss_coefficient_W_m2K": u,
            "peak_reservoir_temperature_K": res.summary["maximum_temperature_K"],
            "temperature_at_end_of_soak_K": T_soak_end,
            "temperature_at_end_of_production_K": T_prod_end,
            "total_heat_loss_J": res.summary["cumulative_heat_loss_J"],
            "remaining_thermal_energy_J": res.summary["thermal_energy_remaining_J"],
        })
        
        t_days = (df["elapsed_time_s"] / 86400.0).tolist()
        t_degc = (df["reservoir_temperature_K"] - 273.15).tolist()
        plot_lines.append((f"U = {u} W/m²K", t_days, t_degc))
        
        if HAVE_MATPLOTLIB:
            ax.plot(t_days, t_degc, label=f"U = {u} W/m²K")

    save_svg_plot(plot_lines, "Elapsed Time (days)", "Reservoir Temperature (°C)",
                  "Experiment B: Temperature vs Heat Loss Coefficient U",
                  os.path.join(output_dir, "exp_b_heat_loss_temperature.svg"))

    if HAVE_MATPLOTLIB:
        ax.set_xlabel("Elapsed Time (days)")
        ax.set_ylabel("Reservoir Temperature (°C)")
        ax.set_title("Experiment B: Temperature Trajectory vs Heat Loss Coefficient U")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()
        plt.tight_layout()
        fig.savefig(os.path.join(output_dir, "exp_b_heat_loss_temperature.png"), dpi=150)
        plt.close(fig)
    
    exp_df = pd.DataFrame(records)
    exp_df.to_csv(os.path.join(output_dir, "exp_b_results.csv"), index=False)
    return exp_df


def run_experiment_c(output_dir: str) -> pd.DataFrame:
    """Experiment C — Soak duration sweep: 0, 2, 5, 10 days"""
    print("\n--- Running Experiment C: Soak Duration Sweep ---")
    soak_days_list = [0.0, 2.0, 5.0, 10.0]
    records = []
    plot_lines_t = []
    plot_lines_e = []
    
    if HAVE_MATPLOTLIB:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for soak_d in soak_days_list:
        cfg = get_base_config()
        engine = CSSPhysicsEngine(cfg)
        cycle = get_base_cycle(steam_volume_m3=300.0, soak_days=soak_d)
        res = engine.simulate_cycle(cycle)
        df = res.timeseries
        
        inj_df = df[df.phase == "injection"]
        soak_df = df[df.phase == "soak"]
        prod_df = df[df.phase == "production"]
        
        T_soak_end = soak_df.reservoir_temperature_K.iloc[-1] if len(soak_df) else (
            inj_df.reservoir_temperature_K.iloc[-1] if len(inj_df) else np.nan
        )
        T_prod_end = prod_df.reservoir_temperature_K.iloc[-1] if len(prod_df) else np.nan
        
        records.append({
            "experiment": "Exp_C_Soak_Duration",
            "soak_duration_days": soak_d,
            "peak_temperature_K": res.summary["maximum_temperature_K"],
            "end_of_soak_temperature_K": T_soak_end,
            "end_of_production_temperature_K": T_prod_end,
            "cumulative_heat_loss_J": res.summary["cumulative_heat_loss_J"],
            "remaining_thermal_energy_J": res.summary["thermal_energy_remaining_J"],
            "energy_added_during_soak_J": 0.0,
        })
        
        t_days = (df["elapsed_time_s"] / 86400.0).tolist()
        t_degc = (df["reservoir_temperature_K"] - 273.15).tolist()
        e_gj = (df["thermal_energy_J"] / 1e9).tolist()
        
        plot_lines_t.append((f"Soak = {soak_d:.0f} d", t_days, t_degc))
        plot_lines_e.append((f"Soak = {soak_d:.0f} d", t_days, e_gj))
        
        if HAVE_MATPLOTLIB:
            ax1.plot(t_days, t_degc, label=f"Soak = {soak_d:.0f} d")
            ax2.plot(t_days, e_gj, label=f"Soak = {soak_d:.0f} d")

    save_svg_plot(plot_lines_t, "Elapsed Time (days)", "Reservoir Temperature (°C)",
                  "Experiment C: Temperature vs Soak Duration",
                  os.path.join(output_dir, "exp_c_soak_duration_temp.svg"))
    save_svg_plot(plot_lines_e, "Elapsed Time (days)", "Stored Energy (GJ)",
                  "Experiment C: Stored Energy vs Soak Duration",
                  os.path.join(output_dir, "exp_c_soak_duration_energy.svg"))

    if HAVE_MATPLOTLIB:
        ax1.set_xlabel("Elapsed Time (days)")
        ax1.set_ylabel("Reservoir Temperature (°C)")
        ax1.set_title("Experiment C: Temperature Trajectory vs Soak Duration")
        ax1.grid(True, linestyle="--", alpha=0.5)
        ax1.legend()
        
        ax2.set_xlabel("Elapsed Time (days)")
        ax2.set_ylabel("Stored Thermal Energy (GJ)")
        ax2.set_title("Experiment C: Stored Thermal Energy Trajectory vs Soak Duration")
        ax2.grid(True, linestyle="--", alpha=0.5)
        ax2.legend()
        
        plt.tight_layout()
        fig.savefig(os.path.join(output_dir, "exp_c_soak_duration.png"), dpi=150)
        plt.close(fig)
    
    exp_df = pd.DataFrame(records)
    exp_df.to_csv(os.path.join(output_dir, "exp_c_results.csv"), index=False)
    return exp_df


def run_experiment_d(output_dir: str) -> pd.DataFrame:
    """Experiment D — Temperature vs Viscosity correlation sweep (20 °C to 200 °C)"""
    print("\n--- Running Experiment D: Temperature vs Viscosity Sweep ---")
    cfg = get_base_config()
    visc_model = ViscosityModel(fluid=cfg.fluid)
    
    temps_C = np.arange(20.0, 201.0, 10.0)
    records = []
    t_c_list = []
    mu_cp_list = []
    
    for T_c in temps_C:
        T_k = c_to_k(T_c)
        mu_pa_s = visc_model.mu(T_k)
        mu_cp = pa_s_to_cp(mu_pa_s)
        t_c_list.append(T_c)
        mu_cp_list.append(mu_cp)
        records.append({
            "experiment": "Exp_D_Temp_Viscosity",
            "temperature_C": T_c,
            "temperature_K": T_k,
            "viscosity_Pa_s": mu_pa_s,
            "viscosity_cP": mu_cp,
        })
        
    exp_df = pd.DataFrame(records)
    exp_df.to_csv(os.path.join(output_dir, "exp_d_results.csv"), index=False)
    
    save_svg_plot([("Arrhenius Viscosity Model", t_c_list, mu_cp_list)],
                  "Temperature (°C)", "Viscosity (cP)",
                  "Experiment D: Oil Viscosity vs Temperature",
                  os.path.join(output_dir, "exp_d_viscosity_temperature.svg"))

    if HAVE_MATPLOTLIB:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        ax1.plot(exp_df["temperature_C"], exp_df["viscosity_cP"], "o-", color="purple")
        ax1.set_xlabel("Temperature (°C)")
        ax1.set_ylabel("Viscosity (cP)")
        ax1.set_title("Experiment D: Oil Viscosity vs Temperature (Linear)")
        ax1.grid(True, linestyle="--", alpha=0.5)
        
        ax2.semilogy(exp_df["temperature_C"], exp_df["viscosity_cP"], "o-", color="purple")
        ax2.set_xlabel("Temperature (°C)")
        ax2.set_ylabel("Viscosity (cP, log scale)")
        ax2.set_title("Experiment D: Oil Viscosity vs Temperature (Log Scale)")
        ax2.grid(True, linestyle="--", alpha=0.5)
        
        plt.tight_layout()
        fig.savefig(os.path.join(output_dir, "exp_d_viscosity_temperature.png"), dpi=150)
        plt.close(fig)
    
    return exp_df


def main():
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(exp_dir, exist_ok=True)
    
    df_a = run_experiment_a(exp_dir)
    df_b = run_experiment_b(exp_dir)
    df_c = run_experiment_c(exp_dir)
    df_d = run_experiment_d(exp_dir)
    
    # Create consolidated experiment_results.csv
    all_summary_rows = []
    
    for _, row in df_a.iterrows():
        all_summary_rows.append(row.to_dict())
    for _, row in df_b.iterrows():
        all_summary_rows.append(row.to_dict())
    for _, row in df_c.iterrows():
        all_summary_rows.append(row.to_dict())
        
    combined_df = pd.DataFrame(all_summary_rows)
    combined_df.to_csv(os.path.join(exp_dir, "experiment_results.csv"), index=False)
    
    print("\nAll Level 2 Physics Verification Experiments executed successfully.")
    print(f"Results written to: {exp_dir}")

if __name__ == "__main__":
    main()
