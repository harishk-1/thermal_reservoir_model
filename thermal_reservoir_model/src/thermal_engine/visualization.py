"""
visualization.py
-----------------
Plotting functions for SIH demonstration (Section 23).
All functions accept a pandas DataFrame as returned in CycleResult.timeseries
(or a concatenation of several, with a 'cycle' column added for comparisons).
"""
from __future__ import annotations
import matplotlib.pyplot as plt
import pandas as pd

_PHASE_COLORS = {"injection": "#ffdddd", "soak": "#ddeeff", "production": "#ddffdd"}


def _shade_phases(ax, df: pd.DataFrame, x_col="elapsed_time_s", x_scale=1.0):
    """Shade phase regions. x_scale must match whatever divisor the caller
    used on the x data being plotted (e.g. 3600 to convert seconds->hours),
    or the shading and the data curve will be in mismatched units and the
    axis will stretch to fit both, squashing the real curve."""
    phase_changes = df["phase"] != df["phase"].shift()
    boundaries = df.index[phase_changes].tolist() + [df.index[-1]]
    for i in range(len(boundaries) - 1):
        start_idx, end_idx = boundaries[i], boundaries[i + 1]
        phase = df.loc[start_idx, "phase"]
        ax.axvspan(df.loc[start_idx, x_col] / x_scale, df.loc[end_idx, x_col] / x_scale,
                   color=_PHASE_COLORS.get(phase, "white"), alpha=0.3, lw=0)


def plot_temperature(df: pd.DataFrame, ax=None, title="Reservoir Temperature vs Time"):
    ax = ax or plt.subplots(figsize=(9, 4))[1]
    _shade_phases(ax, df, x_scale=3600)
    ax.plot(df.elapsed_time_s / 3600, df.reservoir_temperature_K - 273.15, color="firebrick")
    ax.set_xlabel("Time [hours]"); ax.set_ylabel("Temperature [degC]")
    ax.set_title(title)
    return ax


def plot_viscosity(df: pd.DataFrame, ax=None, title="Oil Viscosity vs Time"):
    ax = ax or plt.subplots(figsize=(9, 4))[1]
    _shade_phases(ax, df, x_scale=3600)
    ax.plot(df.elapsed_time_s / 3600, df.oil_viscosity_Pa_s * 1000, color="darkorange")
    ax.set_xlabel("Time [hours]"); ax.set_ylabel("Viscosity [cP]")
    ax.set_yscale("log")
    ax.set_title(title)
    return ax


def plot_thermal_energy(df: pd.DataFrame, ax=None, title="Thermal Energy vs Time"):
    ax = ax or plt.subplots(figsize=(9, 4))[1]
    _shade_phases(ax, df, x_scale=3600)
    ax.plot(df.elapsed_time_s / 3600, df.thermal_energy_J / 1e9, color="purple",
            label="Energy remaining (above baseline)")
    ax.plot(df.elapsed_time_s / 3600, df.heat_loss_cumulative_J / 1e9, color="gray",
            linestyle="--", label="Cumulative heat loss")
    ax.set_xlabel("Time [hours]"); ax.set_ylabel("Energy [GJ]")
    ax.legend(); ax.set_title(title)
    return ax


def plot_heated_radius(df: pd.DataFrame, ax=None, title="Heated Radius vs Time"):
    ax = ax or plt.subplots(figsize=(9, 4))[1]
    _shade_phases(ax, df, x_scale=3600)
    ax.plot(df.elapsed_time_s / 3600, df.heated_radius_m, color="teal")
    ax.set_xlabel("Time [hours]"); ax.set_ylabel("Heated radius [m]")
    ax.set_title(title)
    return ax


def plot_thermal_benefit_index(df: pd.DataFrame, ax=None, title="Thermal Benefit Index vs Time"):
    ax = ax or plt.subplots(figsize=(9, 4))[1]
    _shade_phases(ax, df, x_scale=3600)
    ax.plot(df.elapsed_time_s / 3600, df.thermal_benefit_index, color="green")
    ax.set_xlabel("Time [hours]"); ax.set_ylabel("Thermal Benefit Index [0-1]")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(title)
    return ax


def plot_temperature_and_viscosity(df: pd.DataFrame, title="Temperature & Viscosity"):
    fig, ax1 = plt.subplots(figsize=(9, 4))
    _shade_phases(ax1, df, x_scale=3600)
    ax1.plot(df.elapsed_time_s / 3600, df.reservoir_temperature_K - 273.15,
             color="firebrick", label="Temperature")
    ax1.set_xlabel("Time [hours]"); ax1.set_ylabel("Temperature [degC]", color="firebrick")
    ax2 = ax1.twinx()
    ax2.plot(df.elapsed_time_s / 3600, df.oil_viscosity_Pa_s * 1000,
             color="darkorange", label="Viscosity")
    ax2.set_ylabel("Viscosity [cP]", color="darkorange")
    ax2.set_yscale("log")
    fig.suptitle(title)
    return fig


def plot_multi_cycle_comparison(cycle_dfs: dict, metric="reservoir_temperature_K",
                                 ylabel="Temperature [K]",
                                 title="Multi-Cycle Comparison"):
    """cycle_dfs: {cycle_number: dataframe}"""
    fig, ax = plt.subplots(figsize=(9, 5))
    for cyc_num, df in cycle_dfs.items():
        ax.plot(df.elapsed_time_s / 3600, df[metric], label=f"Cycle {cyc_num}")
    ax.set_xlabel("Time within cycle [hours]"); ax.set_ylabel(ylabel)
    ax.legend(); ax.set_title(title)
    return ax
