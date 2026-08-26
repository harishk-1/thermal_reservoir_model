"""
config.py
---------
Strongly-typed configuration objects for the CSS thermal physics engine.

All values are stored in SI units. Use units.py helpers to convert from
field units (bbl, psi, ft, md, degF) before constructing these objects.

Every physically-important but uncertain parameter carries a `Parameter`
wrapper documenting its provenance (source / confidence) so it is always
obvious which numbers are real Baghewala data vs. literature/analog vs.
engineering assumptions vs. calibrated values. This directly supports
Section 25/26 (parameter provenance & calibration) of the spec.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Literal

Source = Literal["field", "literature", "analog_field", "assumption", "calibrated"]
Confidence = Literal["high", "medium", "low"]


@dataclass
class Parameter:
    """Wraps a scalar value with provenance metadata."""
    value: float
    unit: str
    source: Source = "assumption"
    confidence: Confidence = "low"
    note: str = ""

    def __repr__(self):
        return f"{self.value} {self.unit} [{self.source}/{self.confidence}]"


# ---------------------------------------------------------------------------
# CSS cycle inputs (per-cycle operational parameters)
# ---------------------------------------------------------------------------
@dataclass
class CSSCycleInputs:
    steam_volume_m3: float               # cold-water-equivalent steam volume injected
    steam_injection_rate_m3_s: float     # injection rate
    injection_duration_s: float
    steam_quality: float                 # 0-1, fraction vapor at injection point
    steam_temperature_K: float           # saturation temp at injection pressure
    injection_pressure_Pa: float
    soak_duration_s: float
    production_duration_s: float
    cycle_number: int = 1
    time_since_previous_cycle_s: float = 0.0


# ---------------------------------------------------------------------------
# Reservoir static properties
# ---------------------------------------------------------------------------
@dataclass
class ReservoirInputs:
    reservoir_temperature_initial_K: float
    reservoir_pressure_initial_Pa: float
    reservoir_depth_m: float
    net_pay_m: float
    porosity: float                       # fraction 0-1
    permeability_m2: float
    water_saturation: float               # fraction 0-1
    oil_saturation: float                 # fraction 0-1 (should be ~1 - Sw - Sg)
    rock_density_kgm3: float
    rock_heat_capacity_J_kgK: float
    rock_thermal_conductivity_W_mK: float
    formation_volume_factor: float = 1.0  # Bo, reservoir bbl / stock tank bbl


# ---------------------------------------------------------------------------
# Fluid properties
# ---------------------------------------------------------------------------
@dataclass
class FluidProperties:
    oil_API: float
    oil_density_kgm3: float
    oil_specific_heat_J_kgK: float
    water_density_kgm3: float
    water_specific_heat_J_kgK: float
    latent_heat_vaporization_J_kg: float
    oil_viscosity_reference_Pa_s: float   # mu_ref at T_ref
    viscosity_ref_temperature_K: float    # T_ref
    viscosity_C_parameter: float          # Arrhenius exponent constant [K]


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
@dataclass
class GeometryInputs:
    drainage_radius_m: float
    wellbore_radius_m: float
    effective_heated_radius_initial_m: float
    reservoir_area_m2: Optional[float] = None  # derived if not given


# ---------------------------------------------------------------------------
# Model / calibration configuration
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:
    # thermal efficiency: fraction of injected energy that reaches the
    # reservoir (rest = immediate wellbore/casing/surface loss)
    eta_thermal: Parameter = field(default_factory=lambda: Parameter(
        0.55, "-", source="literature", confidence="low",
        note="Typical CSS thermal efficiency range 0.4-0.7; needs calibration."))

    # overall heat-transfer coefficient for Newton-cooling formation loss
    heat_loss_coefficient_W_m2K: Parameter = field(default_factory=lambda: Parameter(
        2.0, "W/m2/K", source="assumption", confidence="low",
        note="Lumped conduction coefficient; calibrate against soak cooling data."))

    # relative permeability (simplified scalar, no curve available)
    relative_permeability_oil: Parameter = field(default_factory=lambda: Parameter(
        0.3, "-", source="assumption", confidence="low",
        note="Placeholder scalar kro; replace with real curve when available."))

    # dynamic heated-radius growth calibration factor (multiplies sqrt(alpha*t))
    # used for the passive diffusive spreading applied during soak/production
    heated_radius_growth_factor: Parameter = field(default_factory=lambda: Parameter(
        1.0, "-", source="assumption", confidence="low"))

    # During injection, heated-zone volume is sized from an energy balance:
    # the average temperature rise across the heated footprint is assumed to
    # approach this fraction of (T_steam - T_reservoir_initial). A lower
    # fraction => energy spreads into a larger footprint at lower average
    # temperature; a higher fraction => a smaller, hotter footprint. This is
    # the primary calibratable "how far does the heat spread" parameter.
    target_average_delta_T_fraction: Parameter = field(default_factory=lambda: Parameter(
        0.35, "-", source="assumption", confidence="low",
        note="Fraction of (T_steam-T_initial) the heated footprint averages to; "
             "calibrate against observed/analog heated-zone extents."))

    dynamic_radius_mode: bool = True      # False = fixed radius from GeometryInputs
    timestep_s: float = 3600.0            # 1 hour default
    reference_temperature_K: float = 288.15  # 15 degC, for sensible-heat baseline

    # pressure model reduced-order coefficients
    pressure_decline_coefficient: Parameter = field(default_factory=lambda: Parameter(
        1.0e-9, "1/(Pa*s)", source="assumption", confidence="low",
        note="Lumped compressibility-driven decline rate; calibrate vs SRP/dynacard data."))
    pressure_relaxation_rate: Parameter = field(default_factory=lambda: Parameter(
        1.0e-6, "1/s", source="assumption", confidence="low",
        note="Rate at which pressure relaxes toward initial P during soak."))
    pressure_injection_boost_fraction: Parameter = field(default_factory=lambda: Parameter(
        0.15, "-", source="assumption", confidence="low",
        note="Fractional pressure increase near-wellbore during injection."))
    produced_fluid_enthalpy_fraction: Parameter = field(default_factory=lambda: Parameter(
        0.0, "-", source="assumption", confidence="low",
        note="Fraction of heat loss used as proxy for produced-fluid enthalpy removal. "
             "Default 0.0 (disabled for physics verification)."))
    pressure_floor_fraction: Parameter = field(default_factory=lambda: Parameter(
        0.3, "-", source="assumption", confidence="low",
        note="Production bottomhole pressure floor as fraction of P_initial."))


@dataclass
class EngineConfig:
    reservoir: ReservoirInputs
    fluid: FluidProperties
    geometry: GeometryInputs
    model: ModelConfig = field(default_factory=ModelConfig)
