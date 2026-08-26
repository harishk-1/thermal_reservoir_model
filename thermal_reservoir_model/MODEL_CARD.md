# Physics Engine v1 — Model Card

## Purpose
Reduced-order, physically interpretable thermal-reservoir physics engine
for the CSS phase of a heavy-oil well-to-surface digital twin (Baghewala
field, Jodhpur Sandstone). Simulates the injection → soak → production
thermal lifecycle and carries reservoir thermal state between CSS cycles.
Serves as the physics layer beneath the team's ML/surrogate models and the
Joint Optimization Model — it is the *Thermal/Reservoir Model* (model 1 of
5) in the team's Physics+AI Digital Twin architecture.

## Governing physics
- Steam thermal energy: sensible + latent heat, scaled by steam quality and
  a configurable thermal efficiency (`eta_thermal`).
- Reservoir thermal balance: lumped bulk volumetric heat capacity
  (rock + saturation-weighted pore fluids) over a cylindrical heated
  control volume.
- Heated-zone growth: energy-balance-sized during injection (footprint
  grows to hold average ΔT near a calibratable target fraction of the
  steam-to-baseline temperature difference, hard-capped at steam
  temperature), diffusion-driven passive spreading during soak, frozen
  during production.
- Formation heat loss: Newton-cooling lumped conduction
  (`Q_loss = U·A·ΔT·Δt`), continuous through all three phases.
- Oil viscosity: Arrhenius temperature dependence, replaceable correlation.
- Oil mobility: `k_abs·k_ro/μ_o` with a simplified scalar `k_ro`.
- Pressure: isolated, explicitly reduced-order lumped-parameter response
  (injection boost / soak relaxation / production decline).
- Thermal Benefit Index and Production Potential Index: bounded,
  interpretable, dimensionless outputs for downstream models — not oil
  rates.

## Inputs
`CSSCycleInputs` (steam volume, rate, duration, quality, temperature,
pressure, soak/production duration, cycle number), `ReservoirInputs`,
`FluidProperties`, `GeometryInputs`, `ModelConfig` (calibration
parameters). See `config.py` for full field lists and units (all SI
internally; `units.py` converts from bbl/psi/ft/md/°F).

## Outputs
Per-timestep: `reservoir_temperature_K`, `heated_radius_m`,
`thermal_energy_J`, `heat_loss_cumulative_J`, `oil_viscosity_Pa_s`,
`oil_mobility`, `reservoir_pressure_Pa`, `production_potential_index`,
`thermal_benefit_index`, `phase`. Per-cycle summary statistics
(`CycleResult.summary`). Persistent `ThermalState` for hand-off to the next
cycle / downstream models.

## Assumptions
Lumped single-node control volume (no internal spatial gradient);
cylindrical radial symmetry with uniform net pay; Sw+So≈1 (negligible free
gas); simplified scalar relative permeability (no real curve available for
Baghewala); pressure model decoupled from thermal physics; produced-fluid
enthalpy removal during production is a configurable fractional assumption,
not a solved multiphase energy balance.

## Calibration parameters (require literature/analog data now, Baghewala
data later)
`eta_thermal`, `heat_loss_coefficient_W_m2K`, `relative_permeability_oil`,
`heated_radius_growth_factor`, `target_average_delta_T_fraction`,
`pressure_decline_coefficient`, `pressure_relaxation_rate`,
`pressure_injection_boost_fraction`, viscosity `μ_ref`/`C` (from lab PVT
once available). Each is wrapped in a `Parameter` object recording source
and confidence.

## Validation tests (all passing, `run_tests.py` / `pytest tests/`)
- **A** — zero steam volume produces no heating.
- **B** — higher steam volume increases injected energy and peak temperature.
- **C** — higher rock thermal conductivity increases cumulative heat loss.
- **D** — longer soak duration produces more cooling by end of soak.
- **E** — viscosity strictly decreases with increasing temperature.
- **F** — multi-cycle thermal state carries over (cycle 2 starts warmer than
  baseline; running cycle 2 after cycle 1 differs measurably from running it
  in isolation).
- **G** — energy conservation: effective injected energy ≈ stored energy +
  cumulative heat loss, within 2% numerical tolerance.
- Additional: all physical bounds (T>0, μ>0, mobility≥0, energy≥0, radius≥
  wellbore radius, TBI∈[0,1], T≤steam temperature) hold across a 3-cycle
  simulation; invalid inputs (bad steam quality, porosity, negative
  durations) raise `ValueError` rather than being silently corrected.

## Known limitations
No spatial resolution within the heated zone; no compositional/asphaltene
effects; no geomechanics/subsidence; no real relative-permeability curve;
pressure model is qualitative/bounded, not quantitative; production-phase
footprint is held fixed (documented simplification); cannot predict
absolute oil rates, only an interpretable production-potential index.

## Next improvements
Replace scalar `k_ro` with a fitted Corey/LET curve once lab or analog data
exists; calibrate all `Parameter` values against Baghewala or nearby
heavy-oil analog field time-series as they become available; couple the
pressure model to a real material-balance or numerical-flow model; extend
the produced-fluid enthalpy term to a solved energy balance once SRP/dynacard
production-rate data is integrated (this is exactly the hand-off point to
the Production Prediction Model and Joint Optimization Model).
