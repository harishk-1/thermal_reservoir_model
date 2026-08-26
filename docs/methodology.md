# Mathematical & Physical Methodology (`docs/methodology.md`)

This document describes the governing physical equations and machine learning methodology implemented in the digital twin.

---

## 1. Thermal & Reservoir Physics Equations

### 1.1 Steam Mass & Energy Input
Steam volume $V_{\text{steam}}$ ($\text{m}^3$ CWE) is converted to injected steam mass:
$$m_{\text{steam}} = V_{\text{steam}} \cdot \rho_{\text{water}}$$
Total heat energy delivered into the reservoir:
$$Q_{\text{inj}} = m_{\text{steam}} \cdot \left[ h_f + x_{\text{steam}} \cdot h_{fg} \right] \cdot \eta_{\text{thermal}}$$
where $\eta_{\text{thermal}} = 0.60$ (fixed calibrated thermal efficiency).

### 1.2 Steam Saturation Temperature Derivation
Steam saturation temperature $T_{\text{sat}}(P)$ is derived from injection pressure $P_{\text{inj}}$ using the **IAPWS-IF97 Region 4 Saturation Relationship** via inverse bisection solver:
$$P_{\text{sat}}(T) \iff T_{\text{sat}}(P)$$
This avoids independent sampling of steam pressure and temperature.

### 1.3 Temperature-Dependent Heavy Oil Viscosity
Viscosity $\mu(T)$ follows the Arrhenius formulation anchored to Baghewala crude data ($13,000\,\text{cP}$ @ $50^\circ\text{C}$):
$$\mu(T) = \mu_{\text{ref}} \cdot \exp\left( C \cdot \left[ \frac{1}{T} - \frac{1}{T_{\text{ref}}} \right] \right)$$
where $C = 4850\,\text{K}$.

### 1.4 Heat Loss Modeling
Conductive heat loss to overburden and underburden formations follows Newton's Law of Cooling:
$$q_{\text{loss}} = U_{\text{physics}} \cdot A_{\text{surface}} \cdot (T_{\text{reservoir}} - T_{\text{surroundings}})$$
where $U_{\text{physics}} = 2.0\,\text{W/m}^2\text{K}$.

---

## 2. Stage B ML Residual Learning Methodology

### 2.1 Formulation
$$\hat R(t) = f(X(t)) \quad \text{where} \quad R(t) = T_{\text{observed}}(t) - T_{\text{physics}}(t)$$

### 2.2 Feature Matrix Construction
Feature vectors $X(t)$ include:
- Temporal & Cycle inputs: `cycle_number`, `time_s`, `elapsed_time_s`, phase one-hot encodings.
- Operational parameters: `steam_volume_m3`, `steam_quality`, `injection_pressure_Pa`, `steam_temperature_K`, phase durations.
- Reservoir parameters: `initial_reservoir_temperature_K`, `reservoir_pressure_initial_Pa`, `porosity`, `net_pay_m`.
- Physics outputs: `physics_temperature_K`, `physics_thermal_energy_J`, `physics_heated_radius_m`, `physics_viscosity_Pa_s`, `physics_thermal_benefit_index`.
- Derived observables: $\Delta T_{\text{physics}}$, normalized thermal state, temperature headroom.

### 2.3 Feature Leakage Exclusion
All latent generator variables (`heat_loss_factor`, `heterogeneity_factor`, `cycle_bias_temperature_K`, `measurement_noise_K`, `latent_generator_only`) are strictly excluded from input features.
