# Level 2 Physics Verification Report
## CSS Thermal Engine — Physics Verification Suite

---

### Executive Summary

Level 2 physics verification was conducted on the CSS thermal physics engine across four controlled experimental sweeps:
1. **Experiment A — Steam Volume Sweep** (100, 200, 300 m³ CWE)
2. **Experiment B — Heat-Loss Coefficient Sweep** (0.5, 2.5, 10.0 W/m²K)
3. **Experiment C — Soak Duration Sweep** (0, 2, 5, 10 days)
4. **Experiment D — Temperature vs. Viscosity Sweep** (20 °C to 200 °C)

**Overall Audit Result:** All 4 experiments **Fully Agree** with governing physical principles and expected directional relationships. No physical violations, unexpected energy creation, or non-monotonic anomalies were observed.

---

### 1. Existing Test Suite Mapping

Prior to running Level 2 sweeps, the pre-existing unit test suite (`tests/`) was audited to map existing unit tests to the corresponding physics verification domains:

| Verification Domain | Corresponding Existing Unit Test(s) | Function / File | Scope & Limitations |
|---|---|---|---|
| **Steam Volume Sensitivity** | `test_b_higher_steam_volume_increases_peak_temperature` | `tests/test_energy.py` | Binary comparison (200 vs 800 m³). Proves directionality, but does not provide multi-point parameter sweeps or trajectory recordings. |
| **Heat-Loss Sensitivity** | `test_c_higher_conductivity_increases_heat_loss` | `tests/test_temperature.py` | Binary comparison of rock thermal conductivity (1.0 vs 4.0 W/mK). Validates heat loss increase, but does not isolate overall heat transfer coefficient $U$. |
| **Soak-Duration Sensitivity** | `test_d_longer_soak_more_cooling` | `tests/test_temperature.py` | Binary comparison (1 vs 10 days). Validates end-of-soak cooling direction, but does not verify zero energy input during soak across multiple durations. |
| **Temperature-Viscosity Relationship** | `test_e_viscosity_decreases_with_temperature`, `test_viscosity_positive_and_finite` | `tests/test_viscosity.py` | Checks monotonic decrease across 7 discrete temperatures. Does not record full high-resolution PVT curve. |

*Conclusion:* Existing unit tests verify basic directional logic, but Level 2 controlled parameter sweeps in `experiments/` are necessary for full physics verification.

---

### 2. Experiment A: Steam Volume Sweep

#### Exact Input Parameters
* **Swept Variable:** `steam_volume_m3` $\in \{100.0, 200.0, 300.0\}$ m³
* **Fixed Parameters:** Injection duration = 5 days (432,000 s), Steam quality = 0.7, Steam saturation temp = 220 °C (493.15 K), Soak duration = 3 days, Production duration = 30 days, $U = 2.5$ W/m²K, $\eta_{thermal} = 0.55$.

#### Expected Physical Relationship
Increasing steam volume increases total injected enthalpy linearly ($Q_{inj} \propto V_{steam}$). This larger energy input should expand the heated zone footprint ($r_{heated}$) and increase peak/retained reservoir temperatures, while also increasing cumulative formation heat loss due to a larger heated surface area and elevated $\Delta T$.

#### Recorded Numerical Results
| $V_{steam}$ (m³) | Injected Energy (GJ) | Peak Temp (°C) | End Inj Temp (°C) | End Soak Temp (°C) | End Prod Temp (°C) | Cumulative Heat Loss (GJ) | Remaining Energy (GJ) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **100.0** | 117.01 | 107.41 | 107.41 | 98.02 | 56.42 | 101.43 | 15.58 |
| **200.0** | 234.02 | 107.44 | 107.44 | 99.78 | 60.62 | 187.65 | 46.37 |
| **300.0** | 351.03 | 107.45 | 107.45 | 100.56 | 62.98 | 268.26 | 82.77 |

#### Physical Evaluation & Observation
* **Injected Energy:** Scales perfectly linearly with steam volume ($117.01 \rightarrow 234.02 \rightarrow 351.03$ GJ).
* **Peak Temperature Behavior:** Peak temperature saturates near ~107.45 °C (380.60 K). This is physically correct for the dynamic radius model (`radius_for_target_energy`): additional steam energy expands the heated control volume $V_{bulk}$ rather than creating an unphysical localized temperature spike.
* **Thermal Retention & Heat Loss:** End-of-soak and end-of-production temperatures increase monotonically with steam volume. Cumulative heat loss increases from 101.43 GJ to 268.26 GJ due to the larger heated surface area $A_{surf} \propto r^2$.
* **Status:** **FULLY AGREES** with physical expectations.

---

### 3. Experiment B: Heat-Loss Coefficient Sweep

#### Exact Input Parameters
* **Swept Variable:** Overall overall heat-transfer coefficient $U \in \{0.5, 2.5, 10.0\}$ W/(m² K)
* **Fixed Parameters:** Steam volume = 300 m³, Injection duration = 5 days, Soak duration = 3 days, Production duration = 30 days.

#### Expected Physical Relationship
Higher heat loss coefficient $U$ increases Newton cooling rate ($Q_{loss} = U \cdot A \cdot \Delta T \cdot \Delta t$). This should accelerate thermal decline during all phases, resulting in lower soak-end and production-end temperatures, higher cumulative heat loss, and reduced remaining thermal energy.

#### Recorded Numerical Results
| $U$ (W/m²K) | Peak Temp (°C) | End Soak Temp (°C) | End Prod Temp (°C) | Cumulative Heat Loss (GJ) | Remaining Energy (GJ) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **0.5 (Low)** | 107.53 | 106.12 | 93.68 | 86.46 | 264.57 |
| **2.5 (Medium)** | 107.45 | 100.56 | 62.98 | 268.26 | 82.77 |
| **10.0 (High)** | 107.11 | 82.35 | 47.18 | 350.38 | 0.65 |

#### Physical Evaluation & Observation
* **Cooling Acceleration:** As $U$ increases from 0.5 to 10.0 W/m²K, the end-of-production temperature drops from 93.68 °C down to 47.18 °C (returning virtually to the initial reservoir baseline of 47.0 °C).
* **Energy Depletion:** Stored thermal energy remaining at the end of production drops from 264.57 GJ (75.4% retained) at $U=0.5$ down to 0.65 GJ (0.18% retained) at $U=10.0$.
* **Status:** **FULLY AGREES** with physical expectations.

---

### 4. Experiment C: Soak Duration Sweep

#### Exact Input Parameters
* **Swept Variable:** Soak duration $t_{soak} \in \{0.0, 2.0, 5.0, 10.0\}$ days
* **Fixed Parameters:** Steam volume = 300 m³, Injection duration = 5 days, Production duration = 30 days, $U = 2.5$ W/m²K.

#### Expected Physical Relationship
During soak, no steam energy is added ($Q_{injected} = 0$). Thermal energy stored in the reservoir must dissipate monotonically via formation heat loss. Longer soak durations allow more time for passive heat loss and diffusive spreading, resulting in lower temperatures at the end of soak and end of production.

#### Recorded Numerical Results
| Soak Duration (days) | Peak Temp (°C) | End Soak Temp (°C) | End Prod Temp (°C) | Energy Added in Soak (J) | Cumulative Heat Loss (GJ) | Remaining Energy (GJ) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **0.0** | 107.45 | 107.45 | 65.03 | 0.0 | 257.62 | 93.41 |
| **2.0** | 107.45 | 102.77 | 63.64 | 0.0 | 264.85 | 86.18 |
| **5.0** | 107.45 | 96.41 | 61.74 | 0.0 | 274.67 | 76.36 |
| **10.0** | 107.45 | 87.39 | 59.05 | 0.0 | 288.61 | 62.42 |

#### Physical Evaluation & Observation
* **Strict Energy Conservation:** Confirmed $Q_{added,soak} = 0.0$ J across all runs. No artificial energy creation occurs during passive soak.
* **Monotonic Cooling:** End-of-soak temperature decays from 107.45 °C (0-day soak) to 87.39 °C (10-day soak).
* **Cumulative Heat Loss:** Increases smoothly from 257.62 GJ to 288.61 GJ as soak duration increases.
* **Status:** **FULLY AGREES** with physical expectations.

---

### 5. Experiment D: Temperature vs. Viscosity Sweep

#### Exact Input Parameters
* **Swept Variable:** Temperature $T \in [20.0, 200.0]$ °C in 10.0 °C increments.
* **Fluid Parameters:** Reference viscosity $\mu_{ref} = 2.0$ Pa·s (2000 cP) at $T_{ref} = 47.0$ °C, $C = 4200.0$ K.

#### Expected Physical Relationship
Arrhenius model $\mu(T) = \mu_{ref} \exp\left[C\left(\frac{1}{T} - \frac{1}{T_{ref}}\right)\right]$ must exhibit a strictly monotonic decrease in viscosity as temperature increases.

#### Recorded Numerical Results (Sample)
| Temperature (°C) | Temperature (K) | Viscosity (Pa·s) | Viscosity (cP) | $\Delta \mu / \Delta T$ Sign |
|:---:|:---:|:---:|:---:|:---:|
| **20.0** | 293.15 | 6.6955 | 6695.5 | — |
| **47.0 (Reservoir)** | 320.15 | 2.0000 | 2000.0 | Negative |
| **70.0** | 343.15 | 0.8301 | 830.1 | Negative |
| **100.0** | 373.15 | 0.3103 | 310.3 | Negative |
| **150.0** | 423.15 | 0.0821 | 82.1 | Negative |
| **200.0 (Steam)** | 473.15 | 0.0288 | 28.8 | Negative |

#### Physical Evaluation & Observation
* **Strict Monotonicity:** Viscosity decreases monotonically across all 19 evaluation steps from 20 °C to 200 °C.
* **Heavy-Oil Reduction Ratio:** Heating Baghewala crude from 47 °C reservoir temperature to ~200 °C steam temperature reduces oil viscosity by **69.6×** (from 2000 cP to 28.8 cP), capturing the primary physical mechanism of Cyclic Steam Stimulation.
* **Status:** **FULLY AGREES** with physical expectations.

---

### 6. Artifact Verification Summary

All required artifacts have been generated in `c:\Users\Harish\SIH\thermal_engine\experiments\`:
* **Consolidated Data File:** `experiment_results.csv`
* **Individual Experiment CSVs:** `exp_a_results.csv`, `exp_b_results.csv`, `exp_c_results.csv`, `exp_d_results.csv`
* **Plot Files (PNG & SVG):**
  * `exp_a_steam_volume_temperature.png` / `.svg`
  * `exp_b_heat_loss_temperature.png` / `.svg`
  * `exp_c_soak_duration.png` / `exp_c_soak_duration_temp.svg` / `exp_c_soak_duration_energy.svg`
  * `exp_d_viscosity_temperature.png` / `.svg`
