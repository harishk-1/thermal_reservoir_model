"""
adapter.py
----------
Thermal/Reservoir Model Adapter.

Provides a clean, unified interface for executing the calibrated
CSS Thermal/Reservoir Model without modifying the baseline physics engine.

Conceptual Architecture:
    Calibrated CSSPhysicsEngine (engine.py - UNTOUCHED)
            |
            v
    ThermalReservoirModelAdapter (adapter.py)
            |
            v
    Colab Notebook / Digital Twin Pipeline / Future ML Hybrid Layer
"""
from __future__ import annotations
from dataclasses import asdict
from typing import Dict, List, Optional, Any, Tuple
import pandas as pd
import numpy as np

from .engine import CSSPhysicsEngine, CycleResult
from .config import EngineConfig, CSSCycleInputs
from .calibration_engine import build_baghewala_calibrated_config, build_baghewala_calibrated_cycle
from .state import ThermalState
from .units import c_to_k, psi_to_pa, pa_to_psi, k_to_c


class ThermalReservoirModelAdapter:
    """
    Public entry point for the Baghewala CSS Thermal/Reservoir Model.
    
    Wraps the calibrated CSSPhysicsEngine baseline to provide:
    - Default calibrated configuration loading (Baghewala Tier 1 anchors)
    - Single and multi-cycle CSS simulation execution
    - Structured, serializable dict input/output interfaces for API/JSON handoffs
    - ML hybrid plug-in interface readiness
    """
    def __init__(self, config: Optional[EngineConfig] = None):
        """Initialize the model adapter with a calibrated or custom EngineConfig."""
        if config is None:
            self.config = build_baghewala_calibrated_config()
        else:
            self.config = config
        self.engine = CSSPhysicsEngine(self.config)

    def run(self, cycle: Optional[CSSCycleInputs] = None,
            starting_state: Optional[ThermalState] = None) -> CycleResult:
        """
        Run a single CSS cycle simulation using the calibrated physics engine.
        If no cycle inputs are provided, defaults to Baghewala Tier 1 cycle 1.
        """
        if cycle is None:
            cycle = build_baghewala_calibrated_cycle(cycle_number=1)
        return self.engine.simulate_cycle(cycle, starting_state=starting_state)

    def run_cycles(self, cycles: Optional[List[CSSCycleInputs]] = None) -> List[CycleResult]:
        """
        Run a multi-cycle CSS simulation with sequential thermal state carryover.
        If no cycles are provided, defaults to 3 Baghewala Tier 1 cycles.
        """
        if cycles is None:
            cycles = [build_baghewala_calibrated_cycle(i) for i in range(1, 4)]
        return self.engine.simulate_cycles(cycles)

    def predict(self, input_dict: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Serializable input/output interface. Accepts dict or keyword arguments,
        executes the calibrated physics model, and returns a structured output dict.
        """
        if input_dict is None:
            cycle = build_baghewala_calibrated_cycle(cycle_number=1)
        else:
            cycle = _dict_to_cycle_inputs(input_dict)
        
        result = self.run(cycle)
        return _cycle_result_to_dict(result)


def _dict_to_cycle_inputs(d: Dict[str, Any]) -> CSSCycleInputs:
    """Convert input dictionary to CSSCycleInputs dataclass."""
    default_cycle = build_baghewala_calibrated_cycle(cycle_number=d.get("cycle_number", 1))
    return CSSCycleInputs(
        steam_volume_m3=float(d.get("steam_volume_m3", default_cycle.steam_volume_m3)),
        steam_injection_rate_m3_s=float(d.get("steam_injection_rate_m3_s", default_cycle.steam_injection_rate_m3_s)),
        injection_duration_s=float(d.get("injection_duration_s", default_cycle.injection_duration_s)),
        steam_quality=float(d.get("steam_quality", default_cycle.steam_quality)),
        steam_temperature_K=float(d.get("steam_temperature_K", default_cycle.steam_temperature_K)),
        injection_pressure_Pa=float(d.get("injection_pressure_Pa", default_cycle.injection_pressure_Pa)),
        soak_duration_s=float(d.get("soak_duration_s", default_cycle.soak_duration_s)),
        production_duration_s=float(d.get("production_duration_s", default_cycle.production_duration_s)),
        cycle_number=int(d.get("cycle_number", default_cycle.cycle_number)),
        time_since_previous_cycle_s=float(d.get("time_since_previous_cycle_s", default_cycle.time_since_previous_cycle_s)),
    )


def _cycle_result_to_dict(result: CycleResult) -> Dict[str, Any]:
    """Convert CycleResult to a serializable Python dictionary."""
    summary_clean = {}
    for k, v in result.summary.items():
        if isinstance(v, (np.floating, float)):
            summary_clean[k] = float(v)
        elif isinstance(v, (np.integer, int)):
            summary_clean[k] = int(v)
        else:
            summary_clean[k] = v

    final_state_dict = asdict(result.final_state)
    for k, v in final_state_dict.items():
        if isinstance(v, (np.floating, float)):
            final_state_dict[k] = float(v)

    return {
        "cycle_number": int(result.cycle_number),
        "summary": summary_clean,
        "final_state": final_state_dict,
        "timeseries_records_count": len(result.timeseries),
    }


def compute_benchmark_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Computes generic regression benchmark metrics:
    - MAE: Mean Absolute Error
    - RMSE: Root Mean Squared Error
    - R²: Coefficient of Determination
    - MAPE: Mean Absolute Percentage Error (%)
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    ss_res = np.sum((y_true - y_pred) ** 2)
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 1.0

    mask = np.abs(y_true) > 1e-8
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0) if np.any(mask) else 0.0

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "MAPE_percent": mape,
    }
