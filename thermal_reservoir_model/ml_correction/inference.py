"""
inference.py
------------
Inference interface for the Stage B ML Physics-Correction Model.

Usage:
    from thermal_reservoir_model.ml_correction.inference import ThermalEngineMLCorrector
    corrector = ThermalEngineMLCorrector.load()
    corrected_df = corrector.predict_dataframe(df)
"""
from __future__ import annotations

import os
import sys
from typing import Optional
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) # thermal_reservoir_model/ml_correction
TRM_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..")) # thermal_reservoir_model
SRC_DIR = os.path.join(TRM_DIR, "src")

for p in [SRC_DIR, TRM_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from ml_correction.features import (
    FINAL_FEATURE_COLUMNS,
    TARGET_RELATIVE,
    add_derived_features,
    check_no_leakage,
    get_feature_matrix,
    reconstruct_absolute_from_relative,
)
from ml_correction.models import BaseResidualModel, load_model
from ml_correction.evaluate import apply_physical_constraints

DEFAULT_MODEL_PATH = os.path.join(
    SCRIPT_DIR, "models", "best_ml_correction_model.pkl"
)


class ThermalEngineMLCorrector:
    """Inference class for Stage B temperature residual correction."""

    def __init__(self, model: BaseResidualModel):
        self.model = model

    @classmethod
    def load(cls, model_path: Optional[str] = None) -> ThermalEngineMLCorrector:
        path = model_path or DEFAULT_MODEL_PATH
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model checkpoint not found at: {path}")
        model = load_model(path)
        return cls(model)

    def predict_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply ML correction to a dataframe containing observable inputs and Stage A physics output.

        Returns copy of df with columns added:
            - predicted_temperature_residual_K
            - raw_ml_prediction_K
            - corrected_temperature_K
            - constraint_applied
        """
        df_proc = add_derived_features(df)
        X = get_feature_matrix(df_proc)
        check_no_leakage(X)

        raw_pred = self.model.predict(X)

        if getattr(self.model, "target", "") == TARGET_RELATIVE:
            res_pred = reconstruct_absolute_from_relative(
                raw_pred,
                df_proc["physics_temperature_K"].values,
                df_proc["initial_reservoir_temperature_K"].values,
            )
        else:
            res_pred = raw_pred

        T_phys = df_proc["physics_temperature_K"].values
        T_init = df_proc["initial_reservoir_temperature_K"].values
        T_steam = df_proc["steam_temperature_K"].values

        T_raw, T_constrained, constraint_applied = apply_physical_constraints(
            T_phys, T_init, T_steam, res_pred
        )

        res = df.copy()
        res["predicted_temperature_residual_K"] = res_pred
        res["raw_ml_prediction_K"] = T_raw
        res["corrected_temperature_K"] = T_constrained
        res["constraint_applied"] = constraint_applied

        return res
