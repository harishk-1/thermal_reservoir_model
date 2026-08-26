"""
models.py
---------
Model definitions for Stage B CSS thermal ML residual-correction.

Architecture:
    T_corrected = T_physics + ML_predicted_residual

All models predict residuals. The physics engine is authoritative.

Baselines:
    Model 0 — Physics only (zero residual)
    Model 1 — Global mean residual
    Model 2 — Ridge regression

Candidates:
    Model 3 — XGBoost gradient-boosted regression
    Model 4 — HistGradientBoostingRegressor (sklearn, no missing-value issue)
"""
from __future__ import annotations

import json
import os
import pickle
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
import xgboost as xgb

from .features import (
    FINAL_FEATURE_COLUMNS,
    FORBIDDEN_COLUMNS,
    TARGET_ABSOLUTE,
    TARGET_RELATIVE,
    check_no_leakage,
    get_feature_matrix,
    add_derived_features,
    reconstruct_absolute_from_relative,
)


@dataclass
class ModelConfig:
    """Hyperparameters and settings for one model training run."""
    model_type:      str
    target:          str           # TARGET_ABSOLUTE or TARGET_RELATIVE
    feature_list:    List[str]
    seed:            int
    hyperparams:     Dict[str, Any] = field(default_factory=dict)
    preprocessing:   str = "standard_scaler"   # "none" | "standard_scaler"
    ridge_alpha:     float = 1.0
    # XGBoost defaults
    xgb_n_estimators: int = 300
    xgb_max_depth:    int = 4
    xgb_learning_rate: float = 0.05
    xgb_subsample:    float = 0.8
    xgb_colsample:    float = 0.8
    xgb_min_child_w:  float = 3.0
    xgb_reg_lambda:   float = 1.0
    # HistGB defaults
    hgb_max_iter:     int = 300
    hgb_max_depth:    int = 4
    hgb_learning_rate: float = 0.05
    hgb_min_samples:  int = 5
    hgb_l2:           float = 1.0


class BaseResidualModel:
    """Interface for all correction models."""
    name: str = "base"
    target: str = TARGET_ABSOLUTE

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> None:
        raise NotImplementedError

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def get_config(self) -> Dict:
        return {"model_type": self.name, "target": self.target}


# ---------------------------------------------------------------------------
# Model 0 — Physics only baseline
# ---------------------------------------------------------------------------
class PhysicsOnlyModel(BaseResidualModel):
    """Predict zero residual → T_corrected = T_physics."""
    name = "physics_only"

    def __init__(self, target: str = TARGET_ABSOLUTE):
        self.target = target

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> None:
        self._n_train = len(y)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(X))

    def get_config(self) -> Dict:
        return {"model_type": self.name, "target": self.target,
                "description": "Zero residual — T_corrected = T_physics"}


# ---------------------------------------------------------------------------
# Model 1 — Global mean residual
# ---------------------------------------------------------------------------
class MeanResidualModel(BaseResidualModel):
    """Predict the training-set global mean residual."""
    name = "mean_residual"

    def __init__(self, target: str = TARGET_ABSOLUTE):
        self.target = target
        self.mean_residual: float = 0.0

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> None:
        self.mean_residual = float(np.mean(y))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.mean_residual)

    def get_config(self) -> Dict:
        return {"model_type": self.name, "target": self.target,
                "mean_residual": self.mean_residual}


# ---------------------------------------------------------------------------
# Model 2 — Ridge regression
# ---------------------------------------------------------------------------
class RidgeResidualModel(BaseResidualModel):
    """Ridge regression with StandardScaler preprocessing."""
    name = "ridge"

    def __init__(self, alpha: float = 1.0, seed: int = 42,
                 target: str = TARGET_ABSOLUTE):
        self.target = target
        self.alpha = alpha
        self.scaler = StandardScaler()
        self.model = Ridge(alpha=alpha, random_state=seed)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> None:
        check_no_leakage(X)
        X_scaled = self.scaler.fit_transform(X.fillna(0))
        self.model.fit(X_scaled, y)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        check_no_leakage(X)
        X_scaled = self.scaler.transform(X.fillna(0))
        return self.model.predict(X_scaled)

    def get_config(self) -> Dict:
        return {"model_type": self.name, "target": self.target,
                "alpha": self.alpha}


# ---------------------------------------------------------------------------
# Model 3 — XGBoost
# ---------------------------------------------------------------------------
class XGBoostResidualModel(BaseResidualModel):
    """XGBoost gradient-boosted tree regression."""
    name = "xgboost"

    def __init__(self, cfg: Optional[ModelConfig] = None,
                 seed: int = 42, target: str = TARGET_ABSOLUTE):
        self.target = target
        self.seed = seed
        if cfg is not None:
            self.n_estimators = cfg.xgb_n_estimators
            self.max_depth    = cfg.xgb_max_depth
            self.lr           = cfg.xgb_learning_rate
            self.subsample    = cfg.xgb_subsample
            self.colsample    = cfg.xgb_colsample
            self.min_child_w  = cfg.xgb_min_child_w
            self.reg_lambda   = cfg.xgb_reg_lambda
        else:
            self.n_estimators = 300
            self.max_depth    = 4
            self.lr           = 0.05
            self.subsample    = 0.8
            self.colsample    = 0.8
            self.min_child_w  = 3.0
            self.reg_lambda   = 1.0

        self.model = xgb.XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.lr,
            subsample=self.subsample,
            colsample_bytree=self.colsample,
            min_child_weight=self.min_child_w,
            reg_lambda=self.reg_lambda,
            tree_method="hist",
            random_state=seed,
            n_jobs=-1,
            verbosity=0,
        )
        self.feature_names_: Optional[List[str]] = None

    def fit(self, X: pd.DataFrame, y: np.ndarray,
            X_val: Optional[pd.DataFrame] = None,
            y_val: Optional[np.ndarray] = None) -> None:
        check_no_leakage(X)
        self.feature_names_ = list(X.columns)

        eval_set = None
        if X_val is not None and y_val is not None:
            eval_set = [(X_val, y_val)]

        self.model.fit(
            X, y,
            eval_set=eval_set,
            verbose=False,
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        check_no_leakage(X)
        return self.model.predict(X)

    def get_feature_importance(self, importance_type: str = "gain") -> pd.Series:
        if self.feature_names_ is None:
            raise RuntimeError("Model not fitted yet")
        scores = self.model.get_booster().get_score(importance_type=importance_type)
        return pd.Series(scores, name="importance").reindex(
            self.feature_names_, fill_value=0.0).sort_values(ascending=False)

    def get_config(self) -> Dict:
        return {
            "model_type": self.name,
            "target": self.target,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.lr,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample,
            "min_child_weight": self.min_child_w,
            "reg_lambda": self.reg_lambda,
            "seed": self.seed,
        }


# ---------------------------------------------------------------------------
# Model 4 — HistGradientBoostingRegressor (sklearn, handles NaN)
# ---------------------------------------------------------------------------
class HistGBResidualModel(BaseResidualModel):
    """sklearn HistGradientBoostingRegressor — handles NaN natively."""
    name = "hist_gb"

    def __init__(self, cfg: Optional[ModelConfig] = None,
                 seed: int = 42, target: str = TARGET_ABSOLUTE):
        self.target = target
        self.seed = seed
        if cfg is not None:
            max_iter    = cfg.hgb_max_iter
            max_depth   = cfg.hgb_max_depth
            lr          = cfg.hgb_learning_rate
            min_samples = cfg.hgb_min_samples
            l2          = cfg.hgb_l2
        else:
            max_iter    = 300
            max_depth   = 4
            lr          = 0.05
            min_samples = 5
            l2          = 1.0

        self.model = HistGradientBoostingRegressor(
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=lr,
            min_samples_leaf=min_samples,
            l2_regularization=l2,
            random_state=seed,
            verbose=0,
        )
        self.max_iter    = max_iter
        self.max_depth   = max_depth
        self.lr          = lr
        self.min_samples = min_samples
        self.l2          = l2
        self.feature_names_: Optional[List[str]] = None

    def fit(self, X: pd.DataFrame, y: np.ndarray,
            X_val: Optional[pd.DataFrame] = None,
            y_val: Optional[np.ndarray] = None) -> None:
        check_no_leakage(X)
        self.feature_names_ = list(X.columns)
        self.model.fit(X, y)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        check_no_leakage(X)
        return self.model.predict(X)

    def get_config(self) -> Dict:
        return {
            "model_type": self.name,
            "target": self.target,
            "max_iter": self.max_iter,
            "max_depth": self.max_depth,
            "learning_rate": self.lr,
            "min_samples_leaf": self.min_samples,
            "l2_regularization": self.l2,
            "seed": self.seed,
        }


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------
def make_model(model_type: str, target: str = TARGET_ABSOLUTE,
               seed: int = 42, cfg: Optional[ModelConfig] = None) -> BaseResidualModel:
    """Instantiate a model by type string."""
    m = model_type.lower()
    if m == "physics_only":
        return PhysicsOnlyModel(target=target)
    if m == "mean_residual":
        return MeanResidualModel(target=target)
    if m == "ridge":
        alpha = cfg.ridge_alpha if cfg else 1.0
        return RidgeResidualModel(alpha=alpha, seed=seed, target=target)
    if m in ("xgboost", "xgb"):
        return XGBoostResidualModel(cfg=cfg, seed=seed, target=target)
    if m in ("hist_gb", "histgb", "hgb"):
        return HistGBResidualModel(cfg=cfg, seed=seed, target=target)
    raise ValueError(f"Unknown model_type: {model_type!r}")


# ---------------------------------------------------------------------------
# Model persistence
# ---------------------------------------------------------------------------
def save_model(model: BaseResidualModel, path: str) -> None:
    """Save model as pickle + JSON config sidecar."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(model, fh)
    cfg_path = path.replace(".pkl", "_config.json")
    with open(cfg_path, "w", encoding="utf-8") as fh:
        json.dump(model.get_config(), fh, indent=2)


def load_model(path: str) -> BaseResidualModel:
    """Load a pickled model."""
    with open(path, "rb") as fh:
        return pickle.load(fh)
