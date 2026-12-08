"""Tree model builders (Random Forest, XGBoost). The networks live in nn.py."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

TREE_MODELS = ("rf", "xgb")


def build_tree(name: str, params: dict, seed: int = 0, n_jobs: int = -1):
    if name == "rf":
        return RandomForestRegressor(**params, bootstrap=True, n_jobs=n_jobs, random_state=seed)
    if name == "xgb":
        return XGBRegressor(**params, tree_method="hist", objective="reg:squarederror",
                            n_jobs=n_jobs, random_state=seed)
    raise ValueError(f"unknown tree model {name!r}")


def fit_tree(name: str, params: dict, X: np.ndarray, y: np.ndarray, seed: int = 0, n_jobs: int = -1):
    model = build_tree(name, params, seed, n_jobs)
    model.fit(X, y)
    return model
