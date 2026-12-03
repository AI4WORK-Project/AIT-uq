"""Dataset-independent tabular regressors and preprocessing pipelines.

Factories return ordinary scikit-learn estimators or pipelines. They do not
load data, choose features, split participants, fit, or calibrate intervals.
The model step is named ``model`` so existing ``model__...`` search grids and
the original MCCP regression workflows can consume the same specification.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import re
from typing import Any, Iterable

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import ParameterGrid
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DEFAULT_REGRESSION_MODELS = (
    "Random Forest", "Extra Trees", "Histogram Gradient Boosting",
    "Neural Network", "Ridge Regression", "Linear Regression", "XGBoost", "CatBoost",
)
SCALED_MODELS = frozenset({"Neural Network", "Ridge Regression", "Linear Regression"})


@dataclass(frozen=True)
class ModelSpec:
    estimator: Pipeline
    parameter_grid: dict[str, list[Any]]


_ALIASES = {
    "rf": "Random Forest", "randomforest": "Random Forest",
    "randomforestregressor": "Random Forest",
    "et": "Extra Trees", "extratrees": "Extra Trees", "extratreesregressor": "Extra Trees",
    "hgb": "Histogram Gradient Boosting", "histgradientboosting": "Histogram Gradient Boosting",
    "histgradientboostingregressor": "Histogram Gradient Boosting",
    "histogramgradientboosting": "Histogram Gradient Boosting",
    "mlp": "Neural Network", "mlpregressor": "Neural Network", "neuralnetwork": "Neural Network",
    "ridge": "Ridge Regression", "ridgeregression": "Ridge Regression",
    "linear": "Linear Regression", "linearregression": "Linear Regression",
    "xgb": "XGBoost", "xgboost": "XGBoost", "xgbregressor": "XGBoost",
    "cat": "CatBoost", "catboost": "CatBoost", "catboostregressor": "CatBoost",
    "mean": "Mean baseline", "meanbaseline": "Mean baseline", "dummy": "Mean baseline",
}


def canonical_model_name(name: str) -> str:
    key = re.sub(r"[^a-z0-9]", "", str(name).lower())
    try:
        return _ALIASES[key]
    except KeyError as error:
        raise ValueError(f"Unknown regression model {name!r}; choose from {', '.join(DEFAULT_REGRESSION_MODELS)}") from error


def tree_pipeline(model: object) -> Pipeline:
    """Median imputation is fitted only when the caller fits this pipeline."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("model", model),
    ])


def scaled_pipeline(model: object) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("model", model),
    ])


def make_estimator(name: str, parameters: dict[str, Any] | None = None, *,
                   seed: int = 42, n_jobs: int = 1):
    """Construct an estimator with library defaults and caller-supplied parameters.

    This module does not select experiment hyperparameters or search spaces.
    Runtime seed/resource controls override their entries in ``parameters``.
    Optional boosting libraries are imported only when requested.
    """
    name = canonical_model_name(name)
    supplied = deepcopy(parameters or {})
    if name in {"Random Forest", "Extra Trees"}:
        cls = RandomForestRegressor if name == "Random Forest" else ExtraTreesRegressor
        return cls(**{**supplied, "random_state": int(seed), "n_jobs": n_jobs})
    if name == "Histogram Gradient Boosting":
        return HistGradientBoostingRegressor(**{**supplied, "random_state": int(seed)})
    if name == "Neural Network":
        return MLPRegressor(**{**supplied, "random_state": int(seed)})
    if name == "Ridge Regression":
        return Ridge(**{**supplied, "random_state": int(seed)})
    if name == "Linear Regression":
        return LinearRegression(**supplied)
    if name == "Mean baseline":
        return DummyRegressor(**supplied)
    if name == "XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor(**{**supplied, "random_state": int(seed), "n_jobs": n_jobs})
    from catboost import CatBoostRegressor
    kwargs = {**supplied, "random_seed": int(seed)}
    if n_jobs != -1:
        kwargs["thread_count"] = n_jobs
    return CatBoostRegressor(**kwargs)


def make_regressor(name: str, parameters: dict[str, Any] | None = None, *,
                   seed: int = 42, n_jobs: int = 1) -> Pipeline:
    name = canonical_model_name(name)
    estimator = make_estimator(name, parameters, seed=seed, n_jobs=n_jobs)
    return scaled_pipeline(estimator) if name in SCALED_MODELS else tree_pipeline(estimator)


def parameter_grid(name: str, *, grids: dict[str, dict] | None = None,
                   pipeline: bool = True) -> dict[str, list[Any]]:
    """Copy a caller-provided model grid and optionally prefix pipeline keys."""
    name = canonical_model_name(name)
    canonical = {canonical_model_name(key): value for key, value in (grids or {}).items()}
    grid = deepcopy(canonical.get(name, {}))
    if pipeline:
        return {key if key.startswith("model__") else f"model__{key}": values
                for key, values in grid.items()}
    return {key.removeprefix("model__"): values for key, values in grid.items()}


def parameter_candidates(name: str, *, grids: dict[str, dict] | None = None) -> list[dict[str, Any]]:
    """Enumerate a supplied search grid without selecting an experiment profile."""
    return list(ParameterGrid(parameter_grid(name, grids=grids, pipeline=False)))


def get_regression_specs(*, models: Iterable[str] | None = None,
                         parameters: dict[str, dict] | None = None,
                         grids: dict[str, dict] | None = None,
                         seed: int = 42, n_jobs: int = 1) -> dict[str, ModelSpec]:
    """Build independent model specifications from caller-owned settings."""
    names = list(DEFAULT_REGRESSION_MODELS) if models is None else [canonical_model_name(name) for name in models]
    parameters = {canonical_model_name(key): value for key, value in (parameters or {}).items()}
    return {name: ModelSpec(make_regressor(name, parameters.get(name), seed=seed, n_jobs=n_jobs),
                            parameter_grid(name, grids=grids)) for name in names}
