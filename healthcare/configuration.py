"""Load HYGEIA experiment settings separately from reusable model methods."""

from copy import deepcopy
from importlib.resources import files
from pathlib import Path

import yaml

from mccp_lib.models import regression


DATASET_CONFIGS = {
    "healthcare": "hygeia_healthcare.yaml",
    "education": "hygeia_education.yaml",
}


def merge_configuration(base, overrides):
    """Return an independent recursive merge; sequences are replaced whole."""
    result = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_configuration(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _mapping(resource):
    value = yaml.safe_load(resource.read_text())
    if not isinstance(value, dict):
        raise ValueError("Config must contain an object of workflow options")
    return value


def read_configuration(path=None, dataset="healthcare"):
    """Read one dataset YAML or merge a small YAML/JSON override into its base.

    Complete configurations replace all sections, so removing an example model
    default can deliberately restore the estimator's own default. Partial files
    inherit the selected dataset's bundled settings.
    """
    supplied = {} if path is None else _mapping(Path(path))
    dataset = supplied.get("dataset", dataset)
    if dataset not in DATASET_CONFIGS:
        raise ValueError(f"Choose a HYGEIA dataset: {', '.join(DATASET_CONFIGS)}")
    required = {"defaults", "model_defaults", "model_groups", "selection_seeds", "search_spaces"}
    if required <= supplied.keys():
        result = supplied
    else:
        resource = files("configs").joinpath(DATASET_CONFIGS[dataset])
        result = merge_configuration(_mapping(resource), supplied)
    if "presets" in result or "tasks" in result:
        raise ValueError("Use one HYGEIA dataset configuration per file")
    if result.get("target") != "stress_index":
        raise ValueError("HYGEIA models predict stress_index")
    return result


CONFIGURATION = read_configuration()
AUTHORED_MODEL_NAMES = tuple(CONFIGURATION["model_groups"]["authored"])
BOOSTING_MODEL_NAMES = tuple(CONFIGURATION["model_groups"]["boosting"])


def model_parameters(name, parameters=None, *, configuration=None):
    """Combine the example's base settings with one selected parameter set."""
    configuration = CONFIGURATION if configuration is None else configuration
    name = regression.canonical_model_name(name)
    defaults = configuration["model_defaults"].get(name, {})
    return {**deepcopy(defaults), **deepcopy(parameters or {})}


def make_regressor(name, parameters=None, *, seed=42, n_jobs=1, configuration=None):
    return regression.make_regressor(name, model_parameters(name, parameters, configuration=configuration),
                                      seed=seed, n_jobs=n_jobs)


def parameter_grid(name, *, profile="authored", pipeline=True, configuration=None):
    configuration = CONFIGURATION if configuration is None else configuration
    try:
        grids = deepcopy(configuration["search_spaces"][profile])
    except KeyError as error:
        raise ValueError(f"Unknown configured search profile {profile!r}") from error
    # sklearn's MLP expects tuples for layer structures; YAML stores sequences.
    for grid in grids.values():
        for key in ["hidden_layer_sizes", "model__hidden_layer_sizes"]:
            if key in grid:
                grid[key] = [tuple(value) if isinstance(value, list) else value for value in grid[key]]
    return regression.parameter_grid(name, grids=grids, pipeline=pipeline)


def parameter_candidates(name, *, profile="authored", configuration=None):
    grid = parameter_grid(name, profile=profile, pipeline=False, configuration=configuration)
    return regression.parameter_candidates(name, grids={name: grid})


def authored_model_specs(*, seed=None, n_jobs=-1, configuration=None):
    """Preserve the supplied example's six regressors and mean reference."""
    configuration = CONFIGURATION if configuration is None else configuration
    seed = configuration["selection_seeds"]["authored"] if seed is None else seed
    names = ["Mean baseline", "Linear Regression", "Ridge Regression", "Random Forest",
             "Extra Trees", "Histogram Gradient Boosting", "Neural Network"]
    result = {name: regression.ModelSpec(
        make_regressor(name, seed=seed, n_jobs=n_jobs, configuration=configuration),
        parameter_grid(name, configuration=configuration)) for name in names}
    result["Ridge Regression"].estimator.set_params(model__random_state=None)
    return result


def boosting_model_specs(*, seed=None, n_jobs=-1, configuration=None):
    configuration = CONFIGURATION if configuration is None else configuration
    seed = configuration["selection_seeds"]["boosting"] if seed is None else seed
    return {name: regression.ModelSpec(make_regressor(name, seed=seed, n_jobs=n_jobs,
        configuration=configuration), {}) for name in configuration["model_groups"]["boosting"]}


def get_regression_specs(*, seed=None, n_jobs=-1, include_boosting=True,
                         include_mean_baseline=False, boosting_seed=None, models=None,
                         configuration=None):
    """Construct the configured examples without selecting settings in core code."""
    configuration = CONFIGURATION if configuration is None else configuration
    result = authored_model_specs(seed=seed, n_jobs=n_jobs, configuration=configuration)
    if not include_mean_baseline:
        result.pop("Mean baseline")
    requested = None if models is None else [regression.canonical_model_name(name) for name in models]
    if include_boosting:
        seed = configuration["selection_seeds"]["boosting"] if boosting_seed is None else boosting_seed
        for name in configuration["model_groups"]["boosting"]:
            if requested is None or name in requested:
                result[name] = regression.ModelSpec(make_regressor(name, seed=seed, n_jobs=n_jobs,
                    configuration=configuration), {})
    ordered = list(regression.DEFAULT_REGRESSION_MODELS) + (["Mean baseline"] if include_mean_baseline else [])
    if requested is not None:
        missing = set(requested) - set(result)
        if missing:
            raise ValueError(f"Requested models are disabled: {sorted(missing)}")
        ordered = requested
    return {name: result[name] for name in ordered if name in result}
