"""Persist fitted healthcare estimators, feature transforms and calibration separately."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from healthcare.outputs import json_safe


NEURAL = "dropout_quantile"
REGRESSION = "bootstrap_quantile"
INFERENCE_FIELDS = (
    "dataset", "model_name", "features", "target_column", "target_name", "target_range",
    "feature_set", "base_quantiles", "project_intervals", "requires_user_code",
    "requires_known_user", "n_users", "n_experts", "max_mc", "patience", "min_delta",
)


def artifact_paths(root, dataset, model_name, seed, kind):
    """Return the paths for one dataset, model and fitting seed."""
    if kind not in {NEURAL, REGRESSION}:
        raise ValueError(f"Unsupported healthcare model kind: {kind!r}")
    slug = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")
    if dataset not in {"healthcare", "education"} or not slug:
        raise ValueError("Expected a HYGEIA dataset and model name")
    root = Path(root)
    location = Path(dataset) / slug / f"seed_{int(seed)}"
    return {
        "model_file": root / "models" / location / ("model.pt" if kind == NEURAL else "model.joblib"),
        "calibration_file": root / "calibration_results" / location / "calibration.csv",
        "preprocessing_file": root / "preprocessing" / location / "preprocessing.json",
    }


@contextmanager
def _staged(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}-", suffix=path.suffix,
                           delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
    finally:
        temporary.unlink(missing_ok=True)


def _digest(handle):
    digest = hashlib.sha256()
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
    handle.seek(0)
    return digest.hexdigest()


def _transform_state(pipeline):
    """Extract the parameters of the fitted imputer and optional scaler."""
    steps = [transform for _, transform in pipeline.steps]
    if len(steps) not in {1, 2} or not isinstance(steps[0], SimpleImputer):
        raise ValueError("Expected a fitted median imputer and optional standard scaler")
    imputer = steps[0]
    if imputer.strategy != "median" or imputer.add_indicator or not np.isnan(imputer.missing_values):
        raise ValueError("Unsupported healthcare imputation configuration")
    state = {
        "imputer": {"statistics": imputer.statistics_, "keep_empty_features": imputer.keep_empty_features,
                    "fit_dtype": imputer._fit_dtype.str,
                    "feature_names": getattr(imputer, "feature_names_in_", None)},
    }
    if len(steps) == 2:
        scaler = steps[1]
        if not isinstance(scaler, StandardScaler):
            raise ValueError("Expected a fitted standard scaler")
        state["scaler"] = {"mean": scaler.mean_, "variance": scaler.var_, "scale": scaler.scale_,
                           "with_mean": scaler.with_mean, "with_std": scaler.with_std,
                           "n_features": scaler.n_features_in_, "samples_seen": scaler.n_samples_seen_}
    return state


def _restore_transforms(state):
    saved = state["imputer"]
    imputer = SimpleImputer(strategy="median", keep_empty_features=saved["keep_empty_features"])
    imputer.statistics_ = np.asarray(saved["statistics"], dtype=float)
    imputer.n_features_in_ = len(imputer.statistics_)
    imputer._fit_dtype = np.dtype(saved["fit_dtype"])
    imputer.indicator_ = None
    if saved["feature_names"] is not None:
        imputer.feature_names_in_ = np.asarray(saved["feature_names"], dtype=object)
    steps = [("imputer", imputer)]
    if "scaler" in state:
        saved = state["scaler"]
        scaler = StandardScaler(with_mean=saved["with_mean"], with_std=saved["with_std"])
        for field, attribute in [("mean", "mean_"), ("variance", "var_"), ("scale", "scale_")]:
            values = saved[field]
            setattr(scaler, attribute, None if values is None else np.asarray(values, dtype=float))
        scaler.n_features_in_ = int(saved["n_features"])
        scaler.n_samples_seen_ = np.asarray(saved["samples_seen"])
        steps.append(("scaler", scaler))
    return steps


def _network_state(model):
    from torch import nn
    from mccp_lib.models.dnn import LinearDropout
    from mccp_lib.models.personalized import PersonalizedMoE

    if isinstance(model, PersonalizedMoE):
        options = {
            "embedding_dim": model.embedding.embedding_dim,
            "trunk_widths": [layer.out_features for layer in model.trunk if isinstance(layer, nn.Linear)],
            "expert_width": model.experts[0][0].out_features,
            "router_width": model.router[0].out_features,
            "dropout": model.trunk[2].p,
        }
    else:
        network = model if isinstance(model, LinearDropout) else model.network
        options = {
            "hidden_layers": [layer.out_features for layer in network if isinstance(layer, nn.Linear)][:-1],
            "dropout": next(layer.p for layer in network if isinstance(layer, nn.Dropout)),
        }
        if hasattr(model, "embedding"):
            options["embedding_dim"] = model.embedding.embedding_dim
    return {"center": float(model.center), "scale": float(model.scale), "options": options}


def _restore_network(metadata, state_dict):
    import torch
    from mccp_lib.models.dnn import LinearDropout
    from mccp_lib.models.personalized import make_personalized_model

    network = metadata["network"]
    options = {"center": network["center"], "scale": network["scale"], **network["options"]}
    n_features = len(metadata["features"])
    with torch.random.fork_rng(devices=[]):
        if metadata["model_name"] == "4-Layer-DNN":
            model = LinearDropout(n_features, **options)
        else:
            model = make_personalized_model(metadata["model_name"], n_features,
                                            metadata["n_users"], metadata["n_experts"], **options)
    model.load_state_dict(state_dict)
    run = {"model": model.eval()}
    if "rng_state" in network:
        run["torch_rng_state_after_calibration"] = torch.tensor(network["rng_state"], dtype=torch.uint8)
    return run


def _artifact_metadata(bundle, run, *, calibrated):
    metadata = {key: bundle[key] for key in INFERENCE_FIELDS if key in bundle}
    metadata.update(schema_version=1, kind=bundle["kind"], seed=int(run["seed"]),
                    user_mapping=list(bundle.get("user_mapping", {}).items()))
    if bundle["kind"] == NEURAL:
        metadata["transforms"] = _transform_state(bundle["preprocessor"])
        metadata["network"] = _network_state(run["model"])
        if calibrated:
            metadata["network"]["rng_state"] = run["torch_rng_state_after_calibration"].cpu().tolist()
    else:
        pipelines = [run["baseline"], *run["members"]]
        metadata["transforms"] = [_transform_state(pipeline[:-1]) for pipeline in pipelines]
    return metadata


def _save_model(path, bundle, run):
    if bundle["kind"] == NEURAL:
        import torch

        torch.save(run["model"].state_dict(), path)
    else:
        pipelines = [run["baseline"], *run["members"]]
        joblib.dump([pipeline.named_steps["model"] for pipeline in pipelines], path, compress=3)


def _write_metadata(path, metadata):
    path.write_text(json.dumps(json_safe(metadata), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _save_calibration(paths, metadata, model_digest, run, estimator, *, model_temp=None):
    from scripts.run_calibration import save_regression_calibration

    prep_path = paths["preprocessing_file"]
    cal_path = paths["calibration_file"]
    with _staged(prep_path) as prep_temp, _staged(cal_path) as cal_temp:
        _write_metadata(prep_temp, metadata)
        with prep_temp.open("rb") as prep_handle:
            calibration = {"seed": metadata["seed"], "model_sha256": model_digest,
                           "preprocessing_sha256": _digest(prep_handle),
                           "q_hat_raw": float(run.get("q_hat_raw", estimator.q_hat))}
        save_regression_calibration(estimator, cal_temp, metadata=calibration)
        if model_temp is not None:
            model_temp.replace(paths["model_file"])
        prep_temp.replace(prep_path)
        cal_temp.replace(cal_path)


def save_artifacts(root, bundle, run, estimator):
    """Save one fitted run with the correction returned by MCCP calibration."""
    metadata = _artifact_metadata(bundle, run, calibrated=True)
    paths = artifact_paths(root, metadata["dataset"], metadata["model_name"],
                           metadata["seed"], metadata["kind"])
    with _staged(paths["model_file"]) as model_temp:
        _save_model(model_temp, bundle, run)
        with model_temp.open("rb") as model_handle:
            model_digest = _digest(model_handle)
        _save_calibration(paths, metadata, model_digest, run, estimator, model_temp=model_temp)
    return paths


def save_training_artifacts(root, bundle, run, *, training_context):
    """Save fitted weights and record their fingerprint for subsequent calibration."""
    metadata = _artifact_metadata(bundle, run, calibrated=False)
    model_file = artifact_paths(root, metadata["dataset"], metadata["model_name"],
                                metadata["seed"], metadata["kind"])["model_file"]
    training_file = model_file.with_name("training.json")
    with _staged(model_file) as model_temp, _staged(training_file) as training_temp:
        _save_model(model_temp, bundle, run)
        with model_temp.open("rb") as handle:
            metadata["model_sha256"] = _digest(handle)
        metadata["training_context"] = training_context
        _write_metadata(training_temp, metadata)
        model_temp.replace(model_file)
        training_temp.replace(training_file)
    bundle["model_sha256"] = metadata["model_sha256"]
    return {"model_file": model_file, "training_file": training_file}


def save_calibrated_artifacts(root, model_file, bundle, run, estimator):
    """Write inference preprocessing and calibration without saving the model again."""
    metadata = _artifact_metadata(bundle, run, calibrated=True)
    paths = artifact_paths(root, metadata["dataset"], metadata["model_name"],
                           metadata["seed"], metadata["kind"])
    paths["model_file"] = Path(model_file)
    with paths["model_file"].open("rb") as handle:
        model_digest = _digest(handle)
    if model_digest != bundle["model_sha256"]:
        raise ValueError("Model file does not match the saved training state")
    _save_calibration(paths, metadata, model_digest, run, estimator)
    return paths


def _restore_bundle(model_file, metadata, model_digest, alpha, state_name):
    if metadata.get("schema_version") != 1 or metadata.get("kind") not in {NEURAL, REGRESSION}:
        raise ValueError(f"Unsupported healthcare {state_name} artifact")

    bundle = {key: metadata[key] for key in INFERENCE_FIELDS if key in metadata}
    bundle.update(format_version=1, kind=metadata["kind"], alpha=alpha,
                  nominal_coverage=1 - alpha, user_mapping=dict(metadata["user_mapping"]))
    run = {"seed": metadata["seed"]}
    with Path(model_file).open("rb") as handle:
        if _digest(handle) != model_digest:
            raise ValueError(f"Model file does not match the saved {state_name}")
        if metadata["kind"] == NEURAL:
            import torch

            state_dict = torch.load(handle, map_location="cpu", weights_only=True)
            run.update(_restore_network(metadata, state_dict))
            bundle["preprocessor"] = Pipeline(_restore_transforms(metadata["transforms"]))
        else:
            models = joblib.load(handle)
            pipelines = [Pipeline([*_restore_transforms(state), ("model", model)])
                         for state, model in zip(metadata["transforms"], models, strict=True)]
            run.update(baseline=pipelines[0], members=pipelines[1:])
    bundle["runs"] = [run]
    return bundle


def load_training_artifacts(model_file, training_file=None):
    """Restore a fitted model for calibration without loading a correction."""
    if training_file is None:
        training_file = Path(model_file).with_name("training.json")
    with Path(training_file).open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    context = metadata.get("training_context") if isinstance(metadata, dict) else None
    if not isinstance(context, dict):
        raise ValueError("Unsupported healthcare training state artifact")
    from healthcare.quantiles import model_quantile_levels

    levels = np.asarray(metadata.get("base_quantiles"), dtype=float)
    if levels.shape != (2,) or not np.allclose(levels, model_quantile_levels(levels[0]), rtol=0, atol=1e-12):
        raise ValueError("Invalid saved training quantiles")
    alpha = float(levels[0])
    model_digest = metadata.get("model_sha256")
    bundle = _restore_bundle(model_file, metadata, model_digest, alpha, "training state")
    bundle.update(training_context=context, model_sha256=model_digest)
    return bundle


def load_artifacts(model_file, calibration_file, preprocessing_file):
    """Restore the inputs for the existing healthcare prediction API."""
    from scripts.run_calibration import read_regression_calibration

    calibration = read_regression_calibration(calibration_file)
    with Path(preprocessing_file).open("rb") as handle:
        if _digest(handle) != calibration.get("preprocessing_sha256"):
            raise ValueError("Preprocessing file does not match the saved calibration")
        metadata = json.load(handle)
    if int(calibration["seed"]) != metadata.get("seed"):
        raise ValueError("Preprocessing seed does not match the saved calibration")
    bundle = _restore_bundle(model_file, metadata, calibration.get("model_sha256"),
                             calibration["alpha"], "calibration")
    run = bundle["runs"][0]
    if bundle["kind"] == NEURAL and "torch_rng_state_after_calibration" not in run:
        raise ValueError("Missing post-calibration random state for the saved DNN")
    run.update(q_hat=calibration["q_hat"],
               q_hat_raw=float(calibration.get("q_hat_raw", calibration["q_hat"])))
    return bundle
