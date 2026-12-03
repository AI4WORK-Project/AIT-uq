"""Predict from saved tabular bundles without fitting or recalibration."""

from numbers import Real
import re

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def _known_code(mapping, value):
    if pd.isna(value):
        return None
    try:
        if value in mapping:
            return int(mapping[value])
    except TypeError:
        raise ValueError("User identifiers must be scalar values") from None
    strings = {str(key): int(code) for key, code in mapping.items()}
    if str(value) in strings:
        return strings[str(value)]
    if isinstance(value, Real) and float(value).is_integer():
        return strings.get(str(int(value)))
    return None


def _input_frame(bundle, supplied, require_known=False):
    frame = pd.DataFrame(supplied).copy().reset_index(drop=True)
    if not len(frame):
        raise ValueError("Need at least one prediction row")
    features = list(bundle["features"])
    missing = set(features) - set(frame)
    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")
    for name in features:
        frame[name] = pd.to_numeric(frame[name], errors="raise").replace([np.inf, -np.inf], np.nan)
    if "target" not in frame:
        source = next((name for name in [bundle.get("target_column"), "stress_index", "score"]
            if name is not None and name in frame), None)
        frame["target"] = frame[source] if source else np.nan
    frame["target"] = pd.to_numeric(frame.target, errors="raise").replace([np.inf, -np.inf], np.nan)
    if "csv_row" not in frame:
        frame["csv_row"] = np.arange(len(frame)) + 2
    else:
        rows = pd.to_numeric(frame.csv_row, errors="raise")
        if not np.isfinite(rows).all() or not rows.eq(np.floor(rows)).all():
            raise ValueError("csv_row must contain finite integers")
        frame["csv_row"] = rows.astype(int)
    mapping = bundle.get("user_mapping", {})
    provided_codes = None
    if "user_code" in frame:
        values = pd.to_numeric(frame.user_code, errors="raise")
        if not np.isfinite(values).all() or not values.eq(np.floor(values)).all() or (values < 0).any():
            raise ValueError("user_code must contain nonnegative integers")
        provided_codes = values.astype(int).to_numpy()
    raw_column = "userId" if "userId" in frame else "user_id" if "user_id" in frame else None
    n_users = bundle.get("n_users")
    known_codes = set(int(value) for value in mapping.values())
    if n_users is not None:
        known_codes = set(range(int(n_users)))
    fresh_codes, next_code, codes = {}, max(known_codes, default=-1) + 1, []
    for position in range(len(frame)):
        raw = frame[raw_column].iloc[position] if raw_column else None
        known = _known_code(mapping, raw) if raw_column else None
        if known is None and raw_column == "user_id" and pd.notna(raw):
            label = re.fullmatch(r"ID_(\d+)", str(raw))
            if label and int(label.group(1)) - 1 in known_codes:
                known = int(label.group(1)) - 1
        supplied_code = int(provided_codes[position]) if provided_codes is not None else None
        if require_known:
            if raw_column and pd.notna(raw) and known is None:
                raise ValueError(f"Unknown user ID {raw!r}; this personalized model needs a trained ID")
            code = known if known is not None else supplied_code
            if code is None or code not in known_codes:
                raise ValueError("This personalized model requires a known userId, user_id or user_code")
        elif supplied_code is not None:
            code = supplied_code
        elif known is not None:
            code = known
        else:
            key = (type(raw).__name__, str(raw)) if raw_column and pd.notna(raw) else ("row", position)
            if key not in fresh_codes:
                fresh_codes[key] = next_code
                next_code += 1
            code = fresh_codes[key]
        if known is not None and supplied_code is not None and known != supplied_code:
            raise ValueError("Supplied user_code disagrees with the trained user mapping")
        codes.append(code)
    frame["user_code"] = codes
    if "user_id" not in frame:
        frame["user_id"] = [f"ID_{int(code)+1}" for code in codes]
    flag = next((name for name in ["target_imputed", "stress_index_imputed"] if name in frame), None)
    frame["target_imputed"] = frame[flag].astype(object) if flag else pd.NA
    frame.loc[frame.target.isna(), "target_imputed"] = pd.NA
    return frame


def _base_frame(bundle, frame, seed):
    columns = ["csv_row", "user_code", "user_id", "target", "target_imputed"]
    columns += [name for name in ["userId", "effectiveDatetime", "phase"] if name in frame]
    result = frame[columns].copy()
    result["dataset"] = bundle.get("dataset", "prediction")
    result["model"] = bundle.get("model_name", bundle.get("model", "Regressor"))
    result["seed"], result["fold"] = int(seed), 1
    result["feature_set"] = bundle.get("feature_set", "saved_model_inference")
    result["target_name"] = bundle.get("target_name", bundle.get("target_column", "target"))
    result["calibration_scope"] = "saved_training_calibration"
    if (quantiles := bundle.get("base_quantiles")) is not None:
        result["base_lower_quantile"], result["base_upper_quantile"] = quantiles
    return result


def _runs(bundle, seed):
    selected = [run for run in bundle["runs"] if seed is None or int(run["seed"]) == int(seed)]
    if not selected:
        raise ValueError(f"Seed {seed!r} is absent from the model bundle")
    return selected


def _bootstrap(bundle, frame, seed):
    from scripts import run_calibration, run_prediction
    x, limits = frame[bundle["features"]], bundle.get("target_range", (0., 100.))
    quantiles = bundle.get("base_quantiles", [.05, .95])
    results = []
    with threadpool_limits(limits=1):
        for run in _runs(bundle, seed):
            result = _base_frame(bundle, frame, run["seed"])
            members = run["members"]
            if not members:
                raise ValueError("A bootstrap bundle needs fitted member models")
            # Training stores bootstrap draws as float64, including predictors
            # such as XGBoost that return float32. Preserve the same point mean.
            draws = np.column_stack([np.clip(model.predict(x), *limits) for model in members]).astype(float)
            lower, upper = np.quantile(draws, quantiles, axis=1)
            qhat = float(run.get("q_hat", run.get("qhat")))
            estimator = run_calibration.prepare_regression(
                run_calibration.PrecomputedQuantiles(),
                alpha=float(bundle.get("alpha", 1 - bundle.get("nominal_coverage", .9))),
                max_mc=1, q_hat=qhat)
            prediction = run_prediction.predict_regression(
                estimator, np.column_stack([lower, upper]))
            final_lower = np.asarray(prediction["lower_pred"], dtype=float)
            final_upper = np.asarray(prediction["upper_pred"], dtype=float)
            result["baseline"] = np.clip(run["baseline"].predict(x), *limits)
            result["baseline_lower"], result["baseline_upper"] = np.nan, np.nan
            result["point"], result["raw_lower"], result["raw_upper"] = draws.mean(axis=1), lower, upper
            result["unbounded_lower"], result["unbounded_upper"] = final_lower, final_upper
            result["lower"], result["upper"] = final_lower, final_upper
            if bundle.get("project_intervals", False):
                result["lower"], result["upper"] = np.clip(final_lower, *limits), np.clip(final_upper, *limits)
            result["q_hat"], result["q_hat_raw"] = qhat, float(run.get("q_hat_raw", run.get("qhat_raw", qhat)))
            result["nominal_coverage"] = bundle.get("nominal_coverage", 1 - bundle.get("alpha", .1))
            results.append(result)
    return pd.concat(results, ignore_index=True)


def _dropout(bundle, frame, seed):
    import torch
    from scripts import run_calibration, run_prediction
    transformed = bundle["preprocessor"].transform(frame[bundle["features"]])
    packed = (np.column_stack([transformed, frame.user_code.to_numpy()])
        if bundle.get("requires_user_code", False) else transformed)
    limits, results = bundle.get("target_range", (0., 100.)), []
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for run in _runs(bundle, seed):
            model = run["model"]
            training_state = model.training
            try:
                with torch.random.fork_rng(devices=[]):
                    model.eval()
                    baseline = np.asarray(model.prediction(packed), float)
                    gates = None
                    if hasattr(model, "routing_weights"):
                        with torch.no_grad():
                            gates = model.routing_weights(torch.as_tensor(transformed, dtype=torch.float32),
                                torch.as_tensor(frame.user_code.to_numpy(), dtype=torch.long)).cpu().numpy()
                    qhat = float(run["q_hat"])
                    estimator = run_calibration.prepare_regression(model,
                        alpha=float(bundle.get("alpha", .1)),
                        max_mc=int(bundle["max_mc"]), patience=int(bundle.get("patience", 10)),
                        min_delta=float(bundle.get("min_delta", .0005)),
                        inference_mode="mcdropout", q_hat=qhat)
                    model.train()
                    torch.set_rng_state(run["torch_rng_state_after_calibration"].cpu())
                    prediction = run_prediction.predict_regression(estimator, np.asarray(packed))
                    after = np.column_stack([prediction["lower_pred"], prediction["upper_pred"]]).astype(float)
                    before = after + [qhat, -qhat]
            finally:
                model.train(training_state)
            result = _base_frame(bundle, frame, run["seed"])
            result["baseline"] = np.clip(baseline.mean(axis=1), *limits)
            result["baseline_lower"], result["baseline_upper"] = baseline[:, 0], baseline[:, 1]
            result["point"] = np.clip(before.mean(axis=1), *limits)
            result["raw_lower"], result["raw_upper"] = before[:, 0], before[:, 1]
            result["lower"], result["upper"] = after[:, 0], after[:, 1]
            result["q_hat"], result["q_hat_raw"] = qhat, float(run.get("q_hat_raw", qhat))
            result["nominal_coverage"] = 1 - float(bundle.get("alpha", .1))
            if gates is not None:
                result["dominant_expert"] = gates.argmax(axis=1) + 1
                for index in range(gates.shape[1]):
                    result[f"expert_{index+1}_weight"] = gates[:, index]
            results.append(result)
    finally:
        torch.set_num_threads(previous_threads)
    return pd.concat(results, ignore_index=True)


def predict_bundle(bundle, features_frame, seed=None):
    """Return row predictions for all saved seeds, or one selected fitting seed.

    Bounds use saved calibrations. Exact dropout replay requires the same query
    rows and order as the original prediction batch; new batches remain valid
    predictions but are not a newly calibrated ensemble. No target is required.
    """
    if bundle.get("format_version") != 1:
        raise ValueError("Unsupported healthcare model bundle format")
    kind = bundle.get("kind")
    name = re.sub(r"[^a-z0-9]", "", str(bundle.get("model_name", bundle.get("model", ""))).lower())
    requires_known = bool(bundle.get("requires_known_user", name in {"idawarednn", "personalisedmoe", "personalizedmoe"}))
    frame = _input_frame(bundle, features_frame, require_known=requires_known)
    if kind == "bootstrap_quantile":
        return _bootstrap(bundle, frame, seed)
    if kind == "dropout_quantile":
        return _dropout(bundle, frame, seed)
    raise ValueError(f"Unknown healthcare bundle kind: {kind!r}")
