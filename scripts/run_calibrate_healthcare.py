"""Calibrate fitted HYGEIA models and save their inference artifacts."""

import argparse
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from healthcare.artifacts import NEURAL, load_training_artifacts, save_calibrated_artifacts
from healthcare.inference import _input_frame, _known_code
from healthcare.inputs import csv_inputs
from healthcare.quantiles import model_quantile_levels, prediction_quantiles
from scripts import run_calibration, run_pipeline


def calibrate_model(bundle, run, calibration, validation=None, *, pipeline=None, jobs=1):
    """Calibrate a fitted model, optionally evaluating an existing test split."""
    pipeline = run_pipeline.run_regression_pipeline if pipeline is None else pipeline
    alpha = bundle["alpha"]
    targets = calibration.stress_index.to_numpy(dtype=float)
    if not np.isfinite(targets).all() or np.any((targets < 0) | (targets > 100)):
        raise ValueError("Calibration requires finite stress_index targets in [0,100]")
    if bundle["kind"] == NEURAL:
        estimator, result = _calibrate_neural(bundle, run, calibration, targets, validation, pipeline)
    else:
        estimator, result = _calibrate_regression(bundle, run, calibration, targets, validation,
                                                  pipeline, jobs)
    run.update(q_hat=float(estimator.q_hat), q_hat_raw=float(estimator.q_hat))
    return estimator, result


def _calibrate_regression(bundle, run, calibration, targets, validation, pipeline, jobs):
    def draws(frame):
        features = frame[bundle["features"]]
        return np.column_stack([
            np.clip(member.predict(features), *bundle["target_range"])
            for member in run["members"]
        ]).astype(float)

    alpha = bundle["alpha"]
    with threadpool_limits(limits=jobs):
        calibration_bounds = prediction_quantiles(draws(calibration), alpha)
        test_draws = None if validation is None else draws(validation)
    test_bounds = None if test_draws is None else prediction_quantiles(test_draws, alpha)
    estimator, result = pipeline(run_calibration.PrecomputedQuantiles(), calibration_bounds,
                                 targets, test_bounds, alpha=alpha, max_mc=1)
    if test_bounds is not None:
        result.update(point=test_draws.mean(axis=1), raw_lower=test_bounds[:, 0], raw_upper=test_bounds[:, 1])
    return estimator, result


def _calibrate_neural(bundle, run, calibration, targets, validation, pipeline):
    import torch

    def model_inputs(frame):
        transformed = bundle["preprocessor"].transform(frame[bundle["features"]])
        if bundle.get("requires_user_code", False):
            return np.column_stack([transformed, frame.user_code.to_numpy()])
        return transformed

    def capture_rng(_):
        run["torch_rng_state_after_calibration"] = torch.get_rng_state().clone()

    cal_inputs = model_inputs(calibration)
    test_inputs = None if validation is None else model_inputs(validation)
    model = run["model"]
    original_training, original_threads = model.training, torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(run["seed"]) + 100000)
            model.train()
            return pipeline(model, cal_inputs, targets, test_inputs,
                            None if validation is None else validation.stress_index.to_numpy(dtype=float),
                            alpha=bundle["alpha"], max_mc=bundle["max_mc"], patience=bundle["patience"],
                            min_delta=bundle["min_delta"], inference_mode="mcdropout", on_calibrated=capture_rng)
    finally:
        model.train(original_training)
        torch.set_num_threads(original_threads)


def _calibration_rows(bundle, supplied, digest, calibration_only):
    split = bundle["training_context"]
    if not calibration_only and digest == split["source_sha256"]:
        return supplied.iloc[np.asarray(split["calibration_rows"], dtype=int) - 2]
    if not calibration_only:
        if "role" not in supplied:
            raise ValueError("Full dataset differs from training. Use the original CSV, a role-tagged "
                             "split export, or --calibration-only with a held-out CSV")
        supplied = supplied.loc[supplied.role.eq("calibration")]

    if supplied.empty or not {"userId", "effectiveDatetime"}.issubset(supplied):
        raise ValueError("Calibration CSV must contain rows with userId and effectiveDatetime")
    dates = pd.to_datetime(supplied.effectiveDatetime, format="mixed", utc=True, errors="raise")
    if dates.isna().any() or supplied.userId.isna().any():
        raise ValueError("Calibration rows require valid user IDs and timestamps")
    protected = {tuple(entry) for entry in split["protected_observations"]}
    seen = set()
    for user, date in zip(supplied.userId, dates):
        code = _known_code(bundle["user_mapping"], user)
        timestamp = date.isoformat()
        if (code, timestamp) in protected:
            raise ValueError("Calibration data overlaps a training or test observation")
        key = (str(user) if code is None else code, timestamp)
        if key in seen:
            raise ValueError("Duplicate user/timestamp in calibration data")
        seen.add(key)
    return supplied


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", nargs="+", type=Path, required=True,
                        help="Fitted .pt or .joblib file(s) from run_train_healthcare.py")
    parser.add_argument("--training-file", nargs="+", type=Path,
                        help="One fitted training.json per model (default: adjacent to each model)")
    parser.add_argument("--data", nargs="+", type=Path,
                        help="CSV(s) or a directory containing them (default: saved training source)")
    parser.add_argument("--calibration-only", action="store_true",
                        help="Treat an explicit input CSV as independently held-out calibration data")
    parser.add_argument("--artifact-root", type=Path,
                        help="Root for calibration_results and preprocessing (default: original model root)")
    parser.add_argument("--alpha", type=float, help="Miscoverage (default: trained alpha; fixed for fitted DNNs)")
    parser.add_argument("--dropout-samples", type=int, help="Maximum MC-dropout draws (default: saved setting)")
    parser.add_argument("--jobs", type=int, default=4, help="Thread limit for classical models (default: 4)")
    args = parser.parse_args(argv)
    if args.training_file and len(args.training_file) != len(args.model_file):
        parser.error("Provide one --training-file per --model-file")
    if args.calibration_only and not args.data:
        parser.error("--calibration-only requires --data")
    if args.jobs < 1 or (args.dropout_samples is not None and args.dropout_samples < 1):
        parser.error("--jobs and --dropout-samples must be positive")
    return args


def run(args):
    """Calibrate each requested fitted model without training or test prediction."""
    saved_states = args.training_file or [None] * len(args.model_file)
    sources, paths = {}, []
    for model_file, training_file in zip(args.model_file, saved_states, strict=True):
        model_file = model_file.expanduser().resolve()
        bundle = load_training_artifacts(model_file, training_file)
        run_state = bundle["runs"][0]
        alpha = bundle["alpha"] if args.alpha is None else args.alpha
        quantiles = model_quantile_levels(alpha)
        if bundle["kind"] == NEURAL:
            if alpha != bundle["alpha"]:
                raise ValueError("A DNN must be calibrated with its trained quantile levels. Use the training --alpha")
            if args.dropout_samples is not None:
                bundle["max_mc"] = args.dropout_samples
        bundle.update(alpha=alpha, base_quantiles=quantiles)

        dataset = bundle["dataset"]
        if args.data:
            source = csv_inputs("both" if len(args.data) > 1 else dataset, args.data)[dataset]
        else:
            source = Path(bundle["training_context"]["source_path"])
        if source not in sources:
            contents = source.read_bytes()
            sources[source] = (pd.read_csv(BytesIO(contents)), sha256(contents).hexdigest())
        supplied, digest = sources[source]
        rows = _calibration_rows(bundle, supplied, digest, args.calibration_only)
        if "stress_index" not in rows:
            raise ValueError("Calibration CSV requires the stress_index column")
        # Use the trained ID mapping and native target even if the CSV contains
        # other identity or target columns.
        inputs = rows.drop(columns=["csv_row", "user_code"], errors="ignore").assign(target=rows.stress_index)
        require_known = bundle["model_name"] in {"ID-aware DNN", "Personalised MoE"}
        calibration = _input_frame(bundle, inputs, require_known=require_known)
        calibration["stress_index"] = calibration.target
        estimator, _ = calibrate_model(bundle, run_state, calibration, jobs=args.jobs)
        root = args.artifact_root
        if root is None:
            root = (model_file.parents[4] if len(model_file.parents) > 4 and model_file.parents[3].name == "models"
                    else Path.cwd())
        paths.append(save_calibrated_artifacts(root.expanduser().resolve(), model_file, bundle, run_state, estimator))
    return paths


def main(argv=None):
    for paths in run(parse_args(argv)):
        for name, path in paths.items():
            print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
