import sys
import os

# Add parent directory to path to allow imports from mccp_lib when running from scripts folder
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from mccp_lib.mccp import MCCP

import yaml
import json
import argparse
import csv
import random
import numpy as np
import torch
import tensorflow as tf
import re
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import io
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
import pandas as pd


def set_seed(seed: int):
    if seed == -1:
        return  # leave everything random
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    tf.random.set_seed(seed)
    return


def load_tta_config(path: str):
    _, ext = os.path.splitext(path)
    ext = ext.lower()

    with open(path, "r") as f:
        if ext in [".yaml", ".yml"]:
            return yaml.safe_load(f)
        if ext == ".json":
            return json.load(f)

    raise ValueError(f"Unsupported TTA config extension '{ext}'. Use .yaml/.yml or .json.")


def resolve_config_variables(config: dict) -> dict:
    """Resolve ${var_name} placeholders in a config using top-level scalar keys."""
    if not isinstance(config, dict):
        return config

    variables = {
        k: str(v)
        for k, v in config.items()
        if isinstance(k, str) and isinstance(v, (str, int, float, bool))
    }
    pattern = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

    def _resolve(value):
        if isinstance(value, dict):
            return {k: _resolve(v) for k, v in value.items()}
        if isinstance(value, list):
            return [_resolve(v) for v in value]
        if isinstance(value, str):
            def _replace(match):
                key = match.group(1)
                if key not in variables:
                    raise KeyError(f"Unknown config variable '{key}' in model_data_config.")
                return variables[key]

            return pattern.sub(_replace, value)
        return value

    return _resolve(config)


def parse_arguments():
    parser = argparse.ArgumentParser(
        prog='MCCP',
        description='Run MCCP.'
        )
    
    parser.add_argument('--config', '-c', required=True, help='Path to the MCCP config file.')
    
    parser.add_argument('--model_data_config', '-mdc', type=str, default="model_data.yaml",
                        required=True, help='Path to config file with model and data settings.')
    
    parser.add_argument('--mode', '-m', type=str, default="det",
                        required=False, help='Mode: "cls" or "det" or "reg".')
    
    parser.add_argument('--inference_mode', '-im', type=str, default="inference",
                        required=False, help='Inference mode: "mcdropout", "tta", ' \
                        '"no model", "inference", or "inference_withnoise".')
    
    parser.add_argument('--conformal_prediction_condition', '-cpcond', type=str, default="boxbin",
                        required=False, help='Condition for conformal prediction: ' \
                        '"boxsize", "class", "boxbin" or None.')
    
    parser.add_argument('--tta_config', '-ttac', type=str, default=None,
                        required=False, help='Optional path to a TTA config file (.yaml/.yml/.json).')
    
    parser.add_argument('--conformal_prediction_cls', '-cpc', type=str, default="classthr",
                        required=False, help='Conformal prediction method for ' \
                        'classification: ["raps", "classthr"].')

    parser.add_argument('--conformal_prediction_bbox', '-cpb', type=str, default="std",
                        required=False, help='Conformal prediction method for ' \
                        'bounding boxes: ["std", "ens", "multi"].')

    parser.add_argument('--seed', '-s', type=int, default=-1, required=False,
                        help='Random seed for reproducibility. Use -1 to keep randomness.')

    parser.add_argument('--store_data', action='store_true', default=False)

    args = parser.parse_args()
    return args


def mccp_setup(params, model_data_params, args, out_det_filename=None):
    """
    Setup the MCCP estimator with the provided arguments.
    """
    data_cfg = model_data_params.get('data', {})
    model_cfg = model_data_params.get('model', {})
    # Read detection batch size from model_data_config (model-specific setting).
    det_batch_size = int(model_cfg.get('det_batch_size', 1))
    mccp_kwargs = {}
    if 'sequential_gt_selection_method' in data_cfg and data_cfg.get('sequential_gt_selection_method') is not None:
        mccp_kwargs['gt_selection_method'] = data_cfg.get('sequential_gt_selection_method')

    # Initialize the MCCP estimator
    uncertainty_estimator = MCCP(patience=params['mccp']['patience'], min_delta=params['mccp']['delta'], 
                                 max_mc=params['mccp']['max_mc'], alpha=params['mccp']['alpha'], 
                                 k_reg=params['mccp']['k_reg'], lam_reg=params['mccp']['lam_reg'], 
                                 disallow_zero_sets=False, rand=False, 
                                 mode=args.mode, inference_mode=args.inference_mode,
                                 tta_config=args.tta_config,
                                 conformal_prediction_cls=args.conformal_prediction_cls,
                                 conformal_prediction_bbox=args.conformal_prediction_bbox,
                                 conformal_prediction_condition=args.conformal_prediction_condition,
                                 out_det_filename=out_det_filename,
                                 label_selection="mode",
                                 det_batch_size=det_batch_size,
                                 **mccp_kwargs
                                 )

    return uncertainty_estimator


def load_data(args, model_data_params, uncertainty_estimator):
    data_cfg = model_data_params.get('data', {})
    if args.mode == "reg" and model_data_params.get("model", {}).get("type") == "precomputed_quantiles":
        inputs, labels, _ = load_quantile_csv(data_cfg, require_labels=True)
        uncertainty_estimator.load_cal_data("custom", inputs, labels)
        return uncertainty_estimator
    uncertainty_estimator.load_cal_data(data_cfg.get('dataset_type'), 
                                        data_cfg.get('data'), 
                                        data_cfg.get('labels'))
    return uncertainty_estimator


def load_model(model_data_params, uncertainty_estimator, model=None):
    # Load model
    if model is not None:
        uncertainty_estimator.pred_model = model
        return uncertainty_estimator
    if model_data_params.get("model", {}).get("type") == "precomputed_quantiles":
        uncertainty_estimator.pred_model = PrecomputedQuantiles()
        return uncertainty_estimator
    if not uncertainty_estimator.inference_mode == "no model":
        uncertainty_estimator.load_model(model_path=model_data_params['model']['path'], model_type=model_data_params['model']['type'])
        return uncertainty_estimator
    else:
        print("No model path provided, running predictive model separately.")
        return uncertainty_estimator


def mccp_initialization(uncertainty_estimator):
    """
    Run the MCCP calibration step.
    """
    # mccp calibration step
    print("Calibrating MCCP...")
    uncertainty_estimator.calibration()
    print("MCCP calibration completed.")
    return uncertainty_estimator


class PrecomputedQuantiles:
    """Expose existing lower/upper model bounds to MCCP without resampling them."""

    def prediction(self, data):
        bounds = np.asarray(data, dtype=float)
        if bounds.ndim != 2 or bounds.shape[1] != 2 or not len(bounds):
            raise ValueError("Precomputed quantiles must have shape (rows, 2)")
        if not np.isfinite(bounds).all() or np.any(bounds[:, 0] > bounds[:, 1]):
            raise ValueError("Precomputed lower/upper bounds must be finite and ordered")
        return bounds


def load_quantile_csv(data_config, *, require_labels=False):
    """Read a numeric bound table for the regression stage CLIs.

    ``lower_column``, ``upper_column`` and ``target_column`` default to
    ``lower``, ``upper`` and ``target``. Other columns are retained for output.
    This adapter does not fit a model or derive a calibration correction.
    """
    frame = pd.read_csv(data_config["data"])
    columns = [data_config.get("lower_column", "lower"), data_config.get("upper_column", "upper")]
    if set(columns) - set(frame):
        raise ValueError(f"Quantile CSV is missing bound columns: {columns}")
    inputs = PrecomputedQuantiles().prediction(frame[columns].to_numpy(dtype=float))
    target = data_config.get("target_column", "target")
    if require_labels and (target is None or target not in frame):
        raise ValueError("Calibration CSV requires a target column")
    labels = frame[target].to_numpy(dtype=float) if target is not None and target in frame else None
    if labels is not None and not np.isfinite(labels).all():
        raise ValueError("Supplied regression targets must be finite")
    return inputs, labels, frame


def regression_qhat_path(config, *, for_prediction=False):
    configured = config.get("regression", {}).get("qhat_file")
    if configured is not None:
        return Path(configured).resolve()
    path = Path("calibration_results/qhatvalues.csv")
    legacy = Path("outputs/qhatvalues.json")
    if for_prediction and not path.exists() and legacy.is_file():
        return legacy.resolve()
    return path.resolve()


def vision_qhat_path(*, for_prediction=False):
    path = Path("calibration_results/vision_qhatvalues.csv")
    legacy = Path("outputs/qhatvalues.csv")
    if for_prediction and not path.exists() and legacy.is_file():
        return legacy.resolve()
    return path.resolve()


def save_regression_calibration(estimator, filename, *, metadata=None):
    """Persist the signed core correction as a one-row CSV or legacy JSON."""
    path = Path(filename)
    state = {"schema_version": 1, "mode": "reg", "alpha": float(estimator.alpha),
             "q_hat": float(estimator.q_hat), "n_calibration": int(estimator.n_samples)}
    if metadata and state.keys() & metadata.keys():
        raise ValueError("Calibration metadata cannot replace the regression state")
    state.update(metadata or {})
    _validate_regression_calibration(state)
    if path.suffix.lower() == ".csv":
        payload = io.StringIO(newline="")
        writer = csv.DictWriter(payload, fieldnames=list(state))
        writer.writeheader()
        writer.writerow(state)
        content = payload.getvalue()
    else:
        content = json.dumps(state, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                            prefix=f".{path.name}.", delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(content)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


def _validate_regression_calibration(state):
    if not isinstance(state, dict) or str(state.get("schema_version")) != "1" or state.get("mode") != "reg":
        raise ValueError("Unsupported regression calibration state")
    try:
        alpha, q_hat = float(state["alpha"]), float(state["q_hat"])
        n_calibration = int(state["n_calibration"])
    except (ValueError, TypeError, KeyError) as error:
        raise ValueError("Invalid regression calibration state") from error
    if not 0 < alpha < 1 or not np.isfinite(q_hat) or n_calibration < 1:
        raise ValueError("Calibration requires alpha in (0,1), finite q_hat and a positive row count")
    return {**state, "schema_version": 1, "alpha": alpha, "q_hat": q_hat,
            "n_calibration": n_calibration}


def read_regression_calibration(filename):
    """Read a correction and its metadata without loading a model."""
    path = Path(filename)
    with path.open(encoding="utf-8", newline="") as file:
        if path.suffix.lower() == ".csv":
            rows = list(csv.DictReader(file))
            if len(rows) != 1:
                raise ValueError("Regression calibration CSV must contain exactly one data row")
            state = rows[0]
        else:
            state = json.load(file)
    return _validate_regression_calibration(state)


def load_regression_calibration(estimator, filename):
    """Restore a scalar calibration without recalibrating or changing its sign."""
    state = read_regression_calibration(filename)
    if not np.isclose(state["alpha"], float(estimator.alpha), rtol=0, atol=1e-12):
        raise ValueError("Prediction alpha must match the saved calibration alpha")
    estimator.q_hat = state["q_hat"]
    return estimator


def prepare_regression(model, *, alpha=.1, max_mc=1, patience=10,
                       min_delta=5e-4, inference_mode="inference",
                       calibration_data=None, calibration_labels=None, q_hat=None):
    """Prepare the original MCCP regression estimator without fitting/calibrating.

    An in-memory predictive model implements ``prediction(data) -> [lower, upper]``.
    A saved ``q_hat`` may be supplied for prediction without calibration labels.
    Caller-owned model mode and random states are not changed here.
    """
    alpha = float(alpha)
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be finite and in (0,1)")
    if min(int(max_mc), int(patience)) < 1 or not np.isfinite(min_delta) or min_delta < 0:
        raise ValueError("Need positive MC/patience counts and nonnegative finite min_delta")
    if not callable(getattr(model, "prediction", None)):
        raise ValueError("Regression models must expose prediction(data)")
    params = {"mccp": {"patience": int(patience), "delta": float(min_delta),
                       "max_mc": int(max_mc), "alpha": alpha, "k_reg": 5, "lam_reg": .01}}
    args = SimpleNamespace(mode="reg", inference_mode=inference_mode, tta_config=None,
                           conformal_prediction_cls="classthr", conformal_prediction_bbox="std",
                           conformal_prediction_condition=None)
    model_data = {"model": {}, "data": {"dataset_type": "custom"}}
    if calibration_data is not None:
        values = np.asarray(calibration_data)
        labels = np.asarray(calibration_labels, dtype=float)
        if values.ndim == 0 or not len(values) or labels.ndim != 1 or len(labels) != len(values):
            raise ValueError("Calibration data and one-dimensional targets must have equal lengths")
        if not np.isfinite(labels).all():
            raise ValueError("Calibration targets must be finite")
        if len(labels) < np.ceil(1 / alpha - 1):
            raise ValueError(f"Too few calibration rows ({len(labels)}) for alpha={alpha}")
        model_data["data"].update(data=values, labels=labels)
    estimator = mccp_setup(params, model_data, args)
    if calibration_data is not None:
        load_data(args, model_data, estimator)
    load_model(model_data, estimator, model=model)
    estimator.setup_mccp()
    if q_hat is not None:
        if not np.isfinite(q_hat):
            raise ValueError("Saved regression q_hat must be finite")
        estimator.q_hat = float(q_hat)
    return estimator


def calibrate_regression(model, calibration_data, calibration_labels, *, alpha=.1,
                         max_mc=1, patience=10, min_delta=5e-4,
                         inference_mode="inference", quiet=True):
    """Calibrate through MCCPRegression and its unchanged core CQR function.

    The core selects a quantile of calibration residuals at
    ``ceil((n + 1) * (1 - alpha)) / n``. Negative corrections are retained.
    Initial model quantiles are supplied by the predictive model, not selected
    by this calibration stage.
    """
    estimator = prepare_regression(model, alpha=alpha, max_mc=max_mc,
        patience=patience, min_delta=min_delta, inference_mode=inference_mode,
        calibration_data=calibration_data, calibration_labels=calibration_labels)
    with redirect_stdout(io.StringIO()) if quiet else nullcontext():
        with redirect_stderr(io.StringIO()) if quiet else nullcontext():
            mccp_initialization(estimator)
    return estimator


def main():
    """Main entry point for MCCP calibration."""
    args = parse_arguments()
    print("Arguments: ", args)

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    with open(args.model_data_config, "r") as f:
        model_data_config = yaml.safe_load(f)

    model_data_config = resolve_config_variables(model_data_config)

    if args.tta_config:
        args.tta_config = load_tta_config(args.tta_config)
    else:
        args.tta_config = None

    set_seed(args.seed)

    # process numerical values
    config['mccp']['delta']= float(config['mccp']['delta'])

    uncertainty_estimator = mccp_setup(config, model_data_config, args)#, out_det_filename=out_det_filename)

    uncertainty_estimator = load_data(args, model_data_config, uncertainty_estimator)

    uncertainty_estimator = load_model(model_data_config, uncertainty_estimator)

    uncertainty_estimator.setup_mccp()

    uncertainty_estimator = mccp_initialization(uncertainty_estimator)

    if args.mode == "reg":
        qhat_filename = save_regression_calibration(uncertainty_estimator, regression_qhat_path(config))
    else:
        qhat_filename = vision_qhat_path()
        qhat_filename.parent.mkdir(parents=True, exist_ok=True)
        uncertainty_estimator.save_qhat_in_file(filename=str(qhat_filename))
    print()
    print(f"q_hat values saved to: {qhat_filename}")
    print("Next step: run scripts/run_prediction.py with the matching configuration.")


if __name__ == "__main__":
    main()
