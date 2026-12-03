import sys
import os

# Add parent directory to path to allow imports from mccp_lib when running from scripts folder
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from mccp_lib.mccp import MCCP
from mccp_lib.utils.output_data import store_detection_data, print_detection_data

import yaml
import json
import argparse
import random
import numpy as np
import torch
import tensorflow as tf
import re
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import io
from pathlib import Path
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
    # Check if test or calibration data is provided and load it
    data_cfg = model_data_params.get('data', {})
    if args.mode == "reg" and model_data_params.get("model", {}).get("type") == "precomputed_quantiles":
        from scripts.run_calibration import load_quantile_csv
        inputs, labels, _ = load_quantile_csv(data_cfg)
        uncertainty_estimator.load_val_data("custom", inputs, labels)
        return uncertainty_estimator
    uncertainty_estimator.load_val_data(data_cfg.get('dataset_type'), 
                                        data_cfg.get('data'), 
                                        data_cfg.get('labels'))
    return uncertainty_estimator


def load_model(model_data_params, uncertainty_estimator):
    # Load model
    if model_data_params.get("model", {}).get("type") == "precomputed_quantiles":
        from scripts.run_calibration import PrecomputedQuantiles
        uncertainty_estimator.pred_model = PrecomputedQuantiles()
        return uncertainty_estimator
    if not uncertainty_estimator.inference_mode == "no model":
        uncertainty_estimator.load_model(model_path=model_data_params['model']['path'], model_type=model_data_params['model']['type'])
        return uncertainty_estimator
    else:
        print("No model path provided, running predictive model separately.")
        return uncertainty_estimator


def mccp_run(uncertainty_estimator, data_type, validation_data=None, validation_labels=None,
             n_folds=1, split_folds=True):
    """
    Run the MCCP prediction step.
    """
    # load validation data if provided
    if validation_data is not None:
        uncertainty_estimator.load_val_data(data_type, validation_data, validation_labels)
    # splitting the validation set into folds for LOICV
    if split_folds:
        uncertainty_estimator.split_folds_loicv(n_folds=n_folds)
    # mccp prediction step
    print("Running MCCP prediction...")
    # TODO: Parse each input prediction/image seperately.
    uncertainty_results = uncertainty_estimator.prediction()
    print("MCCP prediction completed.")

    return uncertainty_results


def predict_regression(estimator, validation_data, validation_labels=None, *, quiet=True):
    """Predict with the core CQR API and an existing scalar calibration.

    No model fitting, calibration, fold shuffling or RNG reseeding occurs.
    Missing labels remain missing; the core accepts them for inference.
    """
    if estimator.mode != "reg" or estimator.q_hat is None:
        raise ValueError("Prediction requires a calibrated MCCP regression estimator")
    values = np.asarray(validation_data)
    if values.ndim == 0 or not len(values):
        raise ValueError("Need at least one validation row")
    labels = None if validation_labels is None else np.asarray(validation_labels, dtype=float)
    if labels is not None and (labels.ndim != 1 or len(labels) != len(values)
                               or not np.isfinite(labels).all()):
        raise ValueError("Validation targets must be finite and match the validation rows")
    with redirect_stdout(io.StringIO()) if quiet else nullcontext():
        with redirect_stderr(io.StringIO()) if quiet else nullcontext():
            return mccp_run(estimator, "custom", validation_data=values,
                            validation_labels=labels, n_folds=1, split_folds=False)


def save_regression_predictions(estimator, results, output_dir, *, source_frame=None):
    """Export core regression results as a numeric CSV and strict JSON table."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    lower = np.asarray(results["lower_pred"], dtype=float)
    upper = np.asarray(results["upper_pred"], dtype=float)
    frame = pd.DataFrame(index=np.arange(len(lower))) if source_frame is None else source_frame.copy()
    frame["raw_lower"], frame["raw_upper"] = lower + estimator.q_hat, upper - estimator.q_hat
    if "point" not in frame:
        frame["point"] = (frame.raw_lower + frame.raw_upper) / 2
    if "baseline" not in frame:
        frame["baseline"] = frame.point
    frame["baseline_lower"], frame["baseline_upper"] = frame.raw_lower, frame.raw_upper
    frame["lower"], frame["upper"] = lower, upper
    frame["q_hat"], frame["nominal_coverage"] = float(estimator.q_hat), 1 - estimator.alpha
    if "target" not in frame:
        frame["target"] = np.nan if estimator.y_val is None else estimator.y_val
    for name, value in [("dataset", "regression"), ("model", "precomputed_quantiles"),
                        ("seed", -1), ("csv_row", np.arange(len(frame)) + 2),
                        ("user_id", [f"ID_{i+1}" for i in range(len(frame))])]:
        if name not in frame:
            frame[name] = value
    frame.to_csv(output / "predictions.csv", index=False)
    safe = frame.replace([np.inf, -np.inf], np.nan).astype(object)
    safe = safe.where(pd.notna(safe), None)
    payload = {"schema_version": 1, "columns": frame.columns.tolist(), "predictions": safe.to_dict("records")}
    (output / "predictions.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return output / "predictions.csv", output / "predictions.json"


def main():
    """Main entry point for MCCP prediction."""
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

    
    # Set up experiment name based on model and data settings
    data_cfg = model_data_config.get('data', {}) if isinstance(model_data_config, dict) else {}
    model_cfg = model_data_config.get('model', {}) if isinstance(model_data_config, dict) else {}

    model_name = str(model_cfg.get('type') or 'unknown_model')
    data_name = str(data_cfg.get('dataset_type') or 'unknown_data')
    cp_condition = str(args.conformal_prediction_condition or 'none')
    experiment_name = f"{args.inference_mode}_{cp_condition}_{model_name}_{data_name}"

    out_filename = f"outputs/{experiment_name}_metrics"
    out_det_filename = f"outputs/{experiment_name}"
    print("Experiment name:", experiment_name)

    set_seed(args.seed)

    # process numerical values
    config['mccp']['delta']= float(config['mccp']['delta'])

    uncertainty_estimator = mccp_setup(config, model_data_config, args, out_det_filename=out_det_filename)

    uncertainty_estimator = load_data(args, model_data_config, uncertainty_estimator)

    uncertainty_estimator = load_model(model_data_config, uncertainty_estimator)

    uncertainty_estimator.setup_mccp()

    if args.mode == "reg":
        from scripts.run_calibration import load_regression_calibration, load_quantile_csv, regression_qhat_path
        load_regression_calibration(uncertainty_estimator, regression_qhat_path(config, for_prediction=True))
        uncertainty_results = predict_regression(uncertainty_estimator,
            uncertainty_estimator.x_val, uncertainty_estimator.y_val, quiet=False)
        source_frame = None
        if model_cfg.get("type") == "precomputed_quantiles":
            _, _, source_frame = load_quantile_csv(data_cfg)
        paths = save_regression_predictions(uncertainty_estimator, uncertainty_results,
            config.get("regression", {}).get("output_dir", "outputs/regression"), source_frame=source_frame)
        print(f"Regression predictions saved to: {paths[0]} and {paths[1]}")
        return

    from scripts.run_calibration import vision_qhat_path
    uncertainty_estimator.load_qhat_from_file(filename=str(vision_qhat_path(for_prediction=True)))

    # Send the data to MCCP here
    uncertainty_results = mccp_run(
        uncertainty_estimator,
        data_cfg.get('dataset_type'),
        validation_data=data_cfg.get('data'),
        validation_labels=data_cfg.get('labels'),
        n_folds=config['i_loicv']
    )

    print_detection_data(uncertainty_results)

    if args.store_data:
        store_detection_data(uncertainty_results, out_filename)


if __name__ == "__main__":
    main()
