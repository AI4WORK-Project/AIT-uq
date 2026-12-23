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


def set_seed(seed: int):
    if seed == -1:
        return  # leave everything random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    tf.random.set_seed(seed)
    # disable CPU parallelism for reproducibility
    # torch.backends.mkldnn.enabled = False
    # torch.set_num_threads(1)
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
    parser.add_argument('--config', '-c', type=str, default="config.yaml",
                        required=False, help='Path to config file.')
    parser.add_argument('--model_data_config', '-mdc', type=str, default="model_data.yaml",
                        required=True, help='Path to config file with model and data settings.')
    parser.add_argument('--mode', '-m', type=str, default="det",
                        required=False, help='Mode: "class" or "det" or "reg".')
    parser.add_argument('--inference_mode', '-im', type=str, default="inference",
                        required=False, help='Inference mode: "mcdropout", "tta", ' \
                        '"no model", "inference", or "inference_withnoise".')
    parser.add_argument('--conformal_prediction_condition', '-cpcond', type=str, default="boxbin",
                        required=False, help='Condition for conformal prediction: ' \
                        '"boxsize", "class", "boxbin", "boxbin_sigma" (QDC det_bbox with training data) or None.')
    parser.add_argument('--tta_config', '-ttac', type=str, default=None,
                        required=False, help='Path to tta config file (.yaml/.yml/.json).')
    parser.add_argument('--conformal_prediction_cls', '-cpc', type=str, default="classthr",
                        required=False, help='Conformal prediction method for ' \
                        'classification: ["raps", "classthr"].')
    parser.add_argument('--conformal_prediction_bbox', '-cpb', type=str, default="std",
                        required=False, help='Conformal prediction method for ' \
                        'bounding boxes: ["std", "ens", "multi"].')
    parser.add_argument('--label_selection', '-ls', type=str, default="mode",
                        required=False, help='Label selection method: ["mode", ' \
                        '"classgroups", "softmax"].')
    parser.add_argument('--n_samples', '-n', type=int, default=2500, required=False, 
                        help='Number of calibration samples.')
    parser.add_argument('--experiment_id', '-en', type=str, default='0', required=False,
                        help='Experiment run number appended at the end of experiment name.')
    parser.add_argument('--seed', '-s', type=int, default=-1, required=False,
                        help='Random seed for reproducibility. Use -1 to keep randomness.')
    parser.add_argument('--store_data', action='store_true', default=False)
    parser.add_argument('--store_images', action='store_true', default=False)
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
                                 mode=args.mode,
                                 inference_mode=args.inference_mode,
                                 tta_config=args.tta_config,
                                 conformal_prediction_cls=args.conformal_prediction_cls,
                                 conformal_prediction_bbox=args.conformal_prediction_bbox,
                                 conformal_prediction_condition=args.conformal_prediction_condition,
                                 out_det_filename=out_det_filename,
                                 label_selection=args.label_selection,
                                 det_batch_size=det_batch_size,
                                 **mccp_kwargs
                                 )
    return uncertainty_estimator


def load_data(args, model_data_params, uncertainty_estimator, do_analysis=False):
    # Check if test or calibration data is provided and load it
    data_cfg = model_data_params.get('data', {})
    if args.conformal_prediction_condition == "boxbin_sigma":
        if args.mode != "det_bbox" or data_cfg.get("dataset_type") not in ("qdc", "qdc_drone"):
            raise ValueError("boxbin_sigma requires --mode det_bbox and a QDC dataset.")
        train = data_cfg.get("training_data")
        labels = data_cfg.get("training_labels")
        if not train or not labels or not all(os.path.isdir(path) for path in (train, labels)):
            raise ValueError("boxbin_sigma requires training_data and training_labels directories.")
        for split in ("calibration", "validation", "test"):
            for path, kind in ((train, "data"), (labels, "labels")):
                other = data_cfg.get(f"{split}_{kind}")
                if other and os.path.realpath(path) == os.path.realpath(other):
                    raise ValueError(f"Training {kind} must be separate from {split} {kind}.")
        uncertainty_estimator.training_paths = (train, labels)
    has_test_data = bool(data_cfg.get('test_data')) and bool(data_cfg.get('test_labels'))
    has_calibration_data = bool(data_cfg.get('calibration_data')) and bool(data_cfg.get('calibration_labels'))
    if has_test_data:
        uncertainty_estimator.load_test_data(data_cfg.get('dataset_type'), data_cfg.get('test_data'), data_cfg.get('test_labels'))
        uncertainty_estimator.split_test_set(n_samples=args.n_samples)
        # Dataset analysis
        if do_analysis:
            uncertainty_estimator.data_analysis(uncertainty_estimator.y_test)
    elif has_calibration_data:
        uncertainty_estimator.load_cal_data(data_cfg.get('dataset_type'), data_cfg.get('calibration_data'), data_cfg.get('calibration_labels'))
        # Dataset analysis
        if do_analysis:
            uncertainty_estimator.data_analysis(uncertainty_estimator.y_cal)
    else:
        raise ValueError("No data provided. Please provide either test or calibration/validation data.")
    return uncertainty_estimator


def load_model(model_data_params, uncertainty_estimator):
    # Load model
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


def mccp_run(uncertainty_estimator, data_type, validation_data=None, validation_labels=None, n_folds=1):
    """
    Run the MCCP prediction step.
    """
    # load validation data if provided
    if validation_data is not None:
        uncertainty_estimator.load_val_data(data_type, validation_data, validation_labels)
    # splitting the validation set into folds for LOICV
    uncertainty_estimator.split_folds_loicv(n_folds=n_folds)
    # mccp prediction step
    print("Running MCCP prediction...")
    uncertainty_results = uncertainty_estimator.prediction()
    print("MCCP prediction completed.")

    return uncertainty_results


def main():
    """Main entry point for the MCCP detection script."""
    args = parse_arguments()
    print("Arguments: ", args)

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    with open(args.model_data_config, "r") as f:
        model_data_config = yaml.safe_load(f)
    model_data_config = resolve_config_variables(model_data_config)
    if args.tta_config is not None:
        args.tta_config = load_tta_config(args.tta_config)

    # Set up experiment name based on model and data settings
    data_cfg = model_data_config.get('data', {}) if isinstance(model_data_config, dict) else {}
    model_cfg = model_data_config.get('model', {}) if isinstance(model_data_config, dict) else {}

    model_name = str(model_cfg.get('type') or 'unknown_model')
    data_name = str(data_cfg.get('dataset_type') or 'unknown_data')
    cp_condition = str(args.conformal_prediction_condition or 'none')
    experiment_name = f"{args.inference_mode}_{cp_condition}_{model_name}_{data_name}_{args.experiment_id}"

    out_filename = f"{experiment_name}_metrics"
    out_det_filename = f"detections/{experiment_name}"
    out_img_dir = f"output/{experiment_name}"
    print("Experiment name:", experiment_name)

    set_seed(args.seed)
    # process numerical values
    config['mccp']['delta']= float(config['mccp']['delta'])

    uncertainty_estimator = mccp_setup(config, model_data_config, args, out_det_filename=out_det_filename)

    uncertainty_estimator = load_data(args, model_data_config, uncertainty_estimator, do_analysis=False)

    uncertainty_estimator = load_model(model_data_config, uncertainty_estimator)

    uncertainty_estimator.setup_mccp()

    # Baseline evaluation before MCCP
    # uncertainty_estimator.evaluation.baseline_evaluation()

    uncertainty_estimator = mccp_initialization(uncertainty_estimator)

    # Send the data to MCCP here
    uncertainty_results = mccp_run(
        uncertainty_estimator,
        data_cfg.get('dataset_type'),
        validation_data=data_cfg.get('validation_data'),
        validation_labels=data_cfg.get('validation_labels'),
        n_folds=config['i_loicv']
    )
    print_detection_data(uncertainty_results)
    
    # uncertainty_estimator.visualization.visualize_outputs(uncertainty_results, output_dir = out_img_dir, save_images=args.store_images)
    if args.store_data:
        store_detection_data(uncertainty_results, out_filename)


if __name__ == "__main__":
    main()