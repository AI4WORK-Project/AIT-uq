"""
Combined entry point for the MCCP pipeline.

The CLI runs scripts/run_calibration.py followed by scripts/run_prediction.py
in separate processes, forwarding the same arguments to both stages. The
programmatic regression API uses those stages in one process so trained model
objects and Monte Carlo state can be reused without fitting again.
"""

import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import argparse
import subprocess


def run_regression_pipeline(model, calibration_data, calibration_labels,
                             validation_data=None, validation_labels=None, *, alpha=.1,
                             max_mc=1, patience=10, min_delta=5e-4,
                             inference_mode="inference", quiet=True, on_calibrated=None):
    """Run the shared calibration and prediction stages in one process.

    The optional hook records state after calibration (for MC-dropout replay).
    When validation data is omitted, return the estimator and no predictions.
    Model training and dataset preprocessing remain the caller's responsibility.
    All residual scoring and interval correction use the original MCCP core.
    """
    # Import lazily so the original subprocess CLI keeps its lightweight startup.
    from scripts import run_calibration
    estimator = run_calibration.calibrate_regression(model, calibration_data,
        calibration_labels, alpha=alpha, max_mc=max_mc, patience=patience,
        min_delta=min_delta, inference_mode=inference_mode, quiet=quiet)
    if on_calibrated is not None:
        on_calibrated(estimator)
    if validation_data is None:
        return estimator, None
    from scripts import run_prediction

    result = run_prediction.predict_regression(estimator, validation_data,
                                               validation_labels, quiet=quiet)
    return estimator, result


def parse_arguments():
    parser = argparse.ArgumentParser(
        prog='MCCP-pipeline',
        description='Run MCCP calibration followed by prediction.'
        )

    parser.add_argument('--config', '-c', required=True, help='Path to the MCCP config file.')

    parser.add_argument('--model_data_config', '-mdc', type=str, default=None,
                        required=False, help='Path to config file with model and data '
                        'settings, used for both calibration and prediction unless '
                        'overridden below.')

    parser.add_argument('--calibration_model_data_config', type=str, default=None,
                        required=False, help='Path to config file with model and data '
                        'settings for the calibration stage. Overrides --model_data_config.')

    parser.add_argument('--prediction_model_data_config', type=str, default=None,
                        required=False, help='Path to config file with model and data '
                        'settings for the prediction stage. Overrides --model_data_config.')

    parser.add_argument('--mode', '-m', type=str, default="det_bbox",
                        required=False, help='Mode: "cls" or "det" or "reg" or "det_bbox".')

    parser.add_argument('--inference_mode', '-im', type=str, default="inference",
                        required=False, help='Inference mode: "mcdropout", "tta", '
                        '"no model", "inference", or "inference_withnoise".')

    parser.add_argument('--conformal_prediction_condition', '-cpcond', type=str, default="boxbin",
                        required=False, help='Condition for conformal prediction: '
                        '"boxsize", "class", "boxbin" or None.')

    parser.add_argument('--tta_config', '-ttac', type=str, default=None,
                        required=False, help='Optional path to a TTA config file (.yaml/.yml/.json).')

    parser.add_argument('--conformal_prediction_cls', '-cpc', type=str, default="classthr",
                        required=False, help='Conformal prediction method for '
                        'classification: ["raps", "classthr"].')

    parser.add_argument('--conformal_prediction_bbox', '-cpb', type=str, default="std",
                        required=False, help='Conformal prediction method for '
                        'bounding boxes: ["std", "ens", "multi"].')

    parser.add_argument('--seed', '-s', type=int, default=-1, required=False,
                        help='Random seed for reproducibility. Use -1 to keep randomness.')

    parser.add_argument('--store_data', action='store_true', default=True)

    args = parser.parse_args()

    if not args.model_data_config and not (args.calibration_model_data_config and args.prediction_model_data_config):
        parser.error('Provide --model_data_config, or both --calibration_model_data_config '
                     'and --prediction_model_data_config.')

    return args


def build_common_argv(args):
    argv = [
        '--config', args.config,
        '--mode', args.mode,
        '--inference_mode', args.inference_mode,
        '--conformal_prediction_cls', args.conformal_prediction_cls,
        '--conformal_prediction_bbox', args.conformal_prediction_bbox,
        '--seed', str(args.seed),
    ]

    if args.conformal_prediction_condition is not None:
        argv += ['--conformal_prediction_condition', args.conformal_prediction_condition]

    if args.tta_config is not None:
        argv += ['--tta_config', args.tta_config]

    if args.store_data:
        argv.append('--store_data')

    return argv


def run_stage(script_name, model_data_config, common_argv):
    script_path = os.path.join(current_dir, script_name)
    cmd = [sys.executable, script_path,
           '--model_data_config', model_data_config] + common_argv

    print(f"\n=== Running {script_name} ===")
    print("Command:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    args = parse_arguments()

    calibration_config = args.calibration_model_data_config or args.model_data_config
    prediction_config = args.prediction_model_data_config or args.model_data_config

    common_argv = build_common_argv(args)

    run_stage('run_calibration.py', calibration_config, common_argv)
    run_stage('run_prediction.py', prediction_config, common_argv)

    print("\nPipeline completed: calibration and prediction both finished successfully.")


if __name__ == "__main__":
    main()
