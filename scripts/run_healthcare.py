"""Train and calibrate HYGEIA stress predictors, with optional held-out evaluation."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_train_healthcare
from scripts.run_train_healthcare import NEURAL_MODELS, resolve_options


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["full", "train-calibrate"], default="full",
                        help="Run through held-out prediction and evaluation, or stop after calibration")
    run_train_healthcare.add_training_arguments(parser)
    return parser.parse_args(argv)


def run(args):
    from scripts.run_calibrate_healthcare import calibrate_model

    return run_train_healthcare.run(args, calibrate=calibrate_model)


def main(argv=None):
    for name, path in run(resolve_options(parse_args(argv))).items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
