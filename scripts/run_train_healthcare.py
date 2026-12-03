"""Train HYGEIA stress predictors and save the fitted models for calibration."""

import argparse
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from healthcare.artifacts import save_training_artifacts
from healthcare.configuration import get_regression_specs, parameter_grid, read_configuration
from healthcare.data import DATA_DIR
from healthcare.inputs import csv_inputs
from healthcare.quantiles import model_quantile_levels
from mccp_lib.models.regression import DEFAULT_REGRESSION_MODELS, canonical_model_name


NEURAL_MODELS = ["4-Layer-DNN", "Shared DNN", "ID-aware DNN", "Personalised MoE"]
NEURAL_ALIASES = {
    "dnn": "4-Layer-DNN", "4layerdnn": "4-Layer-DNN",
    "shared": "Shared DNN", "shareddnn": "Shared DNN",
    "idaware": "ID-aware DNN", "idawarednn": "ID-aware DNN",
    "moe": "Personalised MoE", "personalisedmoe": "Personalised MoE",
    "personalizedmoe": "Personalised MoE",
}
CONFIG_SECTIONS = {"schema_version", "defaults", "model_defaults", "search_spaces",
                   "model_groups", "selection_seeds"}


def add_training_arguments(parser):
    parser.add_argument("--dataset", choices=["healthcare", "education", "both"],
                        help="Dataset profile; inferred from --config, otherwise healthcare")
    parser.add_argument("--config", nargs="+", type=Path,
                        help="Dataset YAML/JSON configuration(s); one per selected dataset")
    parser.add_argument("--data", nargs="+", type=Path,
                        help="Input CSV(s) or a directory containing the HYGEIA CSVs (default: datasets)")
    parser.add_argument("--models", "--model", nargs="+",
                        help="Model names/aliases or all (default: all twelve models)")
    parser.add_argument("--features", nargs="+", help="Override physiological feature columns")
    parser.add_argument("--seeds", nargs="+", type=int,
                        help="One or more distinct fitting seeds (default: 42 43 44 45 46)")
    parser.add_argument("--mc-samples", type=int,
                        help="Participant-bootstrap ensemble size for regressors (default: 20)")
    parser.add_argument("--dropout-samples", type=int,
                        help="Maximum MC-dropout draws for DNNs (default: 100)")
    parser.add_argument("--epochs", type=int, help="PyTorch DNN training epochs (default: 500)")
    parser.add_argument("--jobs", type=int, help="Training thread count (default: 4)")
    parser.add_argument("--alpha", type=float,
                        help="Base quantiles alpha and 1-alpha; CQR target coverage 1-alpha (default: 0.05)")
    parser.add_argument("--calibration-fraction", type=float,
                        help="Calibration fraction of the pre-test rows per ID (default: 0.25)")
    parser.add_argument("--tune", action="store_true", default=None,
                        help="Search classical model grids using proper-training CV")
    parser.add_argument("--tune-objective", choices=["rmse", "acc5"],
                        help="CV ranking metric when --tune is enabled (default: rmse)")
    parser.add_argument("--output-dir", type=Path,
                        help="Directory for split metadata and reports (default: results/runs/<run name>)")
    parser.add_argument("--artifact-root", type=Path,
                        help="Root for model and pipeline artifacts (default: current directory)")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser)
    parser.set_defaults(mode="train")
    return parser.parse_args(argv)


def _model_names(values):
    if values is None or values == ["all"] or values == "all":
        return list(DEFAULT_REGRESSION_MODELS) + NEURAL_MODELS
    values = [values] if isinstance(values, str) else values
    names = []
    for value in values:
        key = value.lower().replace("-", "").replace("_", "").replace(" ", "")
        names.append(NEURAL_ALIASES[key] if key in NEURAL_ALIASES else canonical_model_name(value))
    return list(dict.fromkeys(names))


def _workflow_options(configuration, overrides):
    options = {**deepcopy(configuration["defaults"]),
               **{key: deepcopy(value) for key, value in configuration.items() if key not in CONFIG_SECTIONS},
               **overrides}
    options["models"] = _model_names(options.get("models"))
    options["data_dir"] = Path(options.get("data_dir", DATA_DIR)).expanduser()
    return options


def _validate_training(options):
    seeds = options["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Specify one or more distinct fitting seeds")
    if min(options[name] for name in ["epochs", "dropout_samples", "jobs", "experts"]) < 1:
        raise ValueError("Epochs, dropout samples, jobs and experts must be positive")
    if options["mc_samples"] < 2:
        raise ValueError("Need at least two participant-bootstrap samples")
    model_quantile_levels(options["alpha"])
    if not 0 < options["calibration_fraction"] < 1:
        raise ValueError("Calibration fraction must lie in (0,1)")
    if not options["balance_weight"] >= 0:
        raise ValueError("MoE balance weight must be nonnegative")
    if not options["models"]:
        raise ValueError("Select at least one model")


def resolve_options(cli):
    configurations = {}
    for path in cli.config or []:
        config = read_configuration(path, dataset=cli.dataset if cli.dataset in ["healthcare", "education"] else "healthcare")
        dataset = config["dataset"]
        if dataset in configurations:
            raise ValueError(f"Provide only one configuration for {dataset}")
        if cli.dataset in ["healthcare", "education"] and dataset != cli.dataset:
            raise ValueError(f"{path} configures {dataset}, but --dataset selects {cli.dataset}")
        configurations[dataset] = config
    dataset = cli.dataset or ("both" if len(configurations) == 2 else next(iter(configurations), "healthcare"))
    selected = ["healthcare", "education"] if dataset == "both" else [dataset]
    for name in selected:
        if name not in configurations:
            configurations[name] = read_configuration(dataset=name)
    overrides = {key: value for key, value in vars(cli).items()
                 if value is not None and key not in {"config", "dataset"}}
    primary = configurations[selected[0]]
    options = _workflow_options(primary, overrides)
    for name in selected:
        _validate_training(_workflow_options(configurations[name], overrides))
    options.update(dataset=dataset, _configuration=primary, _configurations=configurations,
                   _overrides=overrides, config=list(cli.config or []))
    run_name = "hygeia" if dataset == "both" else dataset
    if options["mode"] == "train-calibrate":
        run_name += "-calibrated"
    elif options["mode"] == "train":
        run_name += "-trained"
    output = options.get("output_dir") or ROOT / "results" / "runs" / run_name
    options["output_dir"] = Path(output).expanduser()
    options["artifact_root"] = Path(options.get("artifact_root") or ".").expanduser().resolve()
    return SimpleNamespace(**options)


def _training_context(context):
    data = context.data
    protected = data.iloc[[*context.train, *context.test]]
    timestamps = pd.to_datetime(protected.effectiveDatetime, utc=True).map(pd.Timestamp.isoformat)
    return {
        "source_path": context.metadata["path"],
        "source_sha256": context.metadata["sha256"],
        "calibration_rows": data.iloc[context.cal].csv_row.tolist(),
        "protected_observations": list(zip(protected.user_code, timestamps)),
    }


def _train(args, *, calibrate):
    from healthcare.neural import run as run_neural
    from healthcare.protocol import run_sklearn_models

    def save_fitted(context, bundle, run):
        return save_training_artifacts(args.artifact_root, bundle, run,
                                       training_context=_training_context(context))

    frames, metrics, details = [], [], {}
    sources = csv_inputs(args.dataset, getattr(args, "data", None), args.data_dir)
    for dataset, source in sources.items():
        configuration = args._configurations[dataset]
        common = _workflow_options(configuration, args._overrides)
        common.update(datasets=[dataset], input_files={dataset: source},
                      selection_seed=configuration["selection_seeds"]["authored"])
        for kind, selected in [("regression", [m for m in common["models"] if m in DEFAULT_REGRESSION_MODELS]),
                               ("neural", [m for m in common["models"] if m in NEURAL_MODELS])]:
            if not selected:
                continue
            directory = args.output_dir / "runs" / dataset / kind
            current = SimpleNamespace(**{**common, "output_dir": directory,
                "artifact_root": args.artifact_root, "models": selected})
            if kind == "regression":
                specs = get_regression_specs(models=selected, configuration=configuration)
                if current.tune:
                    specs = {name: replace(spec, parameter_grid=parameter_grid(name, profile="tuning", configuration=configuration))
                             for name, spec in specs.items()}
                run_sklearn_models(current, specs, on_fitted=save_fitted, calibrate=calibrate)
            else:
                run_neural(current, on_fitted=save_fitted, calibrate=calibrate)
            if args.mode == "full":
                frames.append(pd.read_csv(directory / "predictions.csv"))
                metrics.append(pd.read_csv(directory / "metrics_by_run.csv"))
            details[f"{dataset}/{kind}"] = json.loads((directory / "metadata.json").read_text())
    if args.mode != "full":
        return None, None, details
    return pd.concat(frames, ignore_index=True), pd.concat(metrics, ignore_index=True), details


def run(args, *, calibrate=None):
    from healthcare.outputs import write_json, write_outputs
    from healthcare.protocol import summarize_metrics
    predictions, scores, details = _train(args, calibrate=calibrate)
    metadata = {"action": "train", "mode": args.mode, "target": "stress_index", "dataset": args.dataset,
                "arguments": {key: value for key, value in vars(args).items() if not key.startswith("_")},
                "model_definitions": "mccp_lib.models", "core_modified": False,
                "calibration_stage": "scripts.run_calibration.calibrate_regression" if args.mode != "train" else None,
                "prediction_stage": "scripts.run_prediction.predict_regression" if args.mode == "full" else None,
                "models": details, "nominal_coverage": 1 - args.alpha,
                "base_quantiles": model_quantile_levels(args.alpha),
                "limitations": "Within-ID chronological evaluation; fitting-seed STD does not measure participant-sampling uncertainty."}
    if args.mode != "full":
        return {"metadata_json": write_json(args.output_dir / "metadata.json", metadata)}
    return write_outputs(args.output_dir, predictions, metadata, metrics_by_run=scores,
                         metrics_summary=summarize_metrics(scores))


def main(argv=None):
    for name, path in run(resolve_options(parse_args(argv))).items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
