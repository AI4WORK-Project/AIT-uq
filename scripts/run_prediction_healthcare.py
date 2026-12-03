#!/usr/bin/env python3
"""Predict stress with saved MCCP intervals from feature rows or a JSONL stream.

CSV/JSON requests produce a strict JSON response on stdout and can also save
plot-compatible CSV/JSON files. --stream keeps the model loaded, reads one JSON
feature object per stdin line and flushes one JSON response for each request.
No training data, target labels or new calibration are needed for prediction.
"""

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from healthcare.online import HealthcarePredictor
from healthcare.outputs import json_safe, write_outputs


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", type=Path, required=True,
                        help="Fitted model.pt or model.joblib")
    parser.add_argument("--calibration-file", type=Path,
                        help="Saved calibration.csv containing q_hat and alpha")
    parser.add_argument("--preprocessing-file", type=Path,
                        help="Saved preprocessing.json matching the model and calibration")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--data", type=Path, help="CSV/JSON feature table; use - for stdin")
    inputs.add_argument("--row", help="One JSON object containing the model's feature columns")
    inputs.add_argument("--stream", action="store_true",
                        help="Keep model loaded; read JSON feature objects from stdin and emit JSONL")
    parser.add_argument("--input-format", choices=["auto", "csv", "json"], default="auto",
                        help="Format for --data (default: infer from .csv or .json extension)")
    parser.add_argument("--subset", choices=["all", "test"], default="all",
                        help="Predict all --data rows or only rows marked role=test (default: all)")
    parser.add_argument("--seed", type=int,
                        help="Saved fitting seed (default: the artifact's seed or first legacy run)")
    parser.add_argument("--output-dir", type=Path,
                        help="Also save predictions.csv/json and metadata for --data or --row")
    args = parser.parse_args(argv)
    if args.stream and args.output_dir is not None:
        parser.error("--output-dir requires --data or --row; redirect stream stdout to save JSONL")
    if args.input_format != "auto" and args.data is None:
        parser.error("--input-format applies only to --data")
    if args.subset == "test" and args.data is None:
        parser.error("--subset test requires --data")
    return args


def _json(text):
    def reject_constant(value):
        raise ValueError(f"Invalid JSON constant {value}; use null for missing features")
    return json.loads(text, parse_constant=reject_constant)


def _records(value, *, single=False):
    if isinstance(value, dict):
        records = [value]
    elif not single and isinstance(value, list) and all(isinstance(row, dict) for row in value):
        records = value
    else:
        raise ValueError("Expected a JSON feature object" if single else "Expected a JSON feature object or array of objects")
    if not records:
        raise ValueError("Need at least one prediction row")
    if any(isinstance(item, (list, dict)) for row in records for item in row.values()):
        raise ValueError("Feature rows must contain scalar values or null")
    return pd.DataFrame.from_records(records)


def _read_features(args):
    if args.row is not None:
        return _records(_json(args.row), single=True)
    input_format = args.input_format
    if input_format == "auto":
        input_format = args.data.suffix.lower().lstrip(".")
        if input_format not in {"csv", "json"}:
            raise ValueError("Use --input-format csv or json for stdin or files without a matching extension")
    source = sys.stdin if str(args.data) == "-" else args.data
    if input_format == "csv":
        return pd.read_csv(source)
    text = source.read() if source is sys.stdin else source.read_text(encoding="utf-8")
    return _records(_json(text))


def _predict(predictor, frame, *, input_line=None):
    # Dependencies and model diagnostics must not corrupt the machine response.
    with redirect_stdout(sys.stderr):
        predictions = predictor.predict(frame)
    metadata = predictor.metadata(len(frame))
    if input_line is not None:
        metadata["input_line"] = input_line
    document = {"schema_version": 1, "columns": list(predictions.columns),
                "predictions": predictions.to_dict("records"), "metadata": metadata}
    return predictions, metadata, document


def _emit(document):
    print(json.dumps(json_safe(document), allow_nan=False), flush=True)


def main(argv=None):
    args = parse_args(argv)
    try:
        with redirect_stdout(sys.stderr):
            predictor = HealthcarePredictor(args.model_file, seed=args.seed,
                calibration_file=args.calibration_file, preprocessing_file=args.preprocessing_file)
        if args.stream:
            for input_line, line in enumerate(sys.stdin, start=1):
                if not line.strip():
                    continue
                try:
                    frame = _records(_json(line), single=True)
                    _, _, document = _predict(predictor, frame, input_line=input_line)
                except (ValueError, KeyError, TypeError) as error:
                    document = {"schema_version": 1, "input_line": input_line,
                                "error": {"type": type(error).__name__, "message": str(error)}}
                _emit(document)
            return 0
        frame = _read_features(args)
        if args.subset == "test":
            if "role" not in frame:
                raise ValueError("--subset test requires a role column in the feature table")
            frame = frame.loc[frame["role"].eq("test")]
            if frame.empty:
                raise ValueError("No rows marked role=test in the feature table")
        predictions, metadata, document = _predict(predictor, frame)
        if args.data is not None:
            metadata["input_file"] = "stdin" if str(args.data) == "-" else str(args.data.resolve())
            metadata["subset"] = args.subset
        if args.output_dir is not None:
            paths = write_outputs(args.output_dir, predictions, metadata)
            print("Saved " + ", ".join(str(path) for path in paths.values()), file=sys.stderr)
        _emit(document)
        return 0
    except (ValueError, KeyError, TypeError, OSError) as error:
        print(f"Prediction failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
