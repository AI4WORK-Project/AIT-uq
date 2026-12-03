"""CSV and strict JSON artifacts shared by training and saved-model inference."""

from collections.abc import Mapping
from datetime import date, datetime
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


PREDICTION_VALUES = (
    "target", "baseline", "baseline_lower", "baseline_upper", "point",
    "raw_lower", "raw_upper", "lower", "upper", "q_hat", "q_hat_raw",
)


def json_safe(value):
    """Recursively convert scientific/Pandas values to portable JSON values."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, date, pd.Timestamp, pd.Timedelta)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, pd.DataFrame):
        return json_safe(value.to_dict(orient="records"))
    if isinstance(value, (np.ndarray, pd.Series, pd.Index)):
        return json_safe(value.tolist())
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [json_safe(item) for item in sorted(value, key=str)]
    return str(value)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def _write_csv(path, frame):
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)
    return path


def write_outputs(output_dir, predictions, metadata, metrics_by_run=None, metrics_summary=None):
    """Write plot-compatible predictions and optional precomputed metrics.

    JSON has no NaN/Infinity tokens. Unknown targets and unavailable point-model
    intervals are null; this writer never creates target labels or fits models.
    ``summary.json`` is a list of summary records, empty for unlabeled inference.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(predictions).copy()
    for name in PREDICTION_VALUES:
        if name not in frame:
            frame[name] = np.nan
    paths = {"predictions_csv": _write_csv(output_dir / "predictions.csv", frame)}
    description = {
        "metadata_file": "metadata.json", "rows": len(frame),
        "targets_present": int(pd.to_numeric(frame.target, errors="coerce").notna().sum()),
        "target_policy": "Missing supplied targets remain null; predictions do not imply observed labels.",
    }
    paths["predictions_json"] = write_json(output_dir / "predictions.json", {
        "schema_version": 1, "columns": list(frame.columns),
        "predictions": frame.to_dict(orient="records"), "metadata": description,
    })
    paths["metadata_json"] = write_json(output_dir / "metadata.json", metadata)
    if metrics_by_run is not None:
        runs = pd.DataFrame(metrics_by_run)
        paths["metrics_by_run_csv"] = _write_csv(output_dir / "metrics_by_run.csv", runs)
        paths["metrics_by_run_json"] = write_json(output_dir / "metrics_by_run.json", runs)
    summary = pd.DataFrame(metrics_summary) if metrics_summary is not None else pd.DataFrame()
    if metrics_summary is not None:
        paths["metrics_summary_csv"] = _write_csv(output_dir / "metrics_summary.csv", summary)
        paths["summary_csv"] = paths["metrics_summary_csv"]
    paths["summary_json"] = write_json(output_dir / "summary.json", summary)
    return paths
