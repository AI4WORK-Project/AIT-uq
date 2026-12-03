"""Shared input contract for the Hygeia analysis and experiment runners."""

from importlib.metadata import version
import hashlib
from pathlib import Path
import platform

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "datasets"
HYGEIA_DIR = DATA_DIR / "project_hygeia"
DATASET_FILES = {
    "education": "ai4work_education_completed.csv",
    "healthcare": "ai4work_healthcare_completed.csv",
}
DATASETS = {
    "education": ["hr", "hrv", "daily_steps", "daily_sleep"],
    "healthcare": ["hr", "hrv"],
}


def resolve_dataset_path(dataset, data_dir=DATA_DIR, path=None):
    """Locate a CSV in a dataset directory or its ``project_hygeia`` child.

    Explicit files take precedence. Directory lookup deliberately checks only
    these two supported layouts, rejecting ambiguous copies rather than
    silently choosing stale input data.
    """
    if path is not None:
        source = Path(path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Dataset CSV does not exist: {source}")
        return source
    directory = Path(data_dir).expanduser().resolve()
    filename = DATASET_FILES[dataset]
    candidates = [directory / filename, directory / "project_hygeia" / filename]
    found = [candidate for candidate in candidates if candidate.is_file()]
    if len(found) > 1:
        raise ValueError(
            f"Multiple {dataset} CSVs found; select one explicitly with --data: "
            + ", ".join(str(candidate) for candidate in found)
        )
    if not found:
        raise FileNotFoundError(
            f"No {dataset} CSV found; expected "
            + " or ".join(str(candidate) for candidate in candidates)
        )
    return found[0]


def load_dataset(dataset, data_dir=DATA_DIR, features=None, path=None):
    """Load supplied values unchanged except numeric validation and inf -> NaN.

    Provenance columns remain available for auditing. DATASETS defines the
    original physiological profile; expanded profiles are selected by the
    workflow configuration. A supplied imputed target is still a nonmissing target,
    matching the original runners' cohort rule.
    """
    path = resolve_dataset_path(dataset, data_dir, path)
    data = pd.read_csv(path)
    numeric = [*(DATASETS[dataset] if features is None else features), "stress_index"]
    missing = set(["userId", *numeric]) - set(data.columns)
    if missing:
        raise ValueError(f"{dataset}: missing columns {sorted(missing)}")
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="raise").replace(
            [np.inf, -np.inf], np.nan
        )
    data["csv_row"] = np.arange(len(data)) + 2
    data.attrs["source_path"] = str(path.resolve())
    return data


def labelled_data(data, complete_only=False):
    """Select nonmissing targets/users, optionally requiring nonmissing HR/HRV.

    Nonmissing values may have been imputed by the supplied data generator.
    No additional filtering on provenance or quality flags is applied.
    """
    required = ["userId", "stress_index"]
    if complete_only:
        required += ["hr", "hrv"]
    return data.dropna(subset=required).reset_index(drop=True)


def dataset_metadata(dataset, data_dir, raw, used, features):
    source = raw.attrs.get("source_path")
    path = Path(source) if source is not None else resolve_dataset_path(dataset, data_dir)
    result = {
        "file": path.name,
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "total_rows": len(raw),
        "labelled_rows_used": len(used),
        "users": int(used.userId.nunique()),
        "features": features,
        "missing_features": used[features].isna().sum().to_dict(),
        "target_policy": "All supplied nonmissing targets, including flagged imputed targets",
    }
    if "stress_index_imputed" in used:
        result["imputed_target_rows_used"] = int(
            used.stress_index_imputed.eq(True).sum()
        )
    return result


def runtime_metadata():
    return {
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in [
                "numpy",
                "pandas",
                "scikit-learn",
                "xgboost",
                "catboost",
                "torch",
                "tensorflow",
            ]
        },
    }
