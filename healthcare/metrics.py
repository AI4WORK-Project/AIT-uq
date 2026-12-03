"""Shared participant identities, split validation and regression metrics."""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, ShuffleSplit
from healthcare.data import labelled_data

METRICS = [
    "mae",
    "rmse",
    "r2",
    "accuracy_at_5",
    "accuracy_at_10",
    "coverage",
    "mean_interval_width",
    "interval_score",
]
STAGES = ["baseline", "mc_before", "mccp_after"]

def minimum_calibration_rows(alpha=0.1):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    return int(np.ceil(1 / alpha - 1))

def personal_splits(n, folds=5, calibration_fraction=0.25, seed=42):
    if n < 2 or folds < 2:
        raise ValueError("Need at least two labelled rows and two folds")
    if not 0 < calibration_fraction < 1:
        raise ValueError("calibration_fraction must be between zero and one")
    result = []
    outer = KFold(n_splits=min(folds, n), shuffle=True, random_state=seed)
    for fold, (development, test) in enumerate(outer.split(np.arange(n))):
        if len(development) == 1:
            train, calibration = development, np.array([], dtype=int)
        else:
            # Always leave a proper training row, including very small IDs.
            n_cal = min(
                int(np.ceil(len(development) * calibration_fraction)),
                len(development) - 1,
            )
            inner = ShuffleSplit(n_splits=1, test_size=n_cal, random_state=seed + fold)
            train_idx, cal_idx = next(inner.split(development))
            train, calibration = development[train_idx], development[cal_idx]
        result.append((train, calibration, test))
    return result

def build_id_index(raw):
    """Preserve earlier labelled-user numbering; append users without labels."""
    labelled_users = pd.factorize(labelled_data(raw).userId, sort=True)[1].tolist()
    all_users = pd.factorize(raw.userId.dropna(), sort=True)[1].tolist()
    known = set(labelled_users)
    ordered = labelled_users + [u for u in all_users if u not in known]
    rows = []
    for code, user in enumerate(ordered):
        current = raw[raw.userId.eq(user)]
        first = (
            int(current.csv_row.min())
            if "csv_row" in current
            else int(np.flatnonzero(raw.userId.eq(user))[0]) + 2
        )
        rows.append(
            {
                "user_id": f"ID_{code + 1}",
                "user_code": code,
                "total_rows": len(current),
                "labelled_rows": len(labelled_data(current)),
                "first_csv_row": first,
                "_raw_user": user,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "user_id",
            "user_code",
            "total_rows",
            "labelled_rows",
            "first_csv_row",
            "_raw_user",
        ],
    )

def personal_metrics(y, point, lower, upper, alpha):
    y, point, lower, upper = [
        np.asarray(a, dtype=float) for a in (y, point, lower, upper)
    ]
    error = y - point
    variance = np.square(y - y.mean()).sum()
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "r2": (
            float(1 - np.square(error).sum() / variance)
            if len(y) >= 2 and variance > 0
            else np.nan
        ),
        "accuracy_at_5": float((np.abs(error) <= 5).mean()),
        "accuracy_at_10": float((np.abs(error) <= 10).mean()),
        "coverage": float(((y >= lower) & (y <= upper)).mean()),
        "mean_interval_width": float((upper - lower).mean()),
        "interval_score": float(
            (
                upper
                - lower
                + 2 / alpha * (np.maximum(lower - y, 0) + np.maximum(y - upper, 0))
            ).mean()
        ),
    }
