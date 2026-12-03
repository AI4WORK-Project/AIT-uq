#!/usr/bin/env python3
"""Plot saved row-level stress prediction intervals, optionally averaging runs.

Example::

    python scripts/plot_prediction_intervals.py results/predictions.csv \
        --output-dir results/interval_plots --stage mccp_after

Input may be CSV or JSON row records (an array, or a ``predictions`` array
inside an object). Each dataset produces PNG, PDF, and JSON files. ``user_code`` is mapped to
``ID_1``, ``ID_2``, ...; rows are ordered by time (when available), then CSV row.
The narrow span around each user tick contains that user's individual rows.
Curves connect successive rows and users. Bounds are used exactly as supplied
unless --average-seeds explicitly averages matched observations across runs.
Covered targets are green dots; out-of-coverage targets are red crosses.
Baseline is a point-prediction line;
its default misprediction criterion is absolute error greater than five units.
Quantile labels use the supplied base model quantiles, or 5%/95% for legacy
files. ``--nominal-coverage`` displays the requested calibration confidence.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


STAGES = {
    "baseline": ("baseline_lower", "baseline_upper", "Baseline"),
    "mc_before": ("raw_lower", "raw_upper", "Monte Carlo, before calibration"),
    "mccp_after": ("lower", "upper", "MCCP, after CQR calibration"),
}
DEFAULT_LEGEND_FONTSIZE = 18
BASE_QUANTILE_COLUMNS = ("base_lower_quantile", "base_upper_quantile")


def _validate_legend_fontsize(value):
    try:
        size = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("legend_fontsize must be a positive finite number") from error
    if not np.isfinite(size) or size <= 0:
        raise ValueError("legend_fontsize must be a positive finite number")
    return size


def _validate_nominal_coverage(value):
    if value is None:
        return None
    try:
        coverage = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("nominal_coverage must be a finite number between 0 and 1") from error
    if not np.isfinite(coverage) or not 0 < coverage < 1:
        raise ValueError("nominal_coverage must be a finite number between 0 and 1")
    return coverage


def _validate_ylim(value):
    if value is None:
        return None
    try:
        limits = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("ylim must contain two finite limits with LOW < HIGH") from error
    if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] >= limits[1]:
        raise ValueError("ylim must contain two finite limits with LOW < HIGH")
    return float(limits[0]), float(limits[1])


@dataclass(frozen=True)
class PreparedDataset:
    """One dataset/model, retaining one interval per original observation."""

    dataset: str
    rows: pd.DataFrame
    stage: str
    seed: str | None
    target_provenance_known: bool
    ordering: str
    model: str | None = None
    aggregation: dict | None = None


def _seed_string(value: object) -> str:
    """Make ``42`` and pandas' numeric ``42.0`` select the same seed."""
    string = str(value).strip()
    try:
        number = float(string)
        if np.isfinite(number) and number.is_integer():
            return str(int(number))
    except ValueError:
        pass
    return string


def _imputation_flags(values: pd.Series) -> pd.Series:
    truth = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "1.0": True,
        "0.0": False,
    }
    normalized = values.astype("string").str.strip().str.lower()
    parsed = normalized.map(truth)
    unknown = normalized.isna() | normalized.eq("")
    if (parsed.isna() & ~unknown).any():
        raise ValueError(
            "target_imputed must contain true/false, 1/0, or missing flags (unknown provenance)"
        )
    return parsed.astype("boolean")


def _validate_stage_bounds(rows: pd.DataFrame, stage: str):
    """Point-only baselines have no interval; other stages require real bounds."""
    lower, upper, _ = STAGES[stage]
    present = [column in rows for column in (lower, upper)]
    if not any(present) and stage == "baseline" and "baseline" in rows:
        rows[lower], rows[upper] = np.nan, np.nan
    elif not all(present):
        raise ValueError(f"Both {lower} and {upper} must be supplied together")
    for column in (lower, upper):
        try:
            rows[column] = pd.to_numeric(rows[column], errors="raise")
        except (ValueError, TypeError) as error:
            raise ValueError(f"{column} must be numeric") from error
    if stage == "baseline" and "baseline" in rows:
        try:
            rows["baseline"] = pd.to_numeric(rows["baseline"], errors="raise")
        except (ValueError, TypeError) as error:
            raise ValueError("baseline predictions must be numeric") from error
        if not np.isfinite(rows["baseline"].to_numpy(dtype=float)).all():
            raise ValueError("baseline predictions must be finite")
    for _, group in rows.groupby("dataset", sort=False):
        if stage == "baseline" and group[[lower, upper]].isna().all().all():
            if "baseline" not in group:
                raise ValueError("Point-only baseline requires finite baseline predictions")
            continue
        for column in (lower, upper):
            if not np.isfinite(group[column].to_numpy(dtype=float)).all():
                raise ValueError(f"{column} must contain finite values on every row")
    if rows[lower].gt(rows[upper]).any():
        count = int(rows[lower].gt(rows[upper]).sum())
        raise ValueError(
            f"Found {count} crossed interval(s): {lower} exceeds {upper}. "
            "Repair the source bounds; plotting does not swap endpoints."
        )


def _validate_interval_levels(rows: pd.DataFrame):
    lower, upper = BASE_QUANTILE_COLUMNS
    present = set(BASE_QUANTILE_COLUMNS).intersection(rows.columns)
    if present and len(present) != len(BASE_QUANTILE_COLUMNS):
        raise ValueError(f"Both {lower} and {upper} must be supplied together")
    columns = [column for column in (*BASE_QUANTILE_COLUMNS, "nominal_coverage") if column in rows]
    for column in columns:
        rows[column] = pd.to_numeric(rows[column], errors="raise")
    for name, group in rows.groupby("dataset", sort=False):
        for column in columns:
            if group[column].nunique(dropna=False) > 1:
                raise ValueError(f"Dataset {name!r} contains multiple {column} values")
        if present:
            lo, hi = group[[lower, upper]].iloc[0]
            if not (pd.isna(lo) and pd.isna(hi)) and not 0 <= lo < hi <= 1:
                raise ValueError("Base quantiles must be an increasing pair in [0, 1]")
        if "nominal_coverage" in group and group["nominal_coverage"].notna().any():
            _validate_nominal_coverage(group["nominal_coverage"].iloc[0])


def _average_seed_predictions(rows: pd.DataFrame, stage: str):
    """Average matched endpoints, never observations or arbitrary fit metadata."""
    if "_seed" not in rows:
        raise ValueError("--average-seeds requires a seed column")
    seeds = sorted(rows["_seed"].unique().tolist())
    if len(seeds) < 2:
        raise ValueError("--average-seeds requires at least two seeds")
    rows = rows.copy()
    rows["csv_row"] = pd.to_numeric(rows["csv_row"], errors="raise")
    if not np.isfinite(rows["csv_row"].to_numpy(dtype=float)).all():
        raise ValueError("csv_row must contain finite values before averaging")
    keys = ["dataset", "csv_row"]
    if rows.duplicated([*keys, "_seed"]).any():
        raise ValueError("Duplicate observation within a seed; expected one row per dataset/csv_row/seed")
    lower, upper, _ = STAGES[stage]
    _validate_stage_bounds(rows, stage)
    point_only = stage == "baseline" and rows[[lower, upper]].isna().all().all()
    columns = [] if point_only else [lower, upper]
    point = "baseline" if stage == "baseline" else "point"
    if point in rows:
        columns.append(point)
    identity = [
        col for col in ("model", "user_code", "user_id", "target", "target_imputed",
                        "effectiveDatetime", "feature_set", "calibration_scope",
                        "phase", "target_task", "feature_profile", "target_name",
                        *BASE_QUANTILE_COLUMNS, "nominal_coverage")
        if col in rows
    ]
    if "target_imputed" in rows:
        rows = rows.copy()
        rows["target_imputed"] = _imputation_flags(rows["target_imputed"])
    if "feature_set" in rows:
        if rows.groupby("dataset")["feature_set"].nunique(dropna=False).gt(1).any():
            raise ValueError("Cannot average multiple feature_set values")
    for column in columns:
        rows[column] = pd.to_numeric(rows[column], errors="raise")
        if not np.isfinite(rows[column].to_numpy(dtype=float)).all():
            raise ValueError(f"{column} must contain finite values before averaging")
    if rows[lower].gt(rows[upper]).any():
        raise ValueError("Found crossed interval(s) before averaging")
    # Validate targets before checking identity, so invalid values never pass
    # silently through a mean or become misleading missing observations.
    rows["target"] = pd.to_numeric(rows["target"], errors="raise")
    if np.isinf(rows["target"].to_numpy(dtype=float)).any():
        raise ValueError("target must contain finite values or missing values")
    grouped = rows.groupby(keys, sort=False, dropna=False)
    if grouped["_seed"].nunique().ne(len(seeds)).any():
        raise ValueError("Missing seed predictions: every observation must have the same complete seed set")
    for column in identity:
        if grouped[column].nunique(dropna=False).gt(1).any():
            raise ValueError(f"{column} differs across seeds for the same observation")
    records = []
    for (dataset, csv_row), group in grouped:
        records.append({
            "dataset": dataset, "csv_row": csv_row,
            **{column: group[column].iloc[0] for column in identity},
            **{column: float(group[column].mean()) for column in columns},
            "source_seed_count": len(seeds),
            "_source_input_rows": group["_input_row"].astype(int).tolist(),
        })
    result = pd.DataFrame(records)
    if point_only:
        result[lower], result[upper] = np.nan, np.nan
    result["_input_row"] = np.arange(len(result))
    return result, {
        "kind": "arithmetic_mean_across_seeds",
        "seeds": seeds,
        "n_runs": len(seeds),
        "matching_key": ["dataset", "model", "csv_row"] if "model" in rows else keys,
        "averaged_columns": columns,
        "interpretation": (
            "Mean saved point predictions for each observation; no baseline intervals supplied. No averaging across users or dates."
            if point_only else "Mean saved endpoints for each observation; not newly calibrated ensemble intervals. No averaging across users or dates."
        ),
    }


def prepare_predictions(
    frame: pd.DataFrame,
    *,
    stage: str = "mccp_after",
    dataset: str | None = None,
    seed: str | int | None = None,
    model: str | None = None,
    average_seeds: bool = False,
) -> list[PreparedDataset]:
    """Validate/filter a CSV frame and lay out separate rows within each user.

    Multiple datasets are returned separately. Multiple seeds *within* a
    dataset require an explicit seed selection; this function never combines
    run intervals unless average_seeds is explicitly enabled. Averaging keeps
    observations separate and requires identical targets/IDs across runs.
    """
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}; choose from {', '.join(STAGES)}")
    lower_column, upper_column, _ = STAGES[stage]
    required = {"dataset", "csv_row", "user_code", "target"}
    if stage != "baseline" or "baseline" not in frame:
        required.update([lower_column, upper_column])
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")
    rows = frame.copy()
    rows["_input_row"] = np.arange(len(rows))
    if rows["dataset"].isna().any():
        raise ValueError("dataset must be present on every row")
    rows["dataset"] = rows["dataset"].astype(str)
    if dataset is not None:
        rows = rows.loc[rows["dataset"].eq(str(dataset))].copy()
        if rows.empty:
            raise ValueError(f"No predictions for dataset {dataset!r}")
    if rows.empty:
        raise ValueError("The predictions CSV contains no rows")
    if "model" in rows:
        if rows["model"].isna().any():
            raise ValueError("model must be present on every row")
        rows["model"] = rows["model"].astype(str)
        if model is not None:
            rows = rows.loc[rows["model"].eq(str(model))].copy()
            if rows.empty:
                raise ValueError(f"No predictions for model {model!r}")
        if rows["model"].nunique() > 1:
            raise ValueError("CSV contains multiple models; select one with --model")
    elif model is not None:
        raise ValueError("--model requires a model column in the predictions CSV")
    if average_seeds and seed is not None:
        raise ValueError("--average-seeds cannot be combined with --seed")
    aggregation = None
    if "seed" in rows:
        if rows["seed"].isna().any():
            raise ValueError(
                "seed must be present on every row when the seed column exists"
            )
        rows["_seed"] = rows["seed"].map(_seed_string)
        if seed is not None:
            selected_seed = _seed_string(seed)
            rows = rows.loc[rows["_seed"].eq(selected_seed)].copy()
            if rows.empty:
                raise ValueError(f"No predictions for seed {selected_seed!r}")
        for name, group in rows.groupby("dataset", sort=True):
            if not average_seeds and group["_seed"].nunique() > 1:
                raise ValueError(
                    f"Dataset {name!r} contains multiple seeds; select one with --seed. "
                    "Use --average-seeds to explicitly average matched observations across runs."
                )
    elif seed is not None:
        raise ValueError("--seed requires a seed column in the predictions CSV")
    _validate_stage_bounds(rows, stage)
    _validate_interval_levels(rows)
    if average_seeds:
        rows, aggregation = _average_seed_predictions(rows, stage)

    if "feature_set" in rows:
        for name, group in rows.groupby("dataset", sort=True):
            if group["feature_set"].nunique() > 1:
                raise ValueError(
                    f"Dataset {name!r} contains multiple feature_set values; "
                    "supply predictions.csv from one feature-set run."
                )

    if rows["user_code"].isna().any():
        raise ValueError("user_code must be present on every row")
    for column in ("csv_row", "target", lower_column, upper_column):
        try:
            rows[column] = pd.to_numeric(rows[column], errors="raise")
        except (ValueError, TypeError) as error:
            raise ValueError(f"{column} must be numeric") from error
    for column in ("csv_row",):
        if not np.isfinite(rows[column].to_numpy(dtype=float)).all():
            raise ValueError(f"{column} must contain finite values on every row")
    if np.isinf(rows["target"].to_numpy(dtype=float)).any():
        raise ValueError("target must contain finite values or missing values")
    rows["_lower"] = rows[lower_column].astype(float)
    rows["_upper"] = rows[upper_column].astype(float)
    _validate_stage_bounds(rows, stage)
    if "target_imputed" in rows:
        flags = _imputation_flags(rows["target_imputed"])
        rows["_provenance_known"] = flags.notna()
        rows["_imputed"] = flags.fillna(False).astype(bool)
    else:
        rows["_provenance_known"] = False
        rows["_imputed"] = False
    rows["_target_present"] = rows["target"].notna()
    rows["_inside"] = (
        rows["_target_present"]
        & rows["target"].ge(rows["_lower"])
        & rows["target"].le(rows["_upper"])
    )
    ordering = "csv_row, then original CSV order"
    sort_columns = ["csv_row", "_input_row"]
    if "effectiveDatetime" in rows:
        rows["_datetime"] = pd.to_datetime(
            rows["effectiveDatetime"], errors="coerce", utc=True, format="mixed"
        )
        supplied_time = rows["effectiveDatetime"].notna() & rows[
            "effectiveDatetime"
        ].astype(str).str.strip().ne("")
        if (supplied_time & rows["_datetime"].isna()).any():
            raise ValueError("effectiveDatetime contains an invalid nonempty timestamp")
        sort_columns.insert(0, "_datetime")
        ordering = (
            "effectiveDatetime (missing last), then csv_row, then original CSV order"
        )

    prepared = []
    for name, group in rows.groupby("dataset", sort=True):
        # Factorized runner codes sort numerically; arbitrary code strings sort
        # lexically. These source codes are never printed in the figure.
        codes = group["user_code"].drop_duplicates().tolist()
        numeric_codes = pd.to_numeric(pd.Series(codes), errors="coerce")
        if numeric_codes.notna().all():
            codes.sort(key=lambda value: (float(value), str(value)))
        else:
            codes.sort(key=str)
        user_rows = []
        for index, code in enumerate(codes):
            user = (
                group.loc[group["user_code"].eq(code)]
                .sort_values(sort_columns, kind="stable", na_position="last")
                .copy()
            )
            user["_user_id"] = f"ID_{index + 1}"
            user["_user_index"] = index
            user["_x"] = (
                np.linspace(index - 0.34, index + 0.34, len(user))
                if len(user) > 1
                else np.array([float(index)])
            )
            user_rows.append(user)
        run_seed = group["_seed"].iloc[0] if "_seed" in group else None
        prepared.append(
            PreparedDataset(
                dataset=name,
                rows=pd.concat(user_rows, ignore_index=True),
                stage=stage,
                seed=run_seed,
                target_provenance_known=bool(group["_provenance_known"].all()),
                ordering=ordering,
                model=str(group["model"].iloc[0]) if "model" in group else None,
                aggregation=aggregation,
            )
        )
    return prepared


def _filename_component(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "dataset"
    if safe != value:
        safe += "_" + hashlib.sha256(value.encode()).hexdigest()[:8]
    return safe


def _marker_data(
    prepared, show_imputed, baseline_misprediction, baseline_error_tolerance
):
    if baseline_misprediction not in {"error", "interval"}:
        raise ValueError("baseline_misprediction must be 'error' or 'interval'")
    if not np.isfinite(baseline_error_tolerance) or baseline_error_tolerance < 0:
        raise ValueError("baseline_error_tolerance must be finite and nonnegative")
    rows = prepared.rows
    eligible = rows["_target_present"] & (~rows["_imputed"] | show_imputed)
    inside = rows["_inside"]
    prediction = None
    criterion = {"kind": "interval_miscoverage"}
    if prepared.stage == "baseline":
        if "baseline" in rows:
            try:
                prediction = pd.to_numeric(rows["baseline"], errors="raise").to_numpy(
                    dtype=float
                )
            except (ValueError, TypeError) as error:
                raise ValueError("baseline predictions must be numeric") from error
            source = "baseline"
        else:
            prediction = (rows["_lower"].to_numpy() + rows["_upper"].to_numpy()) / 2
            source = "midpoint_of_baseline_bounds"
        if not np.isfinite(prediction).all():
            raise ValueError("baseline predictions must be finite")
        if baseline_misprediction == "error":
            inside = pd.Series(
                np.abs(rows["target"].to_numpy() - prediction)
                <= baseline_error_tolerance,
                index=rows.index,
            )
            criterion = {
                "kind": "absolute_error",
                "tolerance": baseline_error_tolerance,
                "prediction_column": source,
            }
        else:
            if not np.isfinite(rows[["_lower", "_upper"]].to_numpy(dtype=float)).all():
                raise ValueError("Baseline interval miscoverage requires saved finite baseline intervals; use the error criterion for point-only predictions")
            criterion["prediction_column"] = source
    return eligible, inside, prediction, criterion


def _metadata(
    prepared,
    show_imputed,
    *,
    baseline_misprediction="error",
    baseline_error_tolerance=5.0,
):
    rows = prepared.rows
    eligible, inside, _, criterion = _marker_data(
        prepared, show_imputed, baseline_misprediction, baseline_error_tolerance
    )
    observed = rows["_target_present"] & ~rows["_imputed"] & rows["_provenance_known"]
    unknown = rows["_target_present"] & ~rows["_provenance_known"]
    imputed = rows["_imputed"] & rows["_target_present"]
    outside = eligible & ~inside
    users = []
    for label, user in rows.groupby("_user_id", sort=False):
        entry = {
            "label": label,
            "rows": len(user),
            "csv_rows": user["csv_row"].tolist(),
            "source_csv_row_indices": user["_input_row"].tolist(),
        }
        if prepared.aggregation is not None:
            entry["source_prediction_row_indices_by_csv_row"] = [
                {"csv_row": row["csv_row"], "input_row_indices": row["_source_input_rows"]}
                for row in user[["csv_row", "_source_input_rows"]].to_dict("records")
            ]
        try:
            numeric = float(user["user_code"].iloc[0])
            if np.isfinite(numeric):
                entry["user_code"] = int(numeric) if numeric.is_integer() else numeric
        except (TypeError, ValueError):
            pass
        users.append(entry)
    lower_column, upper_column, _ = STAGES[prepared.stage]
    baseline = prepared.stage == "baseline"
    bounds_available = np.isfinite(rows[["_lower", "_upper"]].to_numpy(dtype=float)).all()
    quantiles = {"lower": 0.05, "upper": 0.95}
    lower_quantile, upper_quantile = BASE_QUANTILE_COLUMNS
    if lower_quantile in rows and rows[lower_quantile].notna().any():
        quantiles = {"lower": float(rows[lower_quantile].iloc[0]),
                     "upper": float(rows[upper_quantile].iloc[0])}
    nominal_coverage = {}
    if "nominal_coverage" in rows and rows["nominal_coverage"].notna().any():
        nominal_coverage["nominal_coverage"] = float(rows["nominal_coverage"].iloc[0])
    return {
        "dataset": prepared.dataset,
        "stage": prepared.stage,
        "seed": prepared.seed,
        "model": prepared.model,
        "feature_set": (
            str(rows["feature_set"].dropna().iloc[0])
            if "feature_set" in rows and rows["feature_set"].notna().any()
            else None
        ),
        "plot_kind": "baseline_prediction_line" if baseline else "prediction_interval",
        "nominal_quantiles": quantiles if bounds_available else None,
        **nominal_coverage,
        "cqr_calibrated": prepared.stage == "mccp_after" and prepared.aggregation is None,
        "source_intervals_cqr_calibrated": prepared.stage == "mccp_after",
        "bounds_columns": {"lower": lower_column, "upper": upper_column} if bounds_available else None,
        "baseline_intervals_available": bool(bounds_available) if baseline else None,
        "intervals_shown": not baseline,
        "bounds_range": {
            "lower_min": float(rows["_lower"].min()),
            "lower_max": float(rows["_lower"].max()),
            "upper_min": float(rows["_upper"].min()),
            "upper_max": float(rows["_upper"].max()),
        } if bounds_available else None,
        "marker_criterion": criterion,
        "baseline_misprediction": baseline_misprediction if baseline else None,
        "baseline_error_tolerance": baseline_error_tolerance if baseline else None,
        "target_provenance": (
            "observed/imputed flags supplied"
            if prepared.target_provenance_known
            else "supplied targets; observation status partly or entirely unknown"
        ),
        "counts": {
            "predictions": len(rows),
            "intervals": len(rows) if bounds_available else 0,
            "users": len(users),
            "supplied_targets": int(rows["_target_present"].sum()),
            "missing_targets": int((~rows["_target_present"]).sum()),
            "observed_targets": (
                int(observed.sum()) if rows["_provenance_known"].any() else None
            ),
            "imputed_targets": (
                int(imputed.sum()) if rows["_provenance_known"].any() else None
            ),
            "unknown_provenance_targets": int(unknown.sum()),
            "eligible_targets_inside": int((eligible & inside).sum()),
            "eligible_targets_outside": int(outside.sum()),
            "inside_crosses": 0,
            "inside_dots": int((eligible & inside).sum()),
            "outside_crosses": int(outside.sum()),
            "imputed_circles": int((eligible & inside & imputed).sum()),
            "imputed_outside_crosses": int((outside & imputed).sum()),
        },
        "eligible_target_accuracy": (
            float(inside[eligible].mean()) if eligible.any() else None
        ),
        "coverage_includes_endpoints": True,
        "imputed_targets_shown": show_imputed,
        "ordering_within_user": prepared.ordering,
        "aggregation": prepared.aggregation or "none; every supplied row retains its original predictions",
        "source_csv_row_indices_kind": (
            "zero-based rows in averaged frame before dataset split; original input rows are separately recorded"
            if prepared.aggregation else "zero-based rows in original input CSV"
        ),
        "continuous_across_users": True,
        "connection_note": "Segments between successive users are visual connectors, not additional observations",
        "users": users,
    }


def render_dataset(
    prepared,
    output_dir,
    *,
    show_imputed=False,
    dpi=300,
    baseline_misprediction="error",
    baseline_error_tolerance=5.0,
    ylabel="stress_index",
    nominal_coverage=None,
    ylim=None,
    legend_fontsize=DEFAULT_LEGEND_FONTSIZE,
):
    """Save continuous prediction curves with covered dots and outside crosses."""
    if dpi < 1:
        raise ValueError("dpi must be positive")
    nominal_coverage = _validate_nominal_coverage(nominal_coverage)
    ylim = _validate_ylim(ylim)
    legend_fontsize = _validate_legend_fontsize(legend_fontsize)
    rows = prepared.rows
    eligible, inside, prediction, _ = _marker_data(
        prepared, show_imputed, baseline_misprediction, baseline_error_tolerance
    )
    metadata = _metadata(
        prepared,
        show_imputed,
        baseline_misprediction=baseline_misprediction,
        baseline_error_tolerance=baseline_error_tolerance,
    )
    metadata["ylabel"] = ylabel
    metadata["legend_fontsize"] = legend_fontsize
    if nominal_coverage is not None:
        metadata["nominal_coverage"] = nominal_coverage
        metadata["nominal_quantiles"] = None
        metadata["nominal_coverage_interpretation"] = (
            "Caller-supplied requested confidence for source interval calibration, "
            "not an empirical coverage estimate. Seed-averaged bounds remain "
            "descriptive and are not recalibrated ensemble intervals. Baseline "
            "point plots make no interval-coverage claim."
        )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{_filename_component(prepared.dataset)}_{prepared.stage}"
    if prepared.model is not None:
        stem = f"{_filename_component(prepared.dataset)}_{_filename_component(prepared.model)}_{prepared.stage}"
    if prepared.seed is not None:
        stem += f"_seed_{_filename_component(prepared.seed)}"
    if prepared.aggregation is not None:
        stem += f"_mean_{prepared.aggregation['n_runs']}_runs"
    paths = {
        extension: output_dir / f"{stem}.{extension}"
        for extension in ("png", "pdf", "json")
    }
    user_count = metadata["counts"]["users"]
    upper_color, lower_color, shade_color, green, red = (
        "#ff7f0e",
        "#1f77b4",
        "#72a6cf",
        "#2ca02c",
        "#d62728",
    )
    baseline = prepared.stage == "baseline"
    x = rows["_x"].to_numpy(dtype=float)
    line_x = x if len(x) > 1 else np.array([x[0] - 0.16, x[0] + 0.16])
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 12,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    ):
        fig, ax = plt.subplots(figsize=(min(22, max(11, user_count * 0.48)), 6))
        try:
            fig.subplots_adjust(left=0.085, right=0.985, top=0.88, bottom=0.14)
            if baseline:
                line_y = prediction if len(x) > 1 else np.repeat(prediction, 2)
                ax.plot(line_x, line_y, color=lower_color, linewidth=1.4, zorder=2)
                handles = [
                    Line2D(
                        [],
                        [],
                        color=lower_color,
                        linewidth=1.4,
                        label="Baseline prediction",
                    )
                ]
            else:
                lower = rows["_lower"].to_numpy(dtype=float)
                upper = rows["_upper"].to_numpy(dtype=float)
                if len(x) == 1:
                    lower, upper = np.repeat(lower, 2), np.repeat(upper, 2)
                ax.fill_between(
                    line_x,
                    lower,
                    upper,
                    color=shade_color,
                    alpha=0.22,
                    linewidth=0,
                    zorder=1,
                )
                ax.plot(
                    line_x,
                    upper,
                    linestyle="--",
                    color=upper_color,
                    linewidth=1.25,
                    zorder=2,
                )
                ax.plot(
                    line_x,
                    lower,
                    linestyle="--",
                    color=lower_color,
                    linewidth=1.25,
                    zorder=2,
                )
                if nominal_coverage is not None:
                    percentage = f"{nominal_coverage * 100:g}%"
                    upper_label = f"Upper interval bound ({percentage})"
                    lower_label = f"Lower interval bound ({percentage})"
                else:
                    quantiles = metadata["nominal_quantiles"]
                    upper_label = f"Upper predicted quantile ({quantiles['upper'] * 100:g}%)"
                    lower_label = f"Lower predicted quantile ({quantiles['lower'] * 100:g}%)"
                handles = [
                    Line2D(
                        [], [], color=upper_color, linestyle="--", label=upper_label
                    ),
                    Line2D(
                        [], [], color=lower_color, linestyle="--", label=lower_label
                    ),
                    Patch(facecolor=shade_color, alpha=0.22, label="Uncertainty band"),
                ]
            selected = rows.loc[eligible & inside]
            ax.scatter(
                selected["_x"],
                selected["target"],
                marker="o",
                color=green,
                s=25,
                linewidths=0,
                zorder=3,
            )
            handles.append(
                Line2D(
                    [], [], color=green, marker="o", linestyle="none", label="covered"
                )
            )
            selected = rows.loc[eligible & ~inside]
            ax.scatter(
                selected["_x"],
                selected["target"],
                marker="x",
                color=red,
                s=30,
                linewidths=1.3,
                zorder=4,
            )
            handles.append(
                Line2D(
                    [],
                    [],
                    color=red,
                    marker="x",
                    linestyle="none",
                    label="out of coverage",
                )
            )
            labels = rows.drop_duplicates("_user_id")["_user_id"].tolist()
            ax.set_xticks(
                np.arange(user_count),
                labels,
                rotation=45 if user_count > 12 else 0,
                ha="right" if user_count > 12 else "center",
            )
            ax.set_xlim(-0.55, user_count - 0.45)
            ax.set_ylabel(ylabel)
            if ylim is not None:
                ax.set_ylim(*ylim)
                metadata["ylim"] = [float(value) for value in ax.get_ylim()]
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#d7dce2", linewidth=0.6, alpha=0.7)
            ax.spines[["top", "right"]].set_visible(False)
            legend = fig.legend(
                handles=handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.99),
                ncol=2,
                frameon=False,
                fontsize=legend_fontsize,
            )
            fig.canvas.draw()
            legend_bottom = legend.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted()).y0
            plot_top = min(0.88, legend_bottom - 0.03)
            if plot_top <= 0.25:
                raise ValueError("legend_fontsize is too large for the plot height")
            fig.subplots_adjust(top=plot_top)
            fig.savefig(paths["png"], dpi=dpi, facecolor="white")
            fig.savefig(
                paths["pdf"],
                facecolor="white",
                metadata={
                    "Title": f"{prepared.dataset} {prepared.stage}",
                    "Subject": "Row-level stress predictions; covered dots and out-of-coverage crosses",
                },
            )
        finally:
            plt.close(fig)
    if prepared.aggregation is not None:
        paths["csv"] = output_dir / f"{stem}.csv"
        rows[[col for col in rows if not col.startswith("_")]].to_csv(paths["csv"], index=False)
    paths["json"].write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return paths


def _read_predictions(input_csv):
    """Read legacy CSV or strict, flat JSON records without changing row order."""
    path = Path(input_csv)
    if path.suffix.lower() != ".json":
        return pd.read_csv(path, low_memory=False)

    def reject_constant(value):
        raise ValueError(f"Nonstandard JSON constant {value!r}; use null for missing values")

    try:
        payload = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
    except ValueError as error:
        raise ValueError(f"Invalid predictions JSON: {error}") from error
    columns = None
    if isinstance(payload, dict):
        if "predictions" not in payload:
            raise ValueError("Predictions JSON object must contain a predictions array")
        if "schema_version" in payload and (type(payload["schema_version"]) is not int or payload["schema_version"] != 1):
            raise ValueError("Unsupported predictions JSON schema_version; expected 1")
        columns = payload.get("columns")
        if columns is not None and (not isinstance(columns, list)
                or not all(isinstance(value, str) for value in columns)
                or len(columns) != len(set(columns))):
            raise ValueError("Predictions JSON columns must be a list of distinct strings")
        records = payload["predictions"]
    else:
        records = payload
    if not isinstance(records, list) or not records or not all(isinstance(row, dict) for row in records):
        raise ValueError("JSON predictions must be a nonempty array of flat row objects")
    for row in records:
        if columns is not None and set(row) - set(columns):
            raise ValueError("JSON prediction row contains fields absent from columns")
        if any(isinstance(value, (list, dict)) for value in row.values()):
            raise ValueError("JSON prediction rows must contain scalar values or null")
        if any(isinstance(value, float) and not np.isfinite(value) for value in row.values()):
            raise ValueError("JSON numeric values must be finite; use null for missing values")
    return pd.DataFrame.from_records(records, columns=columns)


def plot_predictions(
    input_csv: str | Path,
    output_dir: str | Path,
    *,
    stage: str = "mccp_after",
    dataset: str | None = None,
    seed: str | int | None = None,
    model: str | None = None,
    average_seeds: bool = False,
    show_imputed: bool = False,
    dpi: int = 300,
    baseline_misprediction: str = "error",
    baseline_error_tolerance: float = 5.0,
    ylabel: str = "stress_index",
    nominal_coverage: float | None = None,
    ylim: tuple[float, float] | None = None,
    legend_fontsize: float = DEFAULT_LEGEND_FONTSIZE,
) -> list[dict[str, Path]]:
    """Read saved predictions and write one figure/sidecar per dataset."""
    nominal_coverage = _validate_nominal_coverage(nominal_coverage)
    ylim = _validate_ylim(ylim)
    legend_fontsize = _validate_legend_fontsize(legend_fontsize)
    prepared = prepare_predictions(
        _read_predictions(input_csv), stage=stage, dataset=dataset, seed=seed,
        model=model, average_seeds=average_seeds,
    )
    outputs = [
        render_dataset(
            item,
            output_dir,
            show_imputed=show_imputed,
            dpi=dpi,
            baseline_misprediction=baseline_misprediction,
            baseline_error_tolerance=baseline_error_tolerance,
            ylabel=ylabel,
            nominal_coverage=nominal_coverage,
            ylim=ylim,
            legend_fontsize=legend_fontsize,
        )
        for item in prepared
    ]
    source = {"path": str(Path(input_csv).resolve()), "sha256": hashlib.sha256(Path(input_csv).read_bytes()).hexdigest()}
    for paths in outputs:
        sidecar = json.loads(paths["json"].read_text())
        sidecar["input_csv"] = source
        if Path(input_csv).suffix.lower() == ".json":
            sidecar["input_format"] = "json"
        paths["json"].write_text(json.dumps(sidecar, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return outputs


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input_csv", type=Path, help="Saved per-row predictions.csv or predictions.json")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("prediction_interval_plots")
    )
    parser.add_argument("--stage", choices=STAGES, default="mccp_after")
    parser.add_argument(
        "--dataset",
        help="Plot one dataset; by default produce separate files for every dataset",
    )
    parser.add_argument(
        "--seed", help="Select one run when the predictions contain multiple seeds"
    )
    parser.add_argument("--model", help="Select one model when the CSV contains multiple models")
    parser.add_argument(
        "--ylabel", default="stress_index", help="Target label for the vertical axis"
    )
    parser.add_argument(
        "--nominal-coverage", type=float,
        help="Requested source interval-calibration confidence, e.g. 0.85; use coverage labels instead of quantile labels",
    )
    parser.add_argument(
        "--ylim", nargs=2, type=float, metavar=("LOW", "HIGH"),
        help="Fix the displayed y-axis limits; defaults to automatic limits",
    )
    parser.add_argument(
        "--average-seeds", action="store_true",
        help="Average matched per-observation endpoints across all seeds; descriptive mean intervals, not recalibrated ensemble bounds",
    )
    parser.add_argument(
        "--show-imputed",
        action="store_true",
        help="Include flagged imputed targets as covered dots or outside crosses; default: omit them",
    )
    parser.add_argument(
        "--baseline-misprediction",
        choices=["error", "interval"],
        default="error",
        help="Baseline crosses: absolute-error threshold (default) or outside original bounds",
    )
    parser.add_argument(
        "--baseline-error-tolerance",
        type=float,
        default=5.0,
        help="Stress-index absolute-error tolerance for baseline crosses (default: 5)",
    )
    parser.add_argument(
        "--dpi", type=int, default=300, help="PNG resolution (default: 300)"
    )
    parser.add_argument(
        "--legend-fontsize", type=float, default=DEFAULT_LEGEND_FONTSIZE,
        help="Legend text size in points (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    try:
        args.nominal_coverage = _validate_nominal_coverage(args.nominal_coverage)
        args.ylim = _validate_ylim(args.ylim)
        args.legend_fontsize = _validate_legend_fontsize(args.legend_fontsize)
    except ValueError as error:
        parser.error(str(error))
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        outputs = plot_predictions(
            args.input_csv,
            args.output_dir,
            stage=args.stage,
            dataset=args.dataset,
            seed=args.seed,
            model=args.model,
            average_seeds=args.average_seeds,
            show_imputed=args.show_imputed,
            dpi=args.dpi,
            baseline_misprediction=args.baseline_misprediction,
            baseline_error_tolerance=args.baseline_error_tolerance,
            ylabel=args.ylabel,
            nominal_coverage=args.nominal_coverage,
            ylim=args.ylim,
            legend_fontsize=args.legend_fontsize,
        )
    except (ValueError, OSError) as error:
        raise SystemExit(str(error)) from error
    for paths in outputs:
        print("Saved " + ", ".join(str(path) for path in paths.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
