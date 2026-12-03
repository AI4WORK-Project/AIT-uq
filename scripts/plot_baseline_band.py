#!/usr/bin/env python3
"""Plot mean baseline predictions with an Acc@5 absolute-error tolerance band.

The light-blue band is the mean prediction +/- five stress-index units.
Targets within the band, including its endpoints, satisfy Acc@5. This fixed
tolerance band has no probabilistic coverage guarantee. Nothing is averaged
across dates or people. Input and user layout match the main interval plotter.
Covered targets are green dots; targets outside the band are red crosses.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from scripts import plot_prediction_intervals as intervals


BAND_COLOR = "#cfe4f5"
BAND_ALPHA = .65


def _positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _tolerance(value):
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError("baseline_error_tolerance must be finite and nonnegative")
    return value


def prepare_baseline_bands(frame, *, dataset=None, model=None, baseline_error_tolerance=5.):
    """Average matched baseline runs and add fixed absolute-error bounds."""
    tolerance = _tolerance(baseline_error_tolerance)
    source = frame.copy()
    source["_baseline_source_row"] = np.arange(len(source))
    missing = {"baseline", "seed"} - set(source)
    if missing:
        raise ValueError(f"Missing required baseline columns: {', '.join(sorted(missing))}")
    if dataset is not None and "dataset" in source:
        source = source.loc[source.dataset.astype(str).eq(str(dataset))].copy()
    if model is not None:
        if "model" not in source:
            raise ValueError("--model requires a model column")
        source = source.loc[source.model.astype(str).eq(str(model))].copy()
    if source.empty:
        raise ValueError("No predictions match the selected dataset/model")
    # The mean prediction uses the saved baseline column only, including
    # when the input also carries unrelated neural or calibrated bounds.
    source = source.drop(columns=["baseline_lower", "baseline_upper"], errors="ignore")
    groups = source.groupby("model", sort=True, dropna=False) if "model" in source else [(None, source)]
    prepared = []
    for name, group in groups:
        items = intervals.prepare_predictions(group, stage="baseline", average_seeds=True)
        source_indices = group["_baseline_source_row"].to_numpy(int)
        for item in items:
            rows = item.rows.copy()
            rows["_source_input_rows"] = rows["_source_input_rows"].map(
                lambda indices: [int(source_indices[index]) for index in indices])
            rows["baseline_mean"] = rows.baseline.to_numpy(float)
            rows["n_runs"] = int(item.aggregation["n_runs"])
            rows["band_lower"] = rows.baseline_mean - tolerance
            rows["band_upper"] = rows.baseline_mean + tolerance
            prepared.append(replace(item, rows=rows))
    return prepared


def render_baseline_band(prepared, output_dir, *, legend_fontsize=intervals.DEFAULT_LEGEND_FONTSIZE,
                         show_imputed=False, baseline_error_tolerance=5., ylabel="stress_index",
                         ylim=None, dpi=300):
    """Save the mean line, Acc@5 band, covered dots and misprediction crosses."""
    tolerance = _tolerance(baseline_error_tolerance)
    legend_fontsize = _positive(legend_fontsize, "legend_fontsize")
    if dpi < 1:
        raise ValueError("dpi must be positive")
    ylim = intervals._validate_ylim(ylim)
    rows = prepared.rows.copy()
    rows["band_lower"] = rows.baseline_mean - tolerance
    rows["band_upper"] = rows.baseline_mean + tolerance
    eligible, inside, prediction, _ = intervals._marker_data(
        prepared, show_imputed, "error", tolerance)
    metadata = intervals._metadata(prepared, show_imputed,
        baseline_misprediction="error", baseline_error_tolerance=tolerance)
    metadata.update(plot_kind="baseline_accuracy_tolerance_band", band_shown=True,
        prediction_interval=False, conformal_calibration=False,
        band={"definition": "baseline_mean +/- absolute_error_tolerance",
              "metric": f"Acc@{tolerance:g}", "absolute_error_tolerance": tolerance,
              "total_width": 2 * tolerance, "includes_endpoints": True,
              "color": BAND_COLOR, "alpha": BAND_ALPHA,
              "interpretation": "Fixed absolute-error tolerance around the mean prediction; no probabilistic coverage guarantee."},
        legend_fontsize=legend_fontsize, ylabel=ylabel)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    stem = intervals._filename_component(prepared.dataset)
    if prepared.model is not None:
        stem += "_" + intervals._filename_component(prepared.model)
    stem += f"_baseline_band_mean_{prepared.aggregation['n_runs']}_runs"
    paths = {kind: output / f"{stem}.{kind}" for kind in ["png", "pdf", "csv", "json"]}
    x = rows._x.to_numpy(float)
    lo, hi = rows.band_lower.to_numpy(float), rows.band_upper.to_numpy(float)
    if len(x) == 1:
        x = np.array([x[0] - .16, x[0] + .16])
        prediction, lo, hi = (np.repeat(value, 2) for value in [prediction, lo, hi])
    n_users = int(rows._user_id.nunique())
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.labelsize": 12, "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(min(22, max(11, n_users * .48)), 6))
        try:
            fig.subplots_adjust(left=.085, right=.985, top=.84, bottom=.14)
            ax.fill_between(x, lo, hi, color=BAND_COLOR, alpha=BAND_ALPHA, linewidth=0, zorder=1)
            ax.plot(x, prediction, color="#1f77b4", linewidth=1.4, zorder=2)
            selected = rows.loc[eligible & inside]
            ax.scatter(selected._x, selected.target, color="#2ca02c", marker="o",
                       s=25, linewidths=0, zorder=3)
            selected = rows.loc[eligible & ~inside]
            ax.scatter(selected._x, selected.target, color="#d62728", marker="x",
                       s=30, linewidths=1.3, zorder=4)
            labels = rows.drop_duplicates("_user_id")._user_id.tolist()
            ax.set_xticks(np.arange(n_users), labels, rotation=45 if n_users > 12 else 0,
                          ha="right" if n_users > 12 else "center")
            ax.set_xlim(-.55, n_users - .45)
            ax.set_ylabel(ylabel)
            if ylim is not None:
                ax.set_ylim(*ylim)
                metadata["ylim"] = list(ylim)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#d7dce2", linewidth=.6, alpha=.7)
            ax.spines[["top", "right"]].set_visible(False)
            handles = [
                Line2D([], [], color="#1f77b4", linewidth=1.4, label="Mean baseline prediction"),
                Patch(facecolor=BAND_COLOR, alpha=BAND_ALPHA,
                      label=f"Acc@{tolerance:g} band (mean ± {tolerance:g})"),
                Line2D([], [], color="#2ca02c", marker="o", linestyle="none",
                       label="covered"),
                Line2D([], [], color="#d62728", marker="x", linestyle="none",
                       label=f"absolute error > {tolerance:g}"),
            ]
            legend = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .99),
                                ncol=2, frameon=False, fontsize=legend_fontsize)
            fig.canvas.draw()
            legend_bottom = legend.get_window_extent(fig.canvas.get_renderer()).transformed(
                fig.transFigure.inverted()).y0
            plot_top = min(.88, legend_bottom - .03)
            if plot_top <= .25:
                raise ValueError("legend_fontsize is too large for the plot height")
            fig.subplots_adjust(top=plot_top)
            fig.savefig(paths["png"], dpi=dpi, facecolor="white")
            fig.savefig(paths["pdf"], facecolor="white")
        finally:
            plt.close(fig)
    rows[[name for name in rows if not name.startswith("_")]].to_csv(paths["csv"], index=False)
    paths["json"].write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return paths


def plot_baseline_band(input_csv, output_dir, *, dataset=None, model=None,
                       legend_fontsize=intervals.DEFAULT_LEGEND_FONTSIZE, show_imputed=False, baseline_error_tolerance=5.,
                       ylabel="stress_index", ylim=None, dpi=300):
    prepared = prepare_baseline_bands(intervals._read_predictions(input_csv),
        dataset=dataset, model=model, baseline_error_tolerance=baseline_error_tolerance)
    source = {"path": str(Path(input_csv).resolve()),
              "sha256": hashlib.sha256(Path(input_csv).read_bytes()).hexdigest()}
    paths = []
    for item in prepared:
        files = render_baseline_band(item, output_dir,
            legend_fontsize=legend_fontsize, show_imputed=show_imputed,
            baseline_error_tolerance=baseline_error_tolerance, ylabel=ylabel, ylim=ylim, dpi=dpi)
        metadata = json.loads(files["json"].read_text())
        metadata["input_csv"] = source
        metadata["input_format"] = "json" if Path(input_csv).suffix.lower() == ".json" else "csv"
        files["json"].write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        paths.append(files)
    return paths


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path, help="Prediction CSV or JSON with baseline and seed columns")
    parser.add_argument("--output-dir", type=Path, default=Path("baseline_band_plots"))
    parser.add_argument("--dataset")
    parser.add_argument("--model", help="Model filter; omitted means one plot for every model")
    parser.add_argument("--legend-fontsize", type=float, default=intervals.DEFAULT_LEGEND_FONTSIZE,
                        help="Legend size in points, aligned with the interval plotter (default: %(default)s)")
    parser.add_argument("--show-imputed", action="store_true")
    parser.add_argument("--baseline-error-tolerance", type=float, default=5.,
                        help="Band half-width and absolute-error threshold (default: 5, Acc@5)")
    parser.add_argument("--ylabel", default="stress_index")
    parser.add_argument("--ylim", type=float, nargs=2, metavar=("LOW", "HIGH"))
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args(argv)


def main(argv=None):
    args = vars(parse_args(argv))
    for paths in plot_baseline_band(**args):
        print("Saved " + ", ".join(str(path) for path in paths.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
