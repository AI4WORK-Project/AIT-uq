"""Shared chronological, training-only protocol for the completed-data comparison."""

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import RFECV
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer
from threadpoolctl import threadpool_limits

from healthcare.artifacts import save_artifacts, save_calibrated_artifacts
from healthcare.data import (
    REPO_ROOT,
    dataset_metadata,
    labelled_data,
    load_dataset,
    runtime_metadata,
)
from healthcare.metrics import build_id_index, minimum_calibration_rows, personal_metrics
from healthcare.metrics import METRICS
from healthcare.quantiles import DEFAULT_ALPHA, model_quantile_levels
from mccp_lib.models.regression import make_regressor


CANDIDATE_FEATURES = {
    "healthcare": ["hr", "minHr", "maxHr", "medianHr", "hrv"],
    "education": [
        "hr",
        "minHr",
        "maxHr",
        "medianHr",
        "hrv",
        "daily_steps",
        "daily_sleep",
    ],
}
MODEL_ORDER = [
    "Random Forest",
    "Extra Trees",
    "Histogram Gradient Boosting",
    "Neural Network",
    "Ridge Regression",
    "Linear Regression",
    "XGBoost",
    "CatBoost",
    "4-Layer-DNN",
    "Shared DNN",
    "ID-aware DNN",
    "Personalised MoE",
]
STAGES = ["baseline", "mc_before", "mccp_after"]


def validate_arguments(args):
    model_quantile_levels(args.alpha)
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Specify one or more distinct fitting seeds")
    if (
        min(args.mc_samples, args.dropout_samples, args.epochs, args.jobs, args.experts)
        < 1
    ):
        raise ValueError("Draw counts, epochs, jobs and experts must be positive")
    if (
        args.mc_samples < 2
        or not 0 < args.calibration_fraction < 1
        or args.balance_weight < 0
    ):
        raise ValueError(
            "Need >=2 bootstrap draws, calibration fraction in (0,1), nonnegative balance weight"
        )
    minimum_calibration_rows(args.alpha)


def chronological_partitions(data, calibration_fraction=0.25):
    """Earliest proper train, then calibration, then latest ceil(20%) per ID."""
    if not 0 < calibration_fraction < 1:
        raise ValueError("calibration_fraction must be in (0,1)")
    roles = [[], [], []]
    for _, group in data.groupby("userId", sort=True):
        positions = group.sort_values(["effectiveDatetime", "csv_row"]).index.to_numpy()
        n_test = max(1, math.ceil(len(positions) * 0.20))
        n_development = len(positions) - n_test
        n_cal = max(1, math.ceil(n_development * calibration_fraction))
        n_train = n_development - n_cal
        if n_train < 2:
            raise ValueError(
                "Each labelled ID needs at least two proper-training observations"
            )
        for role, values in zip(
            roles,
            [
                positions[:n_train],
                positions[n_train:n_development],
                positions[n_development:],
            ],
        ):
            role.extend(values.tolist())
    return tuple(np.array(sorted(role), dtype=int) for role in roles)


def rolling_origin_splits(data):
    """The supplied ML script's four rolling-origin boundaries within each ID."""
    positions_by_user = [
        g.index.to_numpy()
        for _, g in data.reset_index(drop=True).groupby("userId", sort=True)
    ]
    boundaries = np.linspace(0.50, 1.00, 5)
    folds = []
    for fold in range(4):
        train_parts, validation_parts = [], []
        for positions in positions_by_user:
            n = len(positions)
            train_end = max(1, math.floor(n * boundaries[fold]))
            validation_end = min(
                n, max(train_end + 1, math.floor(n * boundaries[fold + 1]))
            )
            if train_end < validation_end:
                train_parts.append(positions[:train_end])
                validation_parts.append(positions[train_end:validation_end])
        if not validation_parts:
            raise ValueError(
                "Too few proper-training rows for rolling-origin validation"
            )
        folds.append((np.concatenate(train_parts), np.concatenate(validation_parts)))
    return folds


@dataclass
class ComparisonContext:
    dataset: str
    raw: pd.DataFrame
    data: pd.DataFrame
    id_index: pd.DataFrame
    features: list
    train: np.ndarray
    cal: np.ndarray
    test: np.ndarray
    folds: list
    metadata: dict

    @property
    def x(self):
        return self.data[self.features]

    @property
    def y(self):
        return self.data.stress_index.to_numpy(dtype=float)

    @property
    def users(self):
        return self.data.user_code.to_numpy(dtype=int)


def prepare_context(dataset, args):
    fixed = getattr(args, "features", None)
    if fixed:
        if len(set(fixed)) != len(fixed):
            raise ValueError("Explicit feature names must be unique")
        allowed = set(CANDIDATE_FEATURES[dataset]) | {"avgHr"}
        if set(fixed) - allowed:
            raise ValueError(
                f"{dataset}: explicit features must be physiological columns {sorted(allowed)}"
            )
    candidates = list(fixed or CANDIDATE_FEATURES[dataset])
    source = getattr(args, "input_files", {}).get(dataset)
    raw = load_dataset(dataset, args.data_dir, features=candidates, path=source)
    data = labelled_data(raw)
    data["effectiveDatetime"] = pd.to_datetime(
        data.effectiveDatetime, errors="raise", format="mixed"
    )
    if (
        data.effectiveDatetime.isna().any()
        or data.duplicated(["userId", "effectiveDatetime"]).any()
    ):
        raise ValueError("Need unique, valid user/date observations")
    if not data.stress_index.between(0, 100).all():
        raise ValueError("stress_index must be in [0,100]")
    index = build_id_index(raw)
    mapping = index.set_index("_raw_user").user_code
    data["user_code"] = data.userId.map(mapping).astype(int)
    data = data.sort_values(["user_code", "effectiveDatetime", "csv_row"]).reset_index(
        drop=True
    )
    train, cal, test = chronological_partitions(data, args.calibration_fraction)
    if getattr(args, "mode", "full") != "train" and len(cal) < minimum_calibration_rows(args.alpha):
        raise ValueError("Too few pooled calibration observations")
    development = data.iloc[train].reset_index(drop=True)
    folds = rolling_origin_splits(development)
    # Exact duplicate removal and Ridge RFECV mirror the supplied ML script,
    # restricted to proper-training rows and physiological candidates.
    retained, duplicate, curve = [], {}, []
    if fixed:
        selected = list(fixed)
        ranking = dict.fromkeys(selected, 1)
    else:
        for feature in candidates:
            for existing in retained:
                if development[feature].equals(development[existing]):
                    duplicate[feature] = existing
                    break
            else:
                retained.append(feature)
        selector = RFECV(
            make_regressor("Ridge Regression", {"alpha": 10.0}),
            step=1,
            min_features_to_select=min(2, len(retained)),
            cv=folds,
            scoring="neg_mean_absolute_error",
            n_jobs=1,
            importance_getter="named_steps.model.coef_",
        )
        with threadpool_limits(limits=args.jobs):
            selector.fit(development[retained], development.stress_index)
        selected = np.array(retained)[selector.support_].tolist()
        ranking = {
            feature: int(rank) for feature, rank in zip(retained, selector.ranking_)
        }
        curve = [
            {
                "n_features": int(n),
                "mean_validation_mae": float(-score),
                "std_validation_mae": float(sd),
            }
            for n, score, sd in zip(
                selector.cv_results_["n_features"],
                selector.cv_results_["mean_test_score"],
                selector.cv_results_["std_test_score"],
            )
        ]
    info = dataset_metadata(dataset, args.data_dir, raw, data, selected)
    info.update(
        {
            "candidate_features": candidates,
            "features": selected,
            "feature_selection_mode": "fixed" if fixed else "rfecv",
            "feature_selection": (
                "Fixed user-specified features; RFECV and duplicate removal bypassed"
                if fixed
                else "Training-only exact-duplicate removal + Ridge(alpha=10) RFECV, 4 rolling-origin folds, MAE scoring"
            ),
            "selection_ranking": ranking,
            "duplicate_features_removed": duplicate,
            "feature_selection_curve": curve,
            "train_rows": len(train),
            "calibration_rows": len(cal),
            "test_rows": len(test),
            "labelled_users": int(data.userId.nunique()),
            "excluded": (
                (
                    "avgHr retained when explicitly requested; "
                    if "avgHr" in selected
                    else "avgHr duplicate omitted; "
                )
                + "post/pre questionnaires, calendar/demographics/organization/course IDs and target provenance excluded from all models. Only ID-aware DNN/MoE additionally receive ID embeddings."
            ),
            "target_imputation_by_role": {
                role: (
                    int(data.stress_index_imputed.iloc[pos].eq(True).sum())
                    if "stress_index_imputed" in data
                    else None
                )
                for role, pos in [
                    ("train", train),
                    ("calibration", cal),
                    ("test", test),
                ]
            },
        }
    )
    print(
        f"{dataset}: features={selected}, train/cal/test={len(train)}/{len(cal)}/{len(test)}",
        flush=True,
    )
    return ComparisonContext(
        dataset, raw, data, index, selected, train, cal, test, folds, info
    )


def prediction_frame(context, model, seed, alpha=DEFAULT_ALPHA):
    data = context.data.iloc[context.test]
    lower_quantile, upper_quantile = model_quantile_levels(alpha)
    return pd.DataFrame(
        {
            "dataset": context.dataset,
            "model": model,
            "seed": seed,
            "fold": 1,
            "feature_set": (
                "completed_fixed_features"
                if context.metadata.get("feature_selection_mode") == "fixed"
                else "completed_shared_selected"
            ),
            "csv_row": data.csv_row.to_numpy(),
            "user_code": data.user_code.to_numpy(),
            "user_id": [f"ID_{c+1}" for c in data.user_code],
            "target": data.stress_index.to_numpy(),
            "target_imputed": (
                data.stress_index_imputed.to_numpy()
                if "stress_index_imputed" in data
                else None
            ),
            "effectiveDatetime": data.effectiveDatetime.dt.strftime(
                "%Y-%m-%d"
            ).to_numpy(),
            "calibration_scope": "chronological_pooled_across_ids",
            "base_lower_quantile": lower_quantile,
            "base_upper_quantile": upper_quantile,
            "nominal_coverage": 1 - alpha,
        }
    )


def prediction_metrics(frame, alpha):
    result = []
    for stage, point, lower, upper in [
        ("baseline", "baseline", "baseline_lower", "baseline_upper"),
        ("mc_before", "point", "raw_lower", "raw_upper"),
        ("mccp_after", "point", "lower", "upper"),
    ]:
        if not np.isfinite(frame[["target", point]].to_numpy(dtype=float)).all():
            raise ValueError("Nonfinite point predictions or targets")
        bounds = frame[[lower, upper]].to_numpy(dtype=float)
        missing = np.isnan(bounds).all()
        if not missing and (
            not np.isfinite(bounds).all() or np.any(bounds[:, 0] > bounds[:, 1])
        ):
            raise ValueError("Nonfinite or crossed prediction intervals")
        scores = personal_metrics(
            frame.target, frame[point], bounds[:, 0], bounds[:, 1], alpha
        )
        if missing:
            for name in ["coverage", "mean_interval_width", "interval_score"]:
                scores[name] = np.nan
        result.append(
            {
                "dataset": frame.dataset.iloc[0],
                "model": frame.model.iloc[0],
                "seed": int(frame.seed.iloc[0]),
                "stage": stage,
                "n": len(frame),
                "status": "ok",
                **scores,
            }
        )
    return result


def summarize_metrics(frame):
    if frame.duplicated(["dataset", "model", "seed", "stage"]).any():
        raise ValueError("Duplicate run metrics")
    rows = []
    for (dataset, model, stage), group in frame.groupby(
        ["dataset", "model", "stage"], sort=False
    ):
        if group.n.nunique() != 1:
            raise ValueError("Test cohort changed across runs")
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "stage": stage,
                "n": int(group.n.iloc[0]),
                "n_runs": len(group),
                "status": "ok",
                **{
                    f"{name}_{stat}": float(
                        getattr(group[name], stat)(
                            **({"ddof": 1} if stat == "std" else {})
                        )
                    )
                    for name in METRICS
                    for stat in ["mean", "std"]
                },
            }
        )
    return pd.DataFrame(rows)


def base_metadata(args, method):
    return {
        **runtime_metadata(),
        "status": "running",
        "mode": getattr(args, "mode", "full"),
        "target": "stress_index",
        "method": method,
        "arguments": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if not k.startswith("_")
        },
        "std_ddof": 1,
        "datasets": {},
        "protocol": "Within-ID chronological: latest ceil(20%) test; last ceil(25%) development calibration; remaining earliest proper training. All families share the same rows and physiological features, fixed by --features when supplied or selected using training-only RFECV.",
        "point_prediction_policy": "All point predictions clipped to [0,100]; DNN quantile bounds un-clipped. CQR changes intervals only, not MC points.",
        "limitations": [
            "Known-ID later observations, not unseen IDs or a single global future-date cutoff.",
            "Supplied completed/imputed labels retained; completion may use information across split boundaries.",
            "Temporal dependence and upstream completion limit nominal conformal coverage claims; pooled calibration is not an ID-conditional guarantee.",
            "When enabled, RFECV is performed before parameter CV within proper training only; inner CV scores are selection diagnostics, not unbiased final evaluation. Explicit --features bypasses selection and duplicate removal.",
        ],
        "source_sha256": {
            p: hashlib.sha256((REPO_ROOT / p).read_bytes()).hexdigest()
            for p in [
                "healthcare/protocol.py",
                "healthcare/data.py",
                "mccp_lib/models/regression.py",
            ]
        },
    }


def save_context(context, output):
    output.mkdir(parents=True, exist_ok=True)
    feature_rows = context.data.copy()
    roles = np.empty(len(feature_rows), dtype=object)
    for role, indices in [("train", context.train), ("calibration", context.cal), ("test", context.test)]:
        roles[indices] = role
    feature_rows["role"] = roles
    columns = ["csv_row", "user_code", "userId", "effectiveDatetime", "stress_index", *context.features, "role"]
    if "stress_index_imputed" in feature_rows:
        columns.append("stress_index_imputed")
    feature_rows[list(dict.fromkeys(columns))].to_csv(output / f"{context.dataset}_rows.csv", index=False)
    context.id_index.drop(columns="_raw_user").to_csv(
        output / f"{context.dataset}_id_index.csv", index=False
    )
    records = []
    for role, indices in [
        ("train", context.train),
        ("calibration", context.cal),
        ("test", context.test),
    ]:
        for position in indices:
            row = context.data.iloc[position]
            records.append(
                {
                    "dataset": context.dataset,
                    "role": role,
                    "csv_row": int(row.csv_row),
                    "user_code": int(row.user_code),
                    "user_id": f"ID_{row.user_code+1}",
                    "effectiveDatetime": row.effectiveDatetime.strftime("%Y-%m-%d"),
                }
            )
    pd.DataFrame(records).to_csv(output / f"{context.dataset}_splits.csv", index=False)
    (output / f"{context.dataset}_features.json").write_text(
        json.dumps(context.metadata, indent=2) + "\n"
    )


def save_results(args, metadata, predictions, scores, started, final=False):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if predictions:
        pd.concat(predictions, ignore_index=True).to_csv(
            args.output_dir / "predictions.csv", index=False
        )
        metrics = pd.DataFrame(scores)
        metrics.to_csv(args.output_dir / "metrics_by_run.csv", index=False)
        summarize_metrics(metrics).to_csv(
            args.output_dir / "metrics_summary.csv", index=False
        )
    metadata["elapsed_seconds"] = time.monotonic() - started
    metadata["status"] = "complete" if final else "running"
    if final:
        for dataset, info in metadata["datasets"].items():
            if (
                hashlib.sha256(
                    Path(info["path"]).read_bytes()
                ).hexdigest()
                != info["sha256"]
            ):
                raise ValueError("Input dataset changed during training")
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str) + "\n"
    )


def _seeded_estimator(estimator, seed, jobs):
    params = estimator.get_params(deep=True)
    replacements = {
        key: seed
        for key in params
        if key.endswith("random_state") or key.endswith("random_seed")
    }
    replacements.update(
        {
            key: jobs
            for key in params
            if key.endswith("n_jobs") or key.endswith("thread_count")
        }
    )
    if "model" in params and type(params["model"]).__module__.startswith("catboost"):
        replacements["model__thread_count"] = jobs
    return clone(estimator).set_params(**replacements)


def finish_fitted_run(args, context, bundle, run, metadata, *, on_fitted=None,
                      calibrate=None, pipeline=None):
    """Persist the fitting stage and optionally run calibration and evaluation."""
    identity = {"dataset": context.dataset, "model": bundle["model_name"], "seed": int(run["seed"])}
    paths = None
    if on_fitted is not None:
        paths = on_fitted(context, bundle, run)
        metadata.setdefault("training_artifacts", []).append({**identity, **paths})
    mode = getattr(args, "mode", "full")
    if mode == "train":
        return None
    if calibrate is None:
        from scripts.run_calibrate_healthcare import calibrate_model

        calibrate = calibrate_model
    calibration = context.data.iloc[context.cal]
    validation = context.data.iloc[context.test] if mode == "full" else None
    estimator, result = calibrate(bundle, run, calibration, validation,
                                  pipeline=pipeline, jobs=args.jobs)
    root = getattr(args, "artifact_root", args.output_dir)
    if paths is None:
        paths = save_artifacts(root, bundle, run, estimator)
    else:
        paths = save_calibrated_artifacts(root, paths["model_file"], bundle, run, estimator)
    metadata["inference_artifacts"].append({**identity, **paths})
    return result


def run_sklearn_models(args, specs, *, pipeline=None, on_fitted=None, calibrate=None):
    """Tune authored estimators on proper train, then bootstrap + library CQR."""
    validate_arguments(args)
    evaluate = getattr(args, "mode", "full") == "full"
    base_quantiles = model_quantile_levels(args.alpha)
    from healthcare.configuration import CONFIGURATION
    selection_seed = getattr(args, "selection_seed", CONFIGURATION["selection_seeds"]["authored"])
    started = time.monotonic()
    metadata = base_metadata(
        args,
        "Authored regressors + training-user bootstrap MC + core CQR",
    )
    metadata["hyperparameters"] = {
        "bootstrap_draws": args.mc_samples,
        "alpha": args.alpha,
        "base_quantiles": base_quantiles,
        "tuning_seed": selection_seed,
        "grid_refit": getattr(args, "tune_objective", "rmse"),
        "rolling_origin_folds": 4,
    }
    metadata["models"] = {}
    metadata["inference_artifacts"] = []
    predictions, scores, cv_records = [], [], []
    for dataset in args.datasets:
        context = prepare_context(dataset, args)
        metadata["datasets"][dataset] = context.metadata
        save_context(context, args.output_dir)
        x, y, users = context.x, context.y, context.users
        for name, spec in specs.items():
            fixed = getattr(args, "fixed_parameters", {}).get(name)
            reuse = fixed is not None and not getattr(args, "tune", False)
            print(
                f"{dataset} {name}: " + ("reusing preserved training-only selected parameters" if reuse else "selecting grid using proper-training rolling CV"),
                flush=True,
            )
            if reuse:
                from types import SimpleNamespace
                estimator = _seeded_estimator(spec.estimator, selection_seed, args.jobs)
                estimator.set_params(**{key: tuple(value) if key.endswith("hidden_layer_sizes") and isinstance(value, list) else value
                    for key, value in fixed.items()})
                search = SimpleNamespace(best_estimator_=estimator, best_params_=fixed, best_score_=np.nan,
                    cv_results_={"params": [fixed], "selection_source": ["preserved prior training-only selection"]})
            else:
                search = GridSearchCV(
                spec.estimator,
                spec.parameter_grid or [{}],
                scoring={
                    "mae": "neg_mean_absolute_error",
                    "rmse": "neg_root_mean_squared_error",
                    "r2": "r2",
                    "acc5": make_scorer(lambda actual, predicted: float((np.abs(np.asarray(actual) - np.clip(predicted, 0, 100)) <= 5).mean())),
                },
                refit=getattr(args, "tune_objective", "rmse"),
                cv=context.folds,
                n_jobs=1,
                error_score="raise",
                return_train_score=False,
            )
                with warnings.catch_warnings(), threadpool_limits(limits=args.jobs):
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    search.estimator = _seeded_estimator(spec.estimator, selection_seed, args.jobs)
                    search.fit(x.iloc[context.train], y[context.train])
            metadata["models"][f"{dataset}/{name}"] = {
                "best_parameters": search.best_params_,
                "best_validation_rmse": -float(search.cv_results_["mean_test_rmse"][search.best_index_]) if hasattr(search, "best_index_") else None,
                "estimator_parameters": search.best_estimator_.get_params(deep=True),
            }
            for record in pd.DataFrame(search.cv_results_).to_dict("records"):
                cv_records.append({"dataset": dataset, "model": name, **record})
            pd.DataFrame(cv_records).to_csv(
                args.output_dir / "parameter_search.csv", index=False
            )
            train_users = np.unique(users[context.train])
            inference_settings = {
                "kind": "bootstrap_quantile", "dataset": dataset, "model_name": name,
                "features": context.features, "target_column": "stress_index",
                "target_range": (0., 100.),
                "alpha": args.alpha,
                "base_quantiles": base_quantiles,
                "nominal_coverage": 1 - args.alpha, "project_intervals": False,
                "user_mapping": context.id_index.set_index("_raw_user").user_code.to_dict(),
            }
            for seed in args.seeds:
                print(
                    f"{dataset} {name} seed {seed}: baseline + {args.mc_samples} bootstrap draws",
                    flush=True,
                )
                baseline = _seeded_estimator(search.best_estimator_, seed, args.jobs)
                with warnings.catch_warnings(), threadpool_limits(limits=args.jobs):
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    baseline.fit(x.iloc[context.train], y[context.train])
                    rng = np.random.default_rng(seed)
                    members = []
                    for draw in range(args.mc_samples):
                        sampled_users = rng.choice(
                            train_users, size=len(train_users), replace=True
                        )
                        bootstrap = np.concatenate(
                            [
                                context.train[users[context.train] == user]
                                for user in sampled_users
                            ]
                        )
                        model = _seeded_estimator(
                            search.best_estimator_, seed + 1000 + draw, args.jobs
                        )
                        model.fit(x.iloc[bootstrap], y[bootstrap])
                        members.append(model)
                fitted = {"seed": int(seed), "baseline": baseline, "members": members}
                result = finish_fitted_run(args, context, inference_settings, fitted, metadata,
                                           on_fitted=on_fitted, calibrate=calibrate, pipeline=pipeline)
                if evaluate:
                    calibrated = {"point": result["point"], "raw_lower": result["raw_lower"],
                        "raw_upper": result["raw_upper"],
                        "lower": np.asarray(result["lower_pred"], dtype=float),
                        "upper": np.asarray(result["upper_pred"], dtype=float),
                        "q_hat": fitted["q_hat"], "q_hat_raw": fitted["q_hat_raw"]}
                    frame = prediction_frame(context, name, seed, args.alpha)
                    with threadpool_limits(limits=args.jobs):
                        frame["baseline"] = np.clip(baseline.predict(x.iloc[context.test]), 0, 100)
                    frame["baseline_lower"], frame["baseline_upper"] = np.nan, np.nan
                    for column, values in calibrated.items():
                        frame[column] = values
                    predictions.append(frame)
                    scores.extend(prediction_metrics(frame, args.alpha))
                save_results(args, metadata, predictions, scores, started)
    save_results(args, metadata, predictions, scores, started, final=True)
    return summarize_metrics(pd.DataFrame(scores)) if evaluate else None
