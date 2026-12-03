"""Train packaged quantile DNNs on the completed-data chronological protocol.

Architectures and fitting live in ``mccp_lib.models``. This module only handles
proper-training preprocessing, unchanged MCCP calls and row-level artifacts.
"""

import hashlib
import time

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

from healthcare.quantiles import model_quantile_levels
from healthcare.protocol import (
    REPO_ROOT,
    base_metadata,
    finish_fitted_run,
    prediction_frame,
    prediction_metrics,
    prepare_context,
    save_context,
    save_results,
    summarize_metrics,
    validate_arguments,
)
from mccp_lib.models.dnn import fit_standard
from mccp_lib.models.personalized import fit_personalized as fit_fold


KINDS = {
    "Shared DNN": "shared_dnn",
    "ID-aware DNN": "id_dnn",
    "Personalised MoE": "moe",
}


def run(args, *, pipeline=None, on_fitted=None, calibrate=None):
    validate_arguments(args)
    evaluate = getattr(args, "mode", "full") == "full"
    base_quantiles = model_quantile_levels(args.alpha)
    # The packaged loss accepts total tail mass and divides it equally.
    loss_alpha = 2 * args.alpha
    torch.set_num_threads(1)
    started = time.monotonic()
    metadata = base_metadata(
        args, "Quantile DNNs with MC dropout and core CQR"
    )
    metadata["hyperparameters"] = {
        "hidden_layers": [64, 32, 16],
        "dropout": 0.1,
        "optimizer": "Adam",
        "learning_rate": 0.003,
        "epochs": args.epochs,
        "alpha": args.alpha,
        "base_quantiles": base_quantiles,
        "max_mc": args.dropout_samples,
        "patience": 10,
        "min_delta": 0.0005,
        "experts": args.experts,
        "balance_weight": args.balance_weight,
        "embedding_dimension": 4,
        "moe_shared_hidden_layers": [64, 32],
        "moe_expert_hidden_layers": [16],
        "loss_weighting": "4-Layer-DNN equal weight per row; Shared/ID-aware/MoE equal total weight per ID. MoE adds load balancing.",
    }
    metadata["source_sha256"].update(
        {
            p: hashlib.sha256((REPO_ROOT / p).read_bytes()).hexdigest()
            for p in ["healthcare/neural.py", "mccp_lib/models/dnn.py", "mccp_lib/models/personalized.py"]
        }
    )
    metadata["inference_artifacts"] = []
    predictions, scores, history, routers = [], [], [], []
    for dataset in args.datasets:
        context = prepare_context(dataset, args)
        metadata["datasets"][dataset] = context.metadata
        save_context(context, args.output_dir)
        preprocessor = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
        )
        x_train = preprocessor.fit_transform(context.x.iloc[context.train])
        x_test = preprocessor.transform(context.x.iloc[context.test]) if evaluate else None
        y, users = context.y, context.users
        n_users, n_experts = int(np.unique(users).size), min(
            args.experts, int(np.unique(users).size)
        )
        metadata["datasets"][dataset]["encoded_input_features"] = int(x_train.shape[1])
        metadata["datasets"][dataset]["actual_experts"] = n_experts
        for name in args.models:
            inference_settings = {
                "kind": "dropout_quantile", "dataset": dataset,
                "model": name, "model_name": name, "features": list(context.features),
                "preprocessor": preprocessor, "target_range": (0., 100.),
                "target_name": "stress_index", "requires_user_code": name != "4-Layer-DNN",
                "n_users": n_users, "n_experts": n_experts if name == "Personalised MoE" else None,
                "user_mapping": {row["_raw_user"]: int(row.user_code) for _, row in
                    context.id_index.iterrows() if row.user_code < n_users},
                "alpha": args.alpha, "max_mc": args.dropout_samples,
                "base_quantiles": base_quantiles,
                "patience": 10, "min_delta": .0005,
            }
            for seed in args.seeds:
                print(
                    f"{dataset} {name} seed {seed}: {args.epochs} epochs, at most {args.dropout_samples} MC draws",
                    flush=True,
                )
                if name == "4-Layer-DNN":
                    model, training_info = fit_standard(
                        x_train, y[context.train], seed, args, alpha=loss_alpha
                    )
                else:
                    model, training_info = fit_fold(
                        KINDS[name],
                        x_train,
                        y[context.train],
                        users[context.train],
                        n_users,
                        n_experts,
                        args,
                        seed,
                        alpha=loss_alpha,
                    )
                history.append(
                    {"dataset": dataset, "model": name, "seed": seed, **training_info}
                )
                fitted = {"seed": int(seed), "model": model}
                result = finish_fitted_run(args, context, inference_settings, fitted, metadata,
                                           on_fitted=on_fitted, calibrate=calibrate, pipeline=pipeline)
                if evaluate:
                    test_inputs = (np.column_stack([x_test, users[context.test]])
                                   if inference_settings["requires_user_code"] else x_test)
                    baseline = model.prediction(test_inputs).astype(float)
                    after = np.column_stack(
                        [result["lower_pred"], result["upper_pred"]]
                    ).astype(float)
                    q_hat = fitted["q_hat"]
                    before = after + [q_hat, -q_hat]
                    frame = prediction_frame(context, name, seed, args.alpha)
                    frame["baseline"] = np.clip(baseline.mean(axis=1), 0, 100)
                    frame["baseline_lower"], frame["baseline_upper"] = (
                        baseline[:, 0],
                        baseline[:, 1],
                    )
                    frame["point"] = np.clip(before.mean(axis=1), 0, 100)
                    frame["raw_lower"], frame["raw_upper"] = before[:, 0], before[:, 1]
                    frame["lower"], frame["upper"] = after[:, 0], after[:, 1]
                    frame["q_hat"], frame["q_hat_raw"] = q_hat, fitted["q_hat_raw"]
                    if name == "Personalised MoE":
                        with torch.no_grad():
                            gates = model.routing_weights(
                                torch.as_tensor(x_test, dtype=torch.float32),
                                torch.as_tensor(users[context.test]),
                            ).numpy().astype(float)
                        frame["dominant_expert"] = gates.argmax(axis=1) + 1
                        for j in range(n_experts):
                            frame[f"expert_{j+1}_weight"] = gates[:, j]
                        for code in np.unique(users[context.test]):
                            selected = users[context.test] == code
                            average = gates[selected].mean(axis=0)
                            routers.append({
                                "dataset": dataset,
                                "seed": seed,
                                "user_id": f"ID_{code+1}",
                                "user_code": int(code),
                                "n": int(selected.sum()),
                                "dominant_expert": int(average.argmax()) + 1,
                                **{f"expert_{j+1}_weight": float(weight)
                                   for j, weight in enumerate(average)},
                            })
                    predictions.append(frame)
                    scores.extend(prediction_metrics(frame, args.alpha))
                pd.DataFrame(history).to_csv(
                    args.output_dir / "training_history.csv", index=False
                )
                if routers:
                    pd.DataFrame(routers).to_csv(
                        args.output_dir / "router_by_id.csv", index=False
                    )
                save_results(args, metadata, predictions, scores, started)
    if not evaluate:
        save_results(args, metadata, predictions, scores, started, final=True)
        return None

    # Per-person scores are supplemental; requested tables use identical pooled tests.
    person_scores = []
    for frame in predictions:
        for code, person in frame.groupby("user_code"):
            person_scores.extend(
                {"user_code": int(code), "user_id": f"ID_{code+1}", **row}
                for row in prediction_metrics(person, args.alpha)
            )
    pd.DataFrame(person_scores).to_csv(
        args.output_dir / "per_id_metrics_by_run.csv", index=False
    )
    personal_summaries = []
    for (dataset, code), group in pd.DataFrame(person_scores).groupby(
        ["dataset", "user_code"]
    ):
        summary = summarize_metrics(group)
        summary["user_code"], summary["user_id"] = int(code), f"ID_{code+1}"
        personal_summaries.append(summary)
    pd.concat(personal_summaries, ignore_index=True).to_csv(
        args.output_dir / "per_id_summary.csv", index=False
    )
    save_results(args, metadata, predictions, scores, started, final=True)
    return summarize_metrics(pd.DataFrame(scores))
