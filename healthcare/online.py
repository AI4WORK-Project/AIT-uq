"""Load saved healthcare prediction artifacts once for repeated queries."""

from collections.abc import Mapping
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from healthcare.inference import predict_bundle


class HealthcarePredictor:
    """Predict one saved fitting run without fitting or updating calibration.

    Each row contains the engineered features used during training, rather than
    raw sensor samples. A time-ordered table produces one prediction per row.
    Instances retain the fitted model and preprocessing in memory. Calls should
    be serialized because MC-dropout inference temporarily changes model state.
    """

    def __init__(self, model_file, seed=None, *, calibration_file=None, preprocessing_file=None):
        self.model_file = Path(model_file).expanduser().resolve()
        self.calibration_file = None
        self.preprocessing_file = None
        if calibration_file is not None or preprocessing_file is not None or self.model_file.suffix == ".pt":
            if calibration_file is None or preprocessing_file is None:
                raise ValueError("Modular models require --calibration-file and --preprocessing-file")
            from healthcare.artifacts import load_artifacts
            self.calibration_file = Path(calibration_file).expanduser().resolve()
            self.preprocessing_file = Path(preprocessing_file).expanduser().resolve()
            self.bundle = load_artifacts(self.model_file, self.calibration_file, self.preprocessing_file)
        else:
            self.bundle = joblib.load(self.model_file)
        if not isinstance(self.bundle, dict) or self.bundle.get("format_version") != 1:
            raise ValueError("Unsupported healthcare model bundle format")
        if self.bundle.get("kind") not in {"bootstrap_quantile", "dropout_quantile"}:
            raise ValueError("Expected a fitted healthcare bootstrap or dropout bundle")
        runs = self.bundle.get("runs", [])
        if not runs:
            raise ValueError("The model bundle contains no saved fitting runs")
        self.seed = int(runs[0]["seed"] if seed is None else seed)
        selected = [run for run in runs if int(run["seed"]) == self.seed]
        if len(selected) != 1:
            raise ValueError(f"Seed {self.seed!r} must identify one saved fitting run")
        run = selected[0]
        saved_qhat = run.get("q_hat", run.get("qhat"))
        if saved_qhat is None or not np.isfinite(float(saved_qhat)):
            raise ValueError("Selected fitting run needs a finite saved q_hat")
        self.q_hat = float(saved_qhat)
        self.alpha = float(self.bundle.get("alpha", 1 - self.bundle.get("nominal_coverage", .9)))
        if not np.isfinite(self.alpha) or not 0 < self.alpha < 1:
            raise ValueError("Saved calibration alpha must be finite and in (0,1)")
        self.features = tuple(self.bundle["features"])

    def predict(self, features):
        """Return plot-compatible point/interval rows; targets are optional."""
        frame = pd.DataFrame([features]) if isinstance(features, Mapping) else pd.DataFrame(features)
        predictions = predict_bundle(self.bundle, frame, seed=self.seed)
        predictions["predicted_stress_index"] = predictions["point"]
        predictions["interval_width"] = predictions["upper"] - predictions["lower"]
        return predictions

    def metadata(self, input_rows):
        """Describe the saved calibration applied to a query, without scoring it."""
        metadata = {
            "action": "predict", "target": "stress_index",
            "model_file": str(self.model_file),
            "dataset": self.bundle.get("dataset", "prediction"),
            "model": self.bundle.get("model_name", self.bundle.get("model", "Regressor")),
            "seed": self.seed, "features": list(self.features),
            "input_rows": int(input_rows), "alpha": self.alpha,
            "nominal_coverage": 1 - self.alpha, "q_hat": self.q_hat,
            "calibration_source": "saved_model_bundle",
            "prediction_stage": "scripts.run_prediction.predict_regression",
            "refit": False, "recalibrated": False,
        }
        if self.calibration_file is not None:
            metadata.update(calibration_source="calibration_file",
                            calibration_file=str(self.calibration_file),
                            preprocessing_file=str(self.preprocessing_file))
        return metadata
