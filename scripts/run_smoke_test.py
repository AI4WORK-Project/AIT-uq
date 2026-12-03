from pathlib import Path

"""
End-to-end smoke test for the MCCP detection pipeline.

It loads the supplied YOLOv5 checkpoint, then replaces only the detector's
prediction method with deterministic synthetic detections. This makes the test
independent of whether YOLO recognizes artificial images while still testing:

model loading -> alignment -> calibration -> q_hat save/load -> prediction -> metrics CSV and per-object detections CSV.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np

from mccp_lib.mccp import MCCP
from mccp_lib.utils.output_data import (
    print_detection_data,
    store_detection_data,
)


NUM_CLASSES = 80
N_CAL = 40
N_VAL = 10


def true_box(sample_id: int) -> np.ndarray:
    """Return one normalized COCO-style cxcywh box."""
    return np.array(
        [
            0.35 + 0.02 * (sample_id % 5),
            0.40 + 0.015 * ((sample_id // 5) % 5),
            0.12 + 0.01 * (sample_id % 8),
            0.10 + 0.008 * ((sample_id // 2) % 8),
        ],
        dtype=np.float32,
    )


def make_dataset(start: int, count: int):
    images, labels, paths = [], [], []

    for sample_id in range(start, start + count):
        # Store the sample ID in the pixels so the synthetic predictor can read it.
        image = np.full((32, 32, 3), sample_id, dtype=np.uint8)
        label = np.concatenate(([0.0], true_box(sample_id))).reshape(1, 5)

        images.append(image)
        labels.append(label)
        paths.append(f"synthetic_{sample_id:03d}.png")

    return images, labels, paths


def synthetic_prediction(image: np.ndarray) -> np.ndarray:
    """Return [class, confidence, 80 probabilities, normalized cxcywh]."""
    sample_id = int(image[0, 0, 0])
    box = true_box(sample_id).copy()

    # Small deterministic localization error.
    box += np.array(
        [
            0.004 * ((sample_id % 3) - 1),
            0.004 * (((sample_id // 3) % 3) - 1),
            0.006 if sample_id % 2 else -0.006,
            0.005 if (sample_id // 2) % 2 else -0.005,
        ],
        dtype=np.float32,
    )
    box = np.clip(box, 1e-4, 1.0)

    probabilities = np.full(
        NUM_CLASSES,
        0.1 / (NUM_CLASSES - 1),
        dtype=np.float32,
    )
    probabilities[0] = 0.9

    row = np.concatenate(
        (
            np.array([0.0, 0.9], dtype=np.float32),
            probabilities,
            box,
        )
    )
    return row.reshape(1, -1)  # shape: (1, 86)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Synthetic MCCP YOLOv5 end-to-end smoke test."
    )
    parser.add_argument(
        "--model-path", type=str, default="models/yolo/yolov5n.pt", 
        required=True, help="Path to yolov5n.pt",
    )
    args = parser.parse_args()

    model_path = Path(args.model_path).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"YOLOv5 checkpoint not found: {model_path}")

    output_dir = Path("smoke_outputs").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    x_cal, y_cal, cal_paths = make_dataset(0, N_CAL)
    x_val, y_val, val_paths = make_dataset(N_CAL, N_VAL)

    estimator = MCCP(
        patience=2,
        min_delta=1e-4,
        max_mc=1,
        alpha=[0.05, 0.1],
        k_reg=5,
        lam_reg=0.01,
        mode="det",
        inference_mode="inference",
        conformal_prediction_cls="classthr",
        conformal_prediction_bbox="std",
        conformal_prediction_condition="boxbin",
        label_selection="mode",
        out_det_filename=str(output_dir / "smoke_detections"),
    )

    # Configure the in-memory synthetic dataset like COCO80/YOLO.
    loader = estimator.data_loader
    loader.dataset_type = "coco80"
    loader.data_format = "cxcywh"
    loader.num_classes = NUM_CLASSES
    loader.pred_cls_idx = 0
    loader.pred_probs_start_idx = 2
    loader.gt_cls_idx = 0

    estimator.x_cal = x_cal
    estimator.y_cal = y_cal
    estimator.datapath_x_cal = cal_paths
    estimator.datapath_y_cal = cal_paths

    estimator.x_val = x_val
    estimator.y_val = y_val
    estimator.datapath_x_val = val_paths
    estimator.datapath_y_val = val_paths

    print(f"Loading YOLOv5 checkpoint: {model_path}")
    estimator.load_model(str(model_path), model_type="yolov5")

    # Synthetic images are not expected to be recognizable by YOLO.
    # Replace only inference output so the rest of MCCP is deterministic.
    estimator.pred_model.prediction = synthetic_prediction

    estimator.setup_mccp()

    print("\n=== CALIBRATION ===")
    estimator.calibration()

    qhat_path = output_dir / "qhatvalues.csv"
    estimator.save_qhat_in_file(str(qhat_path))

    # Exercise the same q_hat serialization path used by separate scripts.
    estimator.q_hat = None
    estimator.load_qhat_from_file(str(qhat_path))

    print("\n=== PREDICTION ===")
    results = estimator.prediction()
    print_detection_data(results)

    metrics_path = output_dir / "smoke_metrics.csv"
    store_detection_data(results, str(metrics_path))

    print("\nSmoke test passed.")
    print(f"q_hat:      {qhat_path}")
    print(f"detections: {output_dir / 'smoke_detections.csv'}")
    print(f"metrics:    {metrics_path}")


if __name__ == "__main__":
    main()