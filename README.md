# Introduction

**MC-CP** (Monte Carlo Conformal Prediction) is a Python library for estimating uncertainty in model predictions. It supports classification, regression and object detection. For a detected object, MC-CP can estimate how far each edge of its bounding box might be from the annotated position.

This guide uses the **AI4Work QDC pilot** to show how to calibrate a grapevine leaf detector on QDC images, inspect its errors by object size and evaluate its prediction intervals on held-out images.

The library builds on the [original MC-CP implementation](https://github.com/team-daniel/MC-CP) and is distributed under the [MIT license](LICENSE).

# Architecture

The [runner](scripts/run_mccp.py) reads two YAML files. One sets the uncertainty parameters, including the target error rate. The other selects the model, weights and dataset splits. The diagram shows the bounding-box workflow.

```mermaid
flowchart TD
    A["MC-CP settings"] --> C["scripts/run_mccp.py"]
    B["Model and dataset settings"] --> C
    C --> D["MCCP estimator"]
    D --> E["Load detector and data splits"]
    E --> F["Run inference and match detections to labels"]
    F -->|Calibration boxes| G["Group boxes by ground-truth area"]
    G --> H["Compute absolute errors for each coordinate"]
    H --> I["Compute four quantiles per bin"]
    F -->|Held-out predictions| J["Select bin by predicted area"]
    I --> K["Compute coordinate intervals"]
    J --> K
    H --> L["Calibration plots"]
    K --> M["Detection CSV, coverage, interval width and IoU"]
```

[DatasetLoader](mccp_lib/datasets/loader.py) reads images and annotations. The [inference sampler](mccp_lib/inference/inference_sampler.py) runs the detector and aligns predictions with ground truth. [MCCPDetectionBBox](mccp_lib/mccp/mccp_detection_bbox.py) handles calibration and prediction, and [output_data.py](mccp_lib/utils/output_data.py) produces the plots and metrics.

# Getting Started

## Prerequisites

- Git and Python 3.10 with `venv` and `pip`. The commands below use Bash on Linux.
- A trained detector and labelled images. The repository includes the [QDC detector weights](models/qdc/detection.pt). Supply the QDC images and YOLO labels separately.
- A CPU is sufficient for the example. The model loader can also use a CUDA-capable GPU.

## Installation

Clone the project and create an isolated environment.

```bash
git clone https://github.com/alexiatoumpa/mccp_lib.git
cd mccp_lib
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

**Dependency workaround for a fresh environment.** The current [Requirements.txt](Requirements.txt) pins incompatible versions of TensorFlow and PyTorch's `typing-extensions` dependency, and OpenCV requires a newer NumPy than the pinned version. The QDC detector also imports Ultralytics. The following proposed workaround changes two pins in a temporary copy and adds Ultralytics. It has not been verified in a clean environment.

```bash
sed -e 's/^tensorflow==2.13.1$/tensorflow==2.15.1/' \
    -e 's/^opencv-python==4.12.0.88$/opencv-python==4.11.0.86/' \
    Requirements.txt > .venv/requirements-qdc.txt
python -m pip install -r .venv/requirements-qdc.txt ultralytics==8.3.228
```

Run the scripts from the repository root. They import the local source directly. Check that the runner loads and lists its options.

```bash
python -m pip check
python scripts/run_mccp.py --help
```

## Running the Application
Start by creating `detections/` folder.

```bash
mkdir -p detections
```

In `configs/model_data_config.yaml`, update `test_data` and `test_labels` to point to your QDC **Leaf_Detection_V26** directories. Keep the model and dataset identifiers shown below.

```yaml
model:
  type: demo_model
  path: models/demo_model.pt
  det_batch_size: 1
data:
  test_data: "/path/to/test/images"
  test_labels: "/path/to/test/labels"
  dataset_type: data_type
```

Run the detector with standard inference and calibrate a separate interval for each box coordinate within each size bin.

```bash
python scripts/run_mccp.py \
  --config configs/mccp_config.yaml \
  --model_data_config configs/model_data_config.yaml \
  --mode det_bbox --n_samples 150 \
  --inference_mode inference \
  --conformal_prediction_condition boxbin \
  --seed -1 --experiment_id 1 --store_data
```

The runner prints the experiment name and evaluation metrics. Use a new `--experiment_id` for repeated runs to keep their detection files and plots separate.

# Example Application to QDC Grapevine Leaf Detection (AI4Work Pilot)

The QDC dataset covers 14 grape varieties. This example evaluates how accurately the detector locates each leaf. The same coordinate error can have a larger effect on the overlap of a small leaf than a large one, so MC-CP reports results by box area.

## Prepare the QDC data

Pair each `.jpg` image with a `.txt` file of the same base name in the labels directory. Each row represents one leaf in YOLO format, with the class ID followed by normalized `center_x center_y width height`.

The [QDC loader](mccp_lib/datasets/loader.py) reads the first 200 JPEG files in filename order, or all files if fewer are available. The runner randomly splits these images using the supplied seed. With 200 images and `--n_samples 150`, it uses **150 images for calibration and 50 for evaluation**. The number of matched boxes can differ from the image count. Choose a smaller sample count if you have 150 images or fewer.

## Compare standard inference with test-time augmentation

The first command uses standard inference for both splits. To try the workflow in [run_qdc_det.sh](run_qdc_det.sh), use `tta_realtime`. This applies test-time augmentation (TTA) during calibration and runs ordinary inference on held-out images. Keep the same seed to compare the two runs on the same images.

```bash
python scripts/run_mccp.py \
  --config configs/mc10.yaml \
  --model_data_config configs/qdc_local.yaml \
  --mode det_bbox --n_samples 150 \
  --inference_mode tta_realtime --tta_config configs/tta_default.yaml \
  --conformal_prediction_condition boxbin \
  --seed 42 --experiment_id 2 --store_data
```

## How `boxbin` calculates prediction intervals

Both runs use [`boxbin`](mccp_lib/conformal_prediction/sc.py). The method estimates a separate error margin for each edge of a box. Smaller and larger leaves can therefore have different margins.

1. **Group calibration boxes by size.** Sort matched boxes by ground-truth area and divide them into equal-sized bins. The default is 80 bins. The current implementation leaves out any boxes remaining after the last full bin.
2. **Measure coordinate errors.** For each box, take the absolute difference between the prediction and annotation for the left (`x1`), top (`y1`), right (`x2`) and bottom (`y2`) edges.
3. **Calibrate four margins per bin.** Compute a quantile of each coordinate's errors. The last entry of `mccp.alpha` in [mc10.yaml](configs/mc10.yaml) sets the box error rate. With the default 0.10, Bonferroni correction gives an error rate of 0.025 per coordinate.
4. **Apply the margins.** Find the first bin whose area range contains the predicted box area. Subtract and add each coordinate's margin to get its lower and upper bounds.

For example, if the predicted left edge is `x1 = 0.40` and the selected bin's `x1` margin is 0.03, its interval is **[0.37, 0.43]**. The other three edges use their own margins from the same bin.

## Read the results

Use `inference_boxbin_qdc_detection_qdc_1` for the first run and `tta_realtime_boxbin_qdc_detection_qdc_2` for the second. Replace `<run>` below with the experiment name and `<N>` with the number of bins.

| Output | What to inspect |
| --- | --- |
| `<run>_metrics.csv` | Mean prediction interval width (MPIW), coordinate coverage and mean intersection over union (IoU). Written with `--store_data`. |
| `detections/<run>.csv` | Predicted, smallest, largest and ground-truth boxes for matched detections. |
| `detections/<run>_cal_bin_errors_<N>bins.png` | Violin plots of absolute errors by bin, with one panel per coordinate. |
| `detections/<run>_cal_bin_areas_<N>bins.png` | Ground-truth area distribution in each calibration bin. |
| `detections/<run>_cal_bin_iou_<N>bins.csv` and `.png` | Calibration sample counts and mean IoU by bin. |
| `detections/<run>_bin_iou_<N>bins.csv` and `.png` | Held-out sample counts and mean IoU by bin. |

Compare coverage alongside interval width. Wider intervals can increase coverage while giving less precise locations. The four coverage columns measure individual coordinates. To assess joint coverage, count boxes for which **all four** coordinates lie inside their intervals. These metrics describe matched detections and exclude missed leaves.

## QDC Drone data

For drone imagery, use the [QDC Drone configuration](configs/qdc_detection_dronedata.yaml) and [drone detector weights](models/qdc/detection_dronedata.pt). This dataset has one class, leaf, and separate directories for each split.

```bash
cp configs/qdc_detection_dronedata.yaml configs/qdc_drone_local.yaml
```

Update the four calibration and validation paths in `configs/qdc_drone_local.yaml`. Keep `model.type: qdc_detection_dronedata` and `data.dataset_type: qdc_drone`.

| Folder | Configuration keys | Purpose |
| --- | --- | --- |
| `val/` | `calibration_data`, `calibration_labels` | Compute error quantiles for each box-size bin. |
| `test/` | `validation_data`, `validation_labels` | Evaluate intervals against held-out annotations. |

Keep these splits disjoint. The loader uses up to 200 images each for calibration and evaluation. With explicit splits, omit `--n_samples`.

```bash
python scripts/run_mccp.py \
  --config configs/mc10.yaml \
  --model_data_config configs/qdc_drone_local.yaml \
  --mode det_bbox --inference_mode inference \
  --conformal_prediction_condition boxbin \
  --seed 42 --experiment_id 3 --store_data
```

To preview the drone detector, replace the dataset path below. Green boxes show annotations and red boxes show predictions.

```bash
DATA="/path/to/Drone Leaf Data"
python scripts/vis_qdc_dronedata.py \
  --images "$DATA/val/images" --labels "$DATA/val/labels" \
  --n_images 5 --output output/qdc_preview
```

# Q & A

## How do I use the Python API with existing predictions?

Use aligned arrays of shape `(number_of_boxes, 4)` in `x1, y1, x2, y2` order. This example illustrates a single bin with synthetic data.

```python
import numpy as np
from mccp_lib.conformal_prediction.sc import sc_calibration_additive_with_scores

rng = np.random.default_rng(42)
cal_gt = np.tile([0.1, 0.2, 0.5, 0.7], (100, 1))
cal_pred = cal_gt + rng.normal(0, 0.01, cal_gt.shape)

q_hat, scores = sc_calibration_additive_with_scores(
    cal_pred, cal_gt, n=len(cal_pred), alpha=0.1 / 4
)
# Apply the four margins to a prediction assigned to this bin.
prediction = np.array([0.15, 0.25, 0.55, 0.75])
lower, upper = prediction - q_hat, prediction + q_hat
print(lower, upper)
```

## Why does the runner ignore my calibration paths?

If both `test_data` and `test_labels` are set, the runner splits that dataset using `--n_samples`. Remove those two keys when supplying separate calibration and validation directories. The [standard QDC configuration](configs/qdc_detection.yaml) uses the single-dataset option.

## Why are my calibration bins empty?

The default 80 bins require at least 80 matched calibration boxes. Check the image and label paths, increase the calibration sample count or reduce the bin count in `condition_thresholds` in [MCCPDetectionBBox](mccp_lib/mccp/mccp_detection_bbox.py).

## Why does the evaluation report show `unassigned` boxes?

Calibration groups boxes by ground-truth area. Evaluation uses predicted area. If the predicted area falls between bins or outside all observed ranges, `boxbin` uses zero margins for that box. Check the `unassigned` row in the evaluation IoU CSV when interpreting coverage.

## What should I check if detections are missing?

Check that each image has a matching label file and that the coordinates are normalized to the image dimensions.

