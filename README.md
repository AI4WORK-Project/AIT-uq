# AI Trustworthiness (AIT) MC-CP Library for HYGEIA

Train an AIT-based regression and DNN models to predict **stress_index (0–100)** from the HYGEIA healthcare and education CSVs. By default, we use
[`scripts/run_healthcare.py`](scripts/run_healthcare.py) to train, calibrate, and
evaluate a model on held-out rows. Use
[`scripts/run_prediction_healthcare.py`](scripts/run_prediction_healthcare.py)
to predict with the saved artifacts. Model definitions live in
[`mccp_lib/models/`](mccp_lib/models/), and `healthcare/` supplies the dataset,
model-training, and output helpers.

The project uses `uv` and declares its dependencies in `pyproject.toml`. Use
`uv sync --frozen` to install the locked environment and `uv run` to run scripts
directly without activating `.venv`.

The training entry point defaults to `--mode full`. Use
`--mode train-calibrate` when you need calibrated artifacts for later
inference. It saves the pre-trained model, preprocessing, calibration and split
data. Use a separate artifact root for each run.

## Quick start

Run all twelve models on both datasets from the repository root.

```bash
uv sync --frozen
uv run --no-sync scripts/run_healthcare.py \
  --mode full \
  --dataset both \
  --data datasets/project_hygeia \
  --models all \
  --seeds 42 43 44 45 46 \
  --artifact-root outputs/hygeia \
  --output-dir outputs/hygeia/results
```

Use `--seeds 42` for a single full run through training, calibration and
held-out evaluation. Replace `42` with any fitting seed you want to use.

Run the same recipe in Docker and save results to a host directory.

```bash
docker build -f docker/Dockerfile -t mccp-hygeia:local .
mkdir -p outputs/hygeia_docker
docker run --rm --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$(pwd)/datasets/project_hygeia,dst=/data,readonly" \
  --mount "type=bind,src=$(pwd)/outputs/hygeia_docker,dst=/work" \
  mccp-hygeia:local scripts/run_healthcare.py \
  --dataset both --data /data --models all --artifact-root /work --output-dir /work/results
```

## How to run (step by step)

### Mode 1: Training + Calibration + Inference

Run from the repository root. This example trains Ridge Regression with seed 42,
calibrates on the reserved rows, and saves predictions for the held-out rows.

```bash
DATA=datasets/project_hygeia/ai4work_healthcare_completed.csv
ARTIFACT_ROOT=outputs/hygeia_staged
MODEL_RUN=healthcare/ridge_regression/seed_42
MODEL="$ARTIFACT_ROOT/models/$MODEL_RUN/model.joblib"

# Step 1: Training
uv run --no-sync scripts/run_train_healthcare.py \
  --dataset healthcare \
  --data "$DATA" \
  --model ridge \
  --seeds 42 \
  --artifact-root "$ARTIFACT_ROOT" \
  --output-dir "$ARTIFACT_ROOT/results"

# Step 2: Calibration
uv run --no-sync scripts/run_calibrate_healthcare.py \
  --model-file "$MODEL" \
  --data "$DATA" \
  --artifact-root "$ARTIFACT_ROOT"

# Step 3: Inference
uv run --no-sync scripts/run_prediction_healthcare.py \
  --model-file "$MODEL" \
  --calibration-file "$ARTIFACT_ROOT/calibration_results/$MODEL_RUN/calibration.csv" \
  --preprocessing-file "$ARTIFACT_ROOT/preprocessing/$MODEL_RUN/preprocessing.json" \
  --data "$ARTIFACT_ROOT/results/runs/healthcare/regression/healthcare_rows.csv" \
  --subset test \
  --output-dir "$ARTIFACT_ROOT/inference" > /dev/null
```

To train and calibrate in one command, use `scripts/run_healthcare.py` with
`--mode train-calibrate` and the same training options, then run inference as above.

### Mode 2: Calibration + Inference with pretrained weights

Start with a fitted HYGEIA model and its matching `training.json`. Set `MODEL`
and `MODEL_RUN` to the model file and its dataset/model/seed directory. The
example reuses the Ridge checkpoint above and predicts one feature row.

```bash
DATA=datasets/project_hygeia/ai4work_healthcare_completed.csv
ARTIFACT_ROOT=outputs/hygeia_staged
MODEL_RUN=healthcare/ridge_regression/seed_42
MODEL="$ARTIFACT_ROOT/models/$MODEL_RUN/model.joblib"
CALIBRATION="$ARTIFACT_ROOT/calibration_results/$MODEL_RUN/calibration.csv"
PREPROCESSING="$ARTIFACT_ROOT/preprocessing/$MODEL_RUN/preprocessing.json"

# Step 1: Calibration (with model's weight)
uv run --no-sync scripts/run_calibrate_healthcare.py \
  --model-file "$MODEL" \
  --data "$DATA" \
  --artifact-root "$ARTIFACT_ROOT"

# Step 2: Inference
uv run --no-sync scripts/run_prediction_healthcare.py \
  --model-file "$MODEL" \
  --calibration-file "$CALIBRATION" \
  --preprocessing-file "$PREPROCESSING" \
  --row '{"hr":82,"minHr":60,"maxHr":110,"avgHr":80,"medianHr":79,"hrv":35}' \
  --output-dir "$ARTIFACT_ROOT/row_inference"
```

For an independent held-out calibration CSV, set `DATA` to that file and add
`--calibration-only` to the calibration command. For repeated requests, keep
the model loaded with `--stream` and send one JSON object per line.

```bash
# Streaming prediction — Healthcare
printf '%s\n' \
  '{"hr":82,"minHr":60,"maxHr":110,"avgHr":80,"medianHr":79,"hrv":35}' \
  '{"hr":85,"minHr":61,"maxHr":112,"avgHr":82,"medianHr":81,"hrv":33}' |
uv run --no-sync scripts/run_prediction_healthcare.py \
  --model-file "$MODEL" \
  --calibration-file "$CALIBRATION" \
  --preprocessing-file "$PREPROCESSING" \
  --stream \
  > "$ARTIFACT_ROOT/stream_predictions.jsonl"
```

Other supported online inference:
```bash
# Single-row prediction
uv run --no-sync python scripts/run_prediction_healthcare.py \
    --model-file "$MODEL" \
    --calibration-file "$CALIBRATION" \
    --preprocessing-file "$PREPROCESSING" \
    --row '{"hr":82,"minHr":60,"maxHr":110,"avgHr":80,"medianHr":79,"hrv":35}' \
    > "$ARTIFACT_ROOT/row_prediction.json"

# Batch prediction
uv run --no-sync python scripts/run_prediction_healthcare.py \
    --model-file "$MODEL" \
    --calibration-file "$CALIBRATION" \
    --preprocessing-file "$PREPROCESSING" \
    --data "$ARTIFACT_ROOT/results/runs/healthcare/regression/healthcare_rows.csv" \
    --subset test \
    --output-dir "$ARTIFACT_ROOT/healthcare_inference" \
    > /dev/null
```


## Dataset configurations

Each dataset has its own YAML. The healthcare and education configurations
use the saved hyperparameters by default. `--tune` runs a new search.
The YAML also configures the MoE expert count and load-balancing weight. CLI values override YAML values. `--dataset` selects
the default YAML when `--config` is omitted.

| Dataset | Config | Predictors |
|---|---|---|
| Healthcare | [hygeia_healthcare.yaml](configs/hygeia_healthcare.yaml) | `hr`, `minHr`, `maxHr`, `avgHr`, `medianHr`, `hrv` |
| Education | [hygeia_education.yaml](configs/hygeia_education.yaml) | `hr`, `minHr`, `maxHr`, `medianHr`, `hrv`, `daily_steps`, `daily_sleep` |

Within each person, the newest ceil(20%) of observations are test rows. The last
ceil(25%) of the remaining development rows calibrate MCCP, while earlier rows train
the model. Imputation, scaling and optional parameter search fit only on proper
training rows.

## Models

| Family | Names accepted by `--model` / `--models` |
|---|---|
| Point regression | Random Forest, Extra Trees, Histogram Gradient Boosting, Neural Network (sklearn MLP), Ridge Regression, Linear Regression, XGBoost, CatBoost |
| Quantile DNN | 4-Layer-DNN, Shared DNN, ID-aware DNN, Personalised MoE |

Quote names containing spaces. Aliases include `rf`, `extra_trees`, `hgb`, `mlp`,
`ridge`, `linear`, `xgb`, `cat`, `dnn`, `shared`, `idaware` and `moe`. `all` selects all twelve models. The point regressors, including the sklearn
MLP, learn one stress-index prediction per row. Their base quantiles come from
the distribution of predictions across participant-bootstrap fits. The four
PyTorch DNNs learn both quantiles directly with pinball loss. Repeated dropout
passes supply the base bounds for MCCP calibration, and the midpoint supplies
the stress-index point estimate.


### How each quantile model works

- **4-Layer-DNN**: A single network trained on pooled rows with equal weight per row. It uses the physiological features.
- **Shared DNN**: A single network uses physiological features for everyone. Each person's rows receive equal total weight in training.
- **ID-aware DNN**: The shared quantile network also receives a learned embedding for a known user ID.
- **Personalised MoE**: A router uses the physiological inputs and user embedding to weight the quantile outputs of several small experts. A balancing penalty encourages the router to use multiple experts.

The 4-Layer-DNN, Shared DNN and ID-aware DNN use hidden layers 64/32/16.
Shared, ID-aware and MoE training balances contributions per ID. The default
PyTorch settings are 500 epochs, 0.1 dropout and Adam with learning rate 0.003.

## Training arguments

[`scripts/run_healthcare.py`](scripts/run_healthcare.py) and
[`scripts/run_train_healthcare.py`](scripts/run_train_healthcare.py) share the
training options below. `--mode` applies only to `run_healthcare.py`.
Defaults come from the bundled HYGEIA configurations.

| Argument | Meaning and default |
|---|---|
| `--mode {full,train-calibrate}` | `full` (default) trains, calibrates and evaluates the held-out rows. `train-calibrate` stops after saving calibrated artifacts and split data. |
| `--dataset {healthcare,education,both}` | Choose the dataset. When omitted, the supplied configuration files determine the selection, or it defaults to `healthcare`. |
| `--config PATH [PATH ...]` | Dataset YAML or JSON. Supply at most one file per dataset. Datasets without an explicit file use the bundled configuration. |
| `--data PATH [PATH ...]` | Source CSV or a directory containing the standard CSVs. For both datasets, pass a directory or two files with `healthcare` and `education` in their respective names. Defaults to the repository datasets. |
| `--models NAME [NAME ...]`, `--model ...` | Model names/aliases, or `all`. Default: all twelve models for training. |
| `--features COLUMN [COLUMN ...]` | Override the configured feature list with unique, supported physiological columns present in every selected CSV. |
| `--seeds INT [INT ...]` | One or more distinct fitting seeds. Default: `42 43 44 45 46`. |
| `--mc-samples INT` | Participant-bootstrap ensemble size for point regressors. At least two. Default: `20`. |
| `--dropout-samples INT` | Maximum stochastic dropout draws for quantile DNN calibration and prediction. The standalone trainer records this setting for later use. Default: `100`. |
| `--epochs INT` | PyTorch DNN training epochs. Default: `500`. The sklearn MLP uses its configured estimator settings. |
| `--jobs INT` | CPU thread limit for point regressors and optional feature selection. Default: `4`. PyTorch runs use one intra-op thread. |
| `--alpha FLOAT` | Lower base quantile and CQR miscoverage target. The upper base quantile is `1 - alpha`. Default: `0.05`, giving 5%/95% base quantiles and a 95% nominal CQR target. Must lie in `(0, 0.5)`. |
| `--calibration-fraction FLOAT` | Latest fraction of development observations reserved for calibration within each ID. Must lie in `(0, 1)`. Default: `0.25`. The newest 20% are still reserved for testing. |
| `--tune` | Search the configured point-regressor grids using rolling-origin cross-validation on proper training rows. Off by default. |
| `--tune-objective {rmse,acc5}` | Rank candidates during parameter search by lowest RMSE or highest Acc@5 (absolute error at most five). Default: `rmse`. |
| `--output-dir PATH` | Write run metadata and split tables, plus predictions and metrics in full mode. The default is `results/runs/<dataset>` or `results/runs/hygeia` for both. The standalone trainer appends `-trained` and `--mode train-calibrate` appends `-calibrated` to the default directory name. |
| `--artifact-root PATH` | Root for `models/` and the training sidecars. Combined runs also create `calibration_results/` and `preprocessing/` here. Defaults to the current directory. |
| `-h`, `--help` | Show the options for that script. |

## Calibration arguments

[`scripts/run_calibrate_healthcare.py`](scripts/run_calibrate_healthcare.py)
loads fitted HYGEIA weights with their matching `training.json` and writes
`calibration.csv` and `preprocessing.json` for inference.

| Argument | Meaning and default |
|---|---|
| `--model-file PATH [PATH ...]` | Required. One or more fitted HYGEIA `model.pt` or `model.joblib` files. |
| `--training-file PATH [PATH ...]` | Matching `training.json` for each model, in the same order as `--model-file`. Defaults to the `training.json` beside each model. |
| `--data PATH [PATH ...]` | Original CSV, a split export, or a held-out CSV with `--calibration-only`. A directory must contain the standard dataset filenames. For two explicit CSVs, include `healthcare` and `education` in their respective names. Defaults to the saved original CSV path for each model. |
| `--calibration-only` | Treat all rows of an explicit `--data` CSV as held-out calibration observations. Requires `userId`, `effectiveDatetime`, `stress_index` in `[0, 100]`, and the fitted feature columns. |
| `--artifact-root PATH` | Root for `calibration_results/` and `preprocessing/`. Defaults to the root inferred from the standard `models/` layout, or the current directory for models stored elsewhere. |
| `--alpha FLOAT` | CQR miscoverage in `(0, 0.5)`. Defaults to the trained value. An override recomputes the base quantiles for point regressors. Quantile DNNs require their training value. |
| `--dropout-samples INT` | Maximum number of DNN dropout draws during calibration and subsequent inference. Defaults to the saved setting. |
| `--jobs INT` | Thread limit for point-regressor calibration. Default: `4`. |
| `-h`, `--help` | Show calibration options. |

## Outputs and saved-model inference

All training runs write `metadata.json` and feature and split data under `--output-dir`.
Full mode also writes `predictions.csv/json`, `metrics_by_run.csv/json`,
`metrics_summary.csv` and `summary.json`. The metric summary reports the mean
and sample standard deviation across fitting seeds. With one seed, the mean
is that run's metric and the sample standard deviation is unavailable
(blank in CSV and `null` in JSON). The prediction exports include row identity,
point predictions, raw bounds, calibrated bounds, and `q_hat`.

Inference uses three matching files per dataset, model, and seed under
`--artifact-root`.

| File | Contents |
|---|---|
| `models/<dataset_name>/<model_name>/seed_XX/model.pt` | PyTorch state dictionary. Classical regressors use `model.joblib` for the fitted baseline and bootstrap estimators. |
| `preprocessing/<dataset_name>/<model_name>/seed_XX/preprocessing.json` | Feature order, fitted imputation and scaling parameters, and the metadata needed to restore the model. |
| `calibration_results/<dataset_name>/<model_name>/seed_XX/calibration.csv` | Saved `q_hat`, `alpha`, calibration count, seed, and fingerprints linking the three files. |

Training also saves `training.json` beside each model with the fitted feature
transforms and original split. Keep it with pretrained weights for later calibration.

### Runtime healthcare prediction

`scripts/run_prediction_healthcare.py` loads the three files once and applies
the saved correction through the MCCP prediction stage. It accepts a JSON
object, a CSV or JSON table, or a stream of JSON objects. Supply the same
feature columns used during training. A timestamp, user ID, and observed stress
value are optional for global models. ID-aware DNN and MoE need a trained user
ID. With a table, the script predicts each row in input order using the saved
feature transforms.
MC dropout draws depend on batch size and row order.

The script emits JSON to stdout and can also save CSV and JSON files.
Use `--subset test` to replay the held-out rows of a feature table with roles.

| Runtime argument | Meaning and default |
|---|---|
| `--model-file PATH` | Required. Fitted `model.pt` or `model.joblib`. |
| `--calibration-file PATH` | Required for modular models. Matching per-seed correction from `calibration_results/`. |
| `--preprocessing-file PATH` | Required for modular models. Matching feature transforms from `preprocessing/`. |
| `--seed INT` | Check the seed of a modular artifact or select a seed from a legacy bundle. A legacy bundle defaults to its first saved seed. |
| `--data PATH` | Input CSV or JSON file. Use `-` for standard input with an explicit format. |
| `--subset {all,test}` | Select all input rows (default) or only rows marked `role=test` in a `--data` table. |
| `--row JSON` | One feature object. |
| `--stream` | Read one JSON object per stdin line and flush a JSON response per request. An invalid request returns an error response while the stream continues. |
| `--input-format {auto,csv,json}` | Format for `--data`. `auto` (default) uses the `.csv` or `.json` extension. Specify `csv` or `json` for stdin or a file without a matching extension. |
| `--output-dir PATH` | For `--data` or `--row`, save `predictions.csv`, `predictions.json`, `metadata.json`, and `summary.json`. Redirect stdout to record a stream. |
| `-h`, `--help` | Show runtime options. |

Choose exactly one of `--data`, `--row`, or `--stream`. A legacy aggregate
`model.joblib` supplied with `--model-file` contains the model, transforms, and
saved calibration.

## Plotting

The interval plotter accepts prediction CSV or JSON. When the input has multiple
models, `--model` must select one by its saved name. When a dataset has multiple seeds, choose one with
`--seed` or use `--average-seeds` to plot the mean prediction and bounds across
matched rows. `--stage` selects `baseline`, `mc_before`, or `mccp_after` (the
default). Bounds use the stored base quantile levels in their legend labels.
Use `--nominal-coverage` to put a coverage target in the legend instead.
`--show-imputed` includes flagged imputed observations in either plotter.

```bash
uv run --no-sync scripts/plot_prediction_intervals.py outputs/hygeia/results/predictions.csv \
  --dataset healthcare \
  --model XGBoost \
  --stage mccp_after \
  --average-seeds \
  --ylim 0 100 \
  --output-dir outputs/hygeia/plots/mccp_after
```

For a single-seed run, replace `--average-seeds` with `--seed 42` using the
seed you trained with.

### Baseline Acc@5 tolerance band

[`scripts/plot_baseline_band.py`](scripts/plot_baseline_band.py) averages each
baseline prediction across fitting seeds and draws a light-blue tolerance band
of ±5 stress-index units. Green dots are at most five units from the mean
prediction and red crosses are farther away. The plots preserve each original
observation and need at least two complete matched seeds.
`--baseline-error-tolerance` changes both the band half-width and the marker
threshold. For calibrated prediction intervals, plot stage `mccp_after` with
`plot_prediction_intervals.py`.

## Run with Docker

You may build the docker container with


```bash
docker build --progress=plain -f docker/Dockerfile -t mccp-hygeia:local .
```

Then you may run it from the repository root:

```bash
mkdir -p outputs/docker_seed17

docker run --rm --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$(pwd)/datasets/project_hygeia,dst=/data,readonly" \
  --mount "type=bind,src=$(pwd)/outputs/docker_seed17,dst=/work" \
  mccp-hygeia:local scripts/run_healthcare.py \
  --mode full --dataset healthcare \
  --data /data/ai4work_healthcare_completed.csv \
  --model XGBoost --seeds 17 \
  --artifact-root /work --output-dir /work/results
```

## Separate QoL evaluation

QoL data and results were evaluated separately and are excluded from this
repository and its Docker images. See the [dataset note](datasets/README.md#separate-qol-evaluation)
for the download and preprocessing requirements for further evaluation.

## Package Information

- Package Name: mccp-lib: HYGEIA
- Author: Alexia Toumpa
- Email: alexia.toumpa@york.ac.uk
- License: MIT
- Repository: https://github.com/alexiatoumpa/mccp_lib
