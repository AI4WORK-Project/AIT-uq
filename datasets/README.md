# Datasets and retained regression results

[`scripts/run_healthcare.py`](../scripts/run_healthcare.py) accepts the HYGEIA
healthcare and education CSVs. Inputs are read in place, and source hashes are
recorded in metadata. Source files and supplied stress-index targets are not
rewritten.

## Configuration

Each HYGEIA dataset has its own configuration:

| Use case | Configuration | Adapter |
|---|---|---|
| HYGEIA healthcare | [hygeia_healthcare.yaml](../configs/hygeia_healthcare.yaml) | Tracked `scripts/run_healthcare.py` |
| HYGEIA education | [hygeia_education.yaml](../configs/hygeia_education.yaml) | Tracked `scripts/run_healthcare.py` |

Features, selected hyperparameters, splits and tuning grids belong to the use
case configuration.

## HYGEIA completed CSVs

| File | Source rows | Columns | Source IDs | Rows with ID and target | IDs with target |
|---|---:|---:|---:|---:|---:|
| [`project_hygeia/ai4work_healthcare_completed.csv`](project_hygeia/ai4work_healthcare_completed.csv) | 2,928 | 33 | 20 | 2,928 | 20 |
| [`project_hygeia/ai4work_education_completed.csv`](project_hygeia/ai4work_education_completed.csv) | 3,862 | 41 | 36 | 2,512 | 18 |

The corresponding
[`ai4work_healthcare_completed_mean.csv`](project_hygeia/ai4work_healthcare_completed_mean.csv)
and [`ai4work_education_completed_mean.csv`](project_hygeia/ai4work_education_completed_mean.csv)
contain **20** and **36** person-level rows. Means use every available numeric
value per ID; 18 education IDs retain a missing stress target because all their
source targets are missing. Boolean fields are fractions, categorical metadata
is retained when constant, and observation counts/date ranges describe each
group. Source checksums and per-feature observation counts are recorded in
[`mean_datasets_metadata.json`](project_hygeia/mean_datasets_metadata.json).

| Dataset | Fixed predictors |
|---|---|
| Healthcare | `hr`, `minHr`, `maxHr`, `avgHr`, `medianHr`, `hrv` |
| Education | `hr`, `minHr`, `maxHr`, `medianHr`, `hrv`, `daily_steps`, `daily_sleep` |

Each person's observations are ordered by date and source CSV row. The newest
ceil(20%) are test rows. The last ceil(25%) of the remaining development rows are
calibration rows; earlier rows are proper training.

User IDs, timestamps, questionnaire responses, demographics and provenance flags
are excluded from the physiological predictors. ID-aware DNN/MoE separately use
learned ID embeddings for known training IDs. The chronological split evaluates
later observations of known people.

## Retained model results

The following tables include **all twelve model families** in the completed HYGEIA
comparison: eight classical regressors, 4-Layer-DNN, Shared DNN, ID-aware DNN and
Personalised MoE.

- Every value is **mean ± sample STD across fitting seeds 42–46**.
- MAE, RMSE, R² and Acc@5 are the **MCCP point metrics**.
- Coverage and width compare the ordinary baseline against MCCP, matching the earlier tables. For point regressors, the ordinary baseline has no interval, so both interval columns are
**N/A**.
- The MC bootstrap interval before calibration is the `mc_before` stage
in the generated metric CSVs.

### Healthcare: all twelve models

**Train: 1,746; calibration: 589; test: 593; total usable rows: 2,928.** All
models use the same six HR predictors and chronological row roles above.

| Model | #Samples | MAE | RMSE | R² | Acc@5 (%) | Cov. w/o MCCP | Interval Width w/o MCCP | Cov. w/ MCCP | Interval Width w/ MCCP |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | 593 | 6.275 ± 0.127 | 9.738 ± 0.111 | 0.081 ± 0.021 | 64.32 ± 1.75% | N/A | N/A | 94.33 ± 0.35% | 44.35 ± 0.99 |
| Extra Trees | 593 | 6.167 ± 0.111 | 9.687 ± 0.084 | 0.091 ± 0.016 | 65.77 ± 1.72% | N/A | N/A | 94.27 ± 0.32% | 43.21 ± 0.87 |
| Histogram Gradient Boosting | 593 | 6.250 ± 0.118 | 9.736 ± 0.098 | 0.082 ± 0.018 | 63.81 ± 1.92% | N/A | N/A | 94.20 ± 0.26% | 44.67 ± 0.40 |
| Neural Network | 593 | 6.351 ± 0.069 | 9.908 ± 0.051 | 0.049 ± 0.010 | 66.91 ± 0.97% | N/A | N/A | 93.22 ± 0.22% | 44.54 ± 0.69 |
| Ridge Regression | 593 | 6.327 ± 0.067 | 10.143 ± 0.017 | 0.003 ± 0.003 | 68.33 ± 0.81% | N/A | N/A | 93.42 ± 0.17% | 45.30 ± 0.40 |
| Linear Regression | 593 | 6.327 ± 0.067 | 10.143 ± 0.017 | 0.003 ± 0.003 | 68.33 ± 0.81% | N/A | N/A | 93.42 ± 0.17% | 45.30 ± 0.40 |
| XGBoost | 593 | 6.272 ± 0.120 | 9.695 ± 0.107 | 0.090 ± 0.020 | 63.07 ± 2.07% | N/A | N/A | 94.30 ± 0.25% | 44.41 ± 0.46 |
| CatBoost | 593 | 6.203 ± 0.113 | 9.682 ± 0.094 | 0.092 ± 0.017 | 64.76 ± 1.81% | N/A | N/A | 94.37 ± 0.49% | 43.76 ± 1.13 |
| 4-Layer-DNN | 593 | 8.612 ± 0.334 | 11.085 ± 0.466 | -0.192 ± 0.098 | 39.53 ± 1.18% | 91.60 ± 0.53% | 29.53 ± 0.73 | 95.72 ± 0.31% | 40.85 ± 0.71 |
| Shared DNN | 593 | 7.383 ± 0.291 | 9.973 ± 0.360 | 0.036 ± 0.071 | 45.56 ± 0.97% | 90.42 ± 0.30% | 28.22 ± 0.65 | 96.29 ± 0.32% | 41.92 ± 0.96 |
| ID-aware DNN | 593 | 8.292 ± 0.211 | 11.791 ± 0.313 | -0.347 ± 0.072 | 52.65 ± 2.10% | 87.15 ± 1.06% | 22.53 ± 0.53 | 94.40 ± 0.51% | 31.98 ± 2.31 |
| Personalised MoE | 593 | 8.419 ± 0.151 | 11.827 ± 0.191 | -0.355 ± 0.044 | 50.73 ± 1.42% | 86.51 ± 1.51% | 23.18 ± 0.48 | 94.70 ± 0.81% | 30.10 ± 1.62 |

### Education: all twelve models

**Train: 1,495; calibration: 507; test: 510; total usable rows: 2,512.** All
models use the same seven predictors and chronological row roles above.

| Model | #Samples | MAE | RMSE | R² | Acc@5 (%) | Cov. w/o MCCP | Interval Width w/o MCCP | Cov. w/ MCCP | Interval Width w/ MCCP |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | 510 | 7.022 ± 0.070 | 9.379 ± 0.080 | 0.696 ± 0.005 | 47.29 ± 1.35% | N/A | N/A | 90.43 ± 1.23% | 31.40 ± 0.73 |
| Extra Trees | 510 | 6.888 ± 0.059 | 9.175 ± 0.073 | 0.709 ± 0.005 | 48.86 ± 1.56% | N/A | N/A | 90.43 ± 0.26% | 30.82 ± 0.74 |
| Histogram Gradient Boosting | 510 | 7.065 ± 0.091 | 9.448 ± 0.080 | 0.691 ± 0.005 | 48.31 ± 2.05% | N/A | N/A | 89.49 ± 0.78% | 30.64 ± 0.45 |
| Neural Network | 510 | 7.098 ± 0.039 | 9.368 ± 0.080 | 0.697 ± 0.005 | 47.61 ± 1.14% | N/A | N/A | 89.14 ± 0.41% | 30.21 ± 0.69 |
| Ridge Regression | 510 | 9.064 ± 0.057 | 11.894 ± 0.092 | 0.511 ± 0.008 | 40.31 ± 0.69% | N/A | N/A | 88.90 ± 0.79% | 38.75 ± 1.06 |
| Linear Regression | 510 | 9.061 ± 0.055 | 11.894 ± 0.093 | 0.511 ± 0.008 | 40.39 ± 0.66% | N/A | N/A | 88.82 ± 1.09% | 38.73 ± 0.94 |
| XGBoost | 510 | 7.244 ± 0.079 | 9.541 ± 0.057 | 0.685 ± 0.004 | 46.78 ± 1.64% | N/A | N/A | 89.96 ± 1.09% | 31.56 ± 1.23 |
| CatBoost | 510 | 7.131 ± 0.067 | 9.392 ± 0.074 | 0.695 ± 0.005 | 47.06 ± 1.39% | N/A | N/A | 90.98 ± 0.83% | 31.84 ± 1.04 |
| 4-Layer-DNN | 510 | 6.971 ± 0.143 | 9.237 ± 0.110 | 0.705 ± 0.007 | 47.22 ± 1.19% | 85.37 ± 1.05% | 25.10 ± 0.64 | 90.86 ± 0.89% | 29.50 ± 0.69 |
| Shared DNN | 510 | 7.262 ± 0.151 | 9.475 ± 0.178 | 0.690 ± 0.012 | 45.45 ± 1.31% | 85.69 ± 0.50% | 26.45 ± 0.96 | 88.82 ± 0.84% | 28.91 ± 0.72 |
| ID-aware DNN | 510 | 5.567 ± 0.098 | 7.647 ± 0.172 | 0.798 ± 0.009 | 57.33 ± 1.39% | 84.82 ± 1.90% | 19.73 ± 0.59 | 90.78 ± 1.08% | 23.46 ± 1.11 |
| Personalised MoE | 510 | 5.632 ± 0.226 | 7.726 ± 0.242 | 0.794 ± 0.013 | 57.14 ± 1.92% | 79.45 ± 1.28% | 17.73 ± 0.68 | 90.08 ± 1.33% | 23.22 ± 0.40 |

## Separate QoL evaluation

QoL datasets and results were evaluated **separately** and are excluded from Docker images. Download the QoL datasets in the Files section
of [QoL_Stress v1.0.0 on PhysioNet](https://www.physionet.org/content/qol-stress/1.0.0/).
Extract it locally so the CSVs are in `datasets/qol_stress_dataset/data/`.

For evaluation, match ECG, EDA and Fitbit heart-rate features to PSS-14 scores
(`pss_14.csv`) by participant, or to STAI scores (`stai.csv`) by participant and
phase. Keep participants separate across training, calibration and test splits.
