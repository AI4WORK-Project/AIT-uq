#!/usr/bin/env bash

# Exit immediately if a command fails
set -e

# Activate virtual environment
source ~/.virtualenvs/mccp/bin/activate

# SEEDS=(42 123 456 789 1011)
SEEDS=(789 1011)

for SEED in "${SEEDS[@]}"; do
  python scripts/run_mccp.py \
    --config "./configs/mc10.yaml" \
    --model_data_config "./configs/qdc_detection.yaml" \
    --n_samples 150 \
    --mode "det_bbox" \
    --seed "$SEED" \
    --inference_mode "tta_realtime" \
    --tta_config "./configs/tta_default.yaml" \
    --conformal_prediction_cls "classthr" \
    --conformal_prediction_bbox "std" \
    --conformal_prediction_condition "boxbin" \
    --label_selection "mode" \
    --store_data \
    --experiment_id 1
done
