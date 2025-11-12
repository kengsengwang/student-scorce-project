#!/usr/bin/env bash
set -euo pipefail

echo "======================================="
echo " Step 0: Activate env (py311env)"
echo "======================================="
# If your prompt already shows (py311env), this is harmless.
source /c/Users/DELL/miniforge3/Scripts/activate py311env
python -V

echo "======================================="
echo " Step 1: Preprocess"
echo "======================================="
python main.py --config config.yaml preprocess

echo "======================================="
echo " Step 2: Train all models"
echo "======================================="
python main.py --config config.yaml train-all

echo "======================================="
echo " Step 3: Predict with best (rf)"
echo "======================================="
python main.py --config config.yaml predict --model rf --out_csv artifacts/preds_rf.csv

echo "======================================="
echo " Step 4: Evaluate (summary table)"
echo "======================================="
python main.py --config config.yaml evaluate

echo "======================================="
echo " Done!  See ./artifacts for outputs."
echo "======================================="
