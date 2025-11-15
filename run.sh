#!/usr/bin/env bash
set -e

ENV_NAME="scoreenv"

echo "======================================="
echo " Step 0: Activate env ($ENV_NAME)"
echo "======================================="

# Activate conda env (Git Bash on Windows)
source "$HOME/miniforge3/Scripts/activate" "$ENV_NAME"

python -V
echo

echo "======================================="
echo " Step 1: Preprocess"
echo "======================================="
python main.py --config config.yaml preprocess
echo

echo "======================================="
echo " Step 2: Train all models"
echo "======================================="
python main.py --config config.yaml train-all
echo

echo "======================================="
echo " Step 3: Evaluate models"
echo "======================================="
python main.py --config config.yaml evaluate
echo

echo "✅ Pipeline finished."
