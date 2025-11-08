cat > run.sh <<'BASH'
#!/usr/bin/env bash
# ================================================
# Student Score Prediction - End-to-End Pipeline
# ================================================
set -e

echo "🔹 Activating environment (py311env)..."
source C:/Users/DELL/miniforge3/Scripts/activate py311env

echo "🔹 Running pipeline..."
python -m src.main --config config.yaml

echo "✅ Pipeline completed successfully!"
BASH
chmod +x run.sh
