#!/usr/bin/env bash
set -euo pipefail

# -------------------------------------------------------------------
# Clean submission structure for student_scorce_project
# -------------------------------------------------------------------

# Create a timestamped log file
LOG="cleanup_$(date +%Y%m%d_%H%M%S).log"
echo "Logging to: $LOG"
exec > >(tee -a "$LOG") 2>&1

echo "======================================"
echo " Current repo structure (top level)"
echo "======================================"

# Show current top-level structure
if command -v tree >/dev/null 2>&1; then
  tree -L 2 -I '.git|__pycache__|*.pyc'
else
  find . -maxdepth 2 -mindepth 1 \
    ! -path "./.git*" \
    ! -path "./__pycache__*" \
    ! -name "*.pyc" \
    -printf "%P\n" | sort
fi

echo
echo "======================================"
echo " Removing top-level files/folders not needed"
echo "======================================"

# Items the examiner does NOT want included
TO_DELETE=(
  ".ipynb_checkpoints"
  "artifacts"
  "data"
  "config.yaml"
  "environment.yml"
  "predictions.csv"
  "main.py"
)

for path in "${TO_DELETE[@]}"; do
  if [ -e "$path" ]; then
    echo "  Deleting: $path"
    rm -rf "$path"
  else
    echo "  (Not found, skipping): $path"
  fi
done

echo
echo "======================================"
echo " Removing caches and checkpoints anywhere in repo"
echo "======================================"

# Remove __pycache__ directories
echo "  Removing all __pycache__ directories..."
find . -type d -name "__pycache__" -prune -exec rm -rf {} +

# Remove .ipynb_checkpoints directories
echo "  Removing all .ipynb_checkpoints directories..."
find . -type d -name ".ipynb_checkpoints" -prune -exec rm -rf {} +

# Remove .pyc files
echo "  Removing all *.pyc files..."
find . -type f -name "*.pyc" -delete

echo
echo "======================================"
echo " New repo structure (top level)"
echo "======================================"

if command -v tree >/dev/null 2>&1; then
  tree -L 2 -I '.git|__pycache__|*.pyc'
else
  find . -maxdepth 2 -mindepth 1 \
    ! -path "./.git*" \
    ! -path "./__pycache__*" \
    ! -name "*.pyc" \
    -printf "%P\n" | sort
fi

cat << 'ENDMSG'

Expected final submission layout:

.github/
src/                  (all ML pipeline .py files)
README.md
eda.ipynb
requirements.txt
run.sh

Unwanted folders/files (artifacts, data, environment.yml,
config.yaml, predictions.csv, .ipynb_checkpoints, __pycache__, *.pyc)
have been removed.

ENDMSG

# -------------------------------------------------------------------
# Optional: git add + commit
# -------------------------------------------------------------------
echo
read -rp "Do you want to git add + commit these clean-up changes now? [y/N] " ans
if [[ "${ans:-N}" =~ ^[Yy]$ ]]; then
  echo
  echo "Running: git status"
  git status

  echo
  echo "Running: git add -A"
  git add -A

  echo
  echo "Running: git commit"
  git commit -m "Clean submission structure: remove artifacts and temp files" || {
    echo "git commit failed (maybe nothing to commit)."
  }

  echo
  echo "Final git status:"
  git status
else
  echo "Skipped git commit. You can commit manually later with:"
  echo "  git add -A && git commit -m \"Clean submission structure\""
fi

