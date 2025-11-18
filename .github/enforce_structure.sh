cat > enforce_structure.sh << 'EOF'
#!/usr/bin/env bash
set -euo pipefail

echo "======================================"
echo " Current repo structure (top level)"
echo "======================================"

# If 'tree' exists, use it; otherwise fall back to 'find'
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
echo " Removing files/folders not needed"
echo "======================================"

# Anything in this list will be removed if it exists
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

Expected submission layout (after clean-up):

.github/
src/                  (all your .py pipeline files)
README.md
eda.ipynb
requirements.txt
run.sh

Extra files like raw data, artifacts, environment.yml, config.yaml,
predictions.csv, and .ipynb_checkpoints have been removed.

ENDMSG
EOF
