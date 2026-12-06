#!/bin/bash
# Runs notebooks in order without the Jupyter screen (class GPU machine). Each one is saved as <name>_run.ipynb
# with all its printed output and plots. Stops at the first notebook that fails.
# Usage:  bash run_on_gpu.sh 1_data 2_step_sizes 3_scaling_laws
source ~/neel-venv/bin/activate
cd "$(dirname "$0")/notebooks" || exit 1
for nb in "$@"; do
  echo "=== $nb started $(date)"
  papermill "$nb.ipynb" "${nb}_run.ipynb" -k neel-p4v4 --log-output || { echo "=== $nb FAILED $(date)"; exit 1; }
  echo "=== $nb finished $(date)"
done
