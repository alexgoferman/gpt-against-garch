#!/usr/bin/env bash
# Final Chronos runs on the class Jetstream2 GPU: environment, data, three exact-method forecasts, scores.
# Run from the repository root:   bash chronos/run_jetstream2.sh
# Needs data/raw/49_Industry_Portfolios_Daily.csv and chronos/checkpoints/lr1e-4/run-0/checkpoint-2000/.
#
# Class machine rules: torch is preinstalled in ~/env and shared, so it is not reinstalled. A local .venv
# borrows ~/env's packages through a .pth file; our pinned versions install into .venv only, so the shared
# ~/env is not changed.
set -euo pipefail
cd "$(dirname "$0")/.."

# 1. Environment
BASE=${CLASS_ENV:-$HOME/env}/bin/python
[ -d .venv ] || "$BASE" -m venv .venv
"$BASE" -c "import site; print(site.getsitepackages()[0])" > "$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')/class_env.pth"
source .venv/bin/activate
pip install -q -r requirements.txt
python -c "import torch, pandas; assert torch.cuda.is_available(), 'no GPU found'; print('GPU:', torch.cuda.get_device_name(0), '| torch', torch.__version__, '| pandas', pandas.__version__)"

# 2. Record the environment for the report
mkdir -p chronos/results
{ date; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; python --version; pip freeze; } > chronos/results/environment_jetstream2.txt

# 3. Data
python data/preprocess.py

# 4. Forecasts on the test period (exact quantiles)
cd chronos
python -u src/chronos_exact.py --name chronos_mini_public
python -u src/chronos_exact.py --model amazon/chronos-t5-tiny --name chronos_tiny_public
python -u src/chronos_exact.py --model checkpoints/lr1e-4/run-0/checkpoint-2000 --name chronos_ft
cd ..

# 5. Scores with the shared rules (adds the random walk)
python evaluation/score_tables.py \
    chronos/results/forecasts/chronos_mini_public_value_test.parquet \
    chronos/results/forecasts/chronos_tiny_public_value_test.parquet \
    chronos/results/forecasts/chronos_ft_value_test.parquet \
    --out chronos/results/test_exact_jetstream2.csv
echo "Done. Results: chronos/results/test_exact_jetstream2.csv (+ _dm.csv), environment_jetstream2.txt"
