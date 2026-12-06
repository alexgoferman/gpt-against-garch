#!/usr/bin/env bash
# Final Chronos runs on the class Jetstream2 GPU: environment, data, three exact-method forecasts, scores.
# Run from the repository root:   bash chronos/run_jetstream2.sh
# Needs data/raw/49_Industry_Portfolios_Daily.csv and chronos/checkpoints/lr1e-4/run-0/checkpoint-2000/.
#
set -euo pipefail
cd "$(dirname "$0")/.."
source chronos/jetstream2_env.sh                 # .venv that reuses torch from the shared ~/env; records the environment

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
