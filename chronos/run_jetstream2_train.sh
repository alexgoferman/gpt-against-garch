#!/usr/bin/env bash
# Full Chronos pipeline on the class Jetstream2 GPU: fine-tune 3 learning rates, pick the checkpoint on the
# validation period, forecast the test period, score.  ~1 A100 hour.
# Run from the repository root:   bash chronos/run_jetstream2_train.sh
# Needs data/raw/49_Industry_Portfolios_Daily.csv. Re-running skips finished training runs and forecasts.
set -euo pipefail
cd "$(dirname "$0")/.."
source chronos/jetstream2_env.sh
python data/preprocess.py

cd chronos
# 1. Amazon's training script, same commit as the earlier runs
if [ ! -d chronos-forecasting ]; then
    git clone -q https://github.com/amazon-science/chronos-forecasting
    git -C chronos-forecasting checkout -q 1224fafa91e1ecd6674f5204066b159e40b5e4a1
fi
python src/prepare_finetune_data.py --start 1970-01-01            # 1970-2010 train, 2011-2015 val (Arrow)

# 2. Fine-tune: 3 learning rates x 5,000 steps, a checkpoint every 1,000 steps
OUT=checkpoints_jetstream2
for lr in 1.0e-5 3.0e-5 1.0e-4; do
    tag=$(python -c "print(f'{float(\"$lr\"):.0e}'.replace('e-0', 'e-'))")       # 1.0e-5 -> 1e-5
    cfg=configs/jetstream2-lr$tag.yaml
    sed -e "s|^learning_rate:.*|learning_rate: $lr|" \
        -e "s|^output_dir:.*|output_dir: ./$OUT/lr$tag/|" \
        -e "s|^torch_compile:.*|torch_compile: false|" \
        configs/chronos-t5-mini-finetune.yaml > "$cfg"
    if [ -d "$OUT/lr$tag/run-0/checkpoint-final" ]; then echo "skip lr $tag (trained)"; continue; fi
    rm -rf "$OUT/lr$tag"
    python chronos-forecasting/scripts/training/train.py --config "$cfg"
done

# 3. Training and validation loss of every checkpoint
CKPTS=$(ls -d $OUT/lr*/run-0/checkpoint-[0-9]*)
python src/validation_loss.py --models amazon/chronos-t5-mini $CKPTS --out results/loss_by_checkpoint_jetstream2.csv

# 4. Pick the checkpoint: exact-method CRPS on the full validation period
fc() { [ -f "results/forecasts/$2_value_$3.parquet" ] || python -u src/chronos_exact.py --period "$3" --model "$1" --name "$2"; }
fc amazon/chronos-t5-mini js_zs_mini val
for d in $CKPTS; do
    name=$(echo "$d" | sed -E 's|.*/lr([^/]+)/run-0/checkpoint-([0-9]+)|js_ft_lr\1_s\2|')
    fc "$d" "$name" val
done
cd ..
python evaluation/score_tables.py chronos/results/forecasts/js_*_value_val.parquet --period val \
    --out chronos/results/val_exact_jetstream2.csv
BEST=$(python - <<'EOF'
import pandas as pd
t = pd.read_csv("chronos/results/val_exact_jetstream2.csv", index_col=0)
best = t.filter(like="js_ft_", axis=0)["CRPS"].idxmin()          # e.g. js_ft_lr1e-4_s2000
lr, step = best[len("js_ft_lr"):].split("_s")
print(f"checkpoints_jetstream2/lr{lr}/run-0/checkpoint-{step}")
EOF
)
echo "best checkpoint: $BEST"
echo "$BEST" > chronos/results/best_checkpoint_jetstream2.txt

# 5. Test period: public mini and tiny, and the chosen fine-tuned checkpoint
cd chronos
fc amazon/chronos-t5-mini chronos_mini_public test
fc amazon/chronos-t5-tiny chronos_tiny_public test
python -u src/chronos_exact.py --period test --model "$BEST" --name chronos_ft_jetstream2
cd ..
python evaluation/score_tables.py \
    chronos/results/forecasts/chronos_mini_public_value_test.parquet \
    chronos/results/forecasts/chronos_tiny_public_value_test.parquet \
    chronos/results/forecasts/chronos_ft_jetstream2_value_test.parquet \
    --out chronos/results/test_final_jetstream2.csv
echo "Done: chronos/results/{loss_by_checkpoint,val_exact,test_final}_jetstream2.csv, best_checkpoint_jetstream2.txt"
