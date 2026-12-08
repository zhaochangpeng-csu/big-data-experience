#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT_DIR"
DEVICE=${DEVICE:-cpu}
for seed in 41 42 43; do
  python common/train_research.py --data data/confirmation/alibaba_100.csv --out "runs/confirm/raw_huber_${seed}" --model raw_huber --seed "$seed" --device "$DEVICE"
  python common/evaluate_test.py --data data/confirmation/alibaba_100.csv --mask data/confirmation/observed_mask.npz --checkpoint "runs/confirm/raw_huber_${seed}/best.pt" --out "runs/final_eval/confirm/raw_huber_${seed}" --device "$DEVICE"
done
