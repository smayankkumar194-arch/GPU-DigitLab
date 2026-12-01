#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results
for device in cpu cuda; do
  python -u main.py --device "$device" --dataset mnist --epochs 3 --seed 42 --batch-size 128 --output "results/benchmark_$device" 2>&1 | tee "results/benchmark_$device.log"
done
