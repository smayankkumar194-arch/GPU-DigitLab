#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results
python -u main.py --device cuda --dataset mnist --epochs 5 --output results/gpu "$@" 2>&1 | tee results/gpu.log
