#!/bin/bash
# b2f: run the official DQI verifier on results/b2_dqi.kmb with given num-shots / workers
set -e
export PYTHONPATH="/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix:/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/verifiers:/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src"
PY=/home/kaggle/miniconda3/envs/py313/bin/python
ROOT=/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation
SHOTS=${1:-1024}
WORKERS=${2:-1}
OUT=${3:-$ROOT/results/b2_dqi_check.json}
cd "$ROOT/data/verifiers"
$PY dqi/verify_submission_dqi.py "$ROOT/results/b2_dqi.kmb" --num-shots "$SHOTS" \
  --max-workers "$WORKERS" 2>&1 | tee "$OUT" | tail -30
