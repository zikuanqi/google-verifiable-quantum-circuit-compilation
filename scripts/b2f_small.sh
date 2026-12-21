#!/bin/bash
# b2f: build + verify a small (m,n,degree) instance of the DQI decoder
# usage: bash scripts/b2f_small.sh M N DEG NUM_SHOTS [SKIP_BUILD]
set -e
export PYTHONPATH="/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix:/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/verifiers:/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src"
PY=/home/kaggle/miniconda3/envs/py313/bin/python
ROOT=/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation
cd "$ROOT"
M=${1:-255}; N=${2:-22}; DEG=${3:-8}; SHOTS=${4:-1024}; SKIP=${5:-0}
OUT=results/b2f_small.kmb
if [ "$SKIP" != "1" ]; then
  $PY src/b2_build.py "$OUT" --m "$M" --n "$N" --degree "$DEG"
fi
cd data/verifiers
$PY dqi/verify_submission_dqi.py "$ROOT/$OUT" --m "$M" --n "$N" --degree "$DEG" \
  --num-shots "$SHOTS" --batch-size 256 --max-workers 1 2>&1 | tail -30
