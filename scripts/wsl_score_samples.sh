#!/bin/bash
# Quick smoke scoring of the official sample submissions (WSL).
#
# Full scoring is scripts/wsl_score_full.sh (B1 ~4 min, B2 ~5-10 min, B3 ~1 min).
# Here we shorten each benchmark so the whole run takes about one minute:
#   B1: only x <= 100,000 (num_shots must stay a multiple of batch_size=256)
#   B2: 4,096 shots instead of 102,400
#   B3: full (it is fast)
set -e
export PYTHONPATH="/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix:/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/verifiers"
PY=/home/kaggle/miniconda3/envs/py313/bin/python
V=/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/verifiers
S=/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/sample_submission
cd "$V"

echo "=== Benchmark I (invsqrt) quick smoke: x <= 100000 ==="
$PY invsqrt/verify_submission_invsqrt.py "$S/invsqrt.kmb" --max-x 100000 2>&1 | tail -12

echo ""
echo "=== Benchmark II (dqi) quick smoke: 4096 shots ==="
$PY dqi/verify_submission_dqi.py "$S/dqi.kmb" --num-shots 4096 2>&1 \
  | $PY -c "import json,sys; d=json.load(sys.stdin); print(json.dumps({k:d[k] for k in ('status','score','toffoli_count','num_qubits') if k in d}, indent=2))"

echo ""
echo "=== Benchmark III (dfthcsos) sample (full, fast) ==="
$PY dfthcsos/verify.py "$S/dfthcsos" 2>&1 | tail -14
