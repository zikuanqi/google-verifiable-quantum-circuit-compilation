#!/bin/bash
# b2f: build the full-scale DQI circuit and report timing/stats.
set -e
export PYTHONPATH="/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix:/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/verifiers:/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src"
PY=/home/kaggle/miniconda3/envs/py313/bin/python
ROOT=/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation
cd "$ROOT"
/usr/bin/time -v $PY src/b2_build.py results/b2_dqi.kmb 2>&1 | tail -20
ls -la results/b2_dqi.kmb
