#!/bin/bash
set -e
R=/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation
PY=/home/kaggle/miniconda3/envs/py313/bin/python
export PYTHONPATH="$R/data/kickmix:$R/data/verifiers"
cd "$R/data/verifiers"
$PY dfthcsos/verify.py "$R/data/community/mrmeows_qcc/extracted/sources/dfthcsos_8p6121_C59_submission/dfthcsos" 2>&1 | tail -30
