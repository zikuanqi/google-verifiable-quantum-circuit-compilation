#!/bin/bash
cd /mnt/d/kaggle/google-verifiable-quantum-circuit-compilation
PY=/home/kaggle/miniconda3/envs/py313/bin/python
for k in 3 4 5 8 11; do
  echo "=== STEPS=$k ==="
  $PY scripts/b2f_step2_test.py "$k" 2>&1 | tail -5
done
