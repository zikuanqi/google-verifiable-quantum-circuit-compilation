#!/bin/bash
# Environment smoke test for the project.
P=/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation
echo "=== data dirs ==="
ls "$P/data" 2>/dev/null | head -8
echo "=== python ==="
/home/kaggle/miniconda3/envs/py313/bin/python --version
echo "=== kickmix ==="
PYTHONPATH="$P/data/kickmix" /home/kaggle/miniconda3/envs/py313/bin/python -c "import kickmix; print('kickmix OK', kickmix.__doc__.strip()[:40] if kickmix.__doc__ else '')"
echo "=== numpy/scipy ==="
/home/kaggle/miniconda3/envs/py313/bin/python -c "import numpy, scipy; print('numpy', numpy.__version__, 'scipy', scipy.__version__)"
echo "=== jax ==="
/home/kaggle/miniconda3/envs/py313/bin/python -c "import jax; print('jax', jax.__version__)" 2>&1 | tail -2
