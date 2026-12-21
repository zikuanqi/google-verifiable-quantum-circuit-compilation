#!/bin/bash
set -e
export PYTHONPATH=/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix
PY=/home/kaggle/miniconda3/envs/py313/bin/python
$PY - <<'PYEOF'
import kickmix as km, inspect
names = ['alloc_qubits','alloc_bits','free','cx','ccx','ccz','cz','x','z','swap','cswap','init_and','del_and','flip_if_equal','flip_if_greater_than','flip_if_less_than','iadd','isub','left_rotate','right_rotate','hmr','neg','neg_if','push_condition','pop_condition','multi_controlled_x','unary_iteration','ixor_gf2_mul','init_gf2_mul','del_gf2_mul','init_gf2_inverse','init_gf2_inverse_with_scaffold','del_gf2_inverse_with_scaffold','gf2_phase_by_product','reset','mark','init_gf2_div','del_gf2_div','init_gf2_div_with_scaffold','del_gf2_div_with_scaffold','init_lookup','del_lookup']
for name in names:
    f = getattr(km.CircuitBuilder, name, None)
    print('====', name, '====')
    d = getattr(f, '__doc__', None) or ''
    lines = [l for l in d.splitlines() if l.strip()]
    print('\n'.join(lines[:40]))
PYEOF
