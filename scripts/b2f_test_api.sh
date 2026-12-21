#!/bin/bash
set -e
export PYTHONPATH="/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix:/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src"
PY=/home/kaggle/miniconda3/envs/py313/bin/python
$PY - <<'PYEOF'
import numpy as np
import kickmix as km

gf = km.GF2Field(12)
print('modulus', hex(gf.modulus), 'primitive', gf.primitive_element, 'degree', gf.degree)
for d in (4, 8, 12):
    g = km.GF2Field(d)
    print(d, hex(g.modulus), g.primitive_element)

# 1. gf2_phase_by_product op stats
b = km.CircuitBuilder()
x = b.alloc_qubits(12); y = b.alloc_qubits(12)
mask = b.alloc_bits(12)
b.gf2_phase_by_product(x, y, mask=mask, field=gf)
c = b.finish_circuit()
st = c.operation_statistics()
print('phase_by_product stats:', st.num_toffoli_like, st.num_t_like, st.num_non_clifford, len(c))
print({k: v for k, v in st.items()})
b.free(x); b.free(y); b.free(mask)

# 2. inverse of 0 test
b = km.CircuitBuilder()
x = b.create_quantum_register(4, name='x')
y = b.create_quantum_register(4, name='y')
b.init_and(x[0], x[1], y[0])
b.init_gf2_inverse(x, target=y, field=km.GF2Field(4))
c = b.finish_circuit()
sim = km.Simulator(batch_size=16, debug_print=False, counting_operations=False, seed=1)
sim.use_same_registers_as(c)
band = km.array([x[i] for i in range(4)])
yband = km.array([y[i] for i in range(4)])
vals = np.arange(16, dtype=np.int64)
bits = ((vals[:, None] >> np.arange(4)) & 1 == 1).T
sim.write_across_shots(band, bits)
sim.do(c)
out = sim.read_across_shots(yband)
yvals = np.zeros(16, dtype=np.int64)
for i in range(4):
    yvals |= (out[i].astype(np.int64) << i)
print('inverse test x->y:', list(zip(vals.tolist(), yvals.tolist()))[:8], '...')
g4 = km.GF2Field(4)
exp = [g4.invert(int(v)) for v in vals]
print('inv(0) expected?', exp[:8], 'match', all(yvals[v] == exp[v] for v in vals))

# 3. flip_if_greater_than quantum rhs test
b = km.CircuitBuilder()
a = b.create_quantum_register(5, name='a')
t = b.create_quantum_register(1, name='t')
b.flip_if_greater_than(a, a, target=t[0])  # sanity
b.iadd(3, target=a)
b.flip_if_greater_than(a, 5, target=t[0], or_equal=True)
c = b.finish_circuit()
sim = km.Simulator(batch_size=32, debug_print=False, counting_operations=False, seed=2)
sim.use_same_registers_as(c)
bits = ((np.arange(32, dtype=np.int64)[:, None] >> np.arange(5)) & 1 == 1).T
sim.write_across_shots(km.array([a[i] for i in range(5)]), bits)
sim.do(c)
out = sim.read_across_shots(km.array([a[i] for i in range(5)]))
outt = sim.read_across_shots(km.array([t[0]]))[0]
vals = (np.arange(32) + 3) % 32
expect = (vals > 5) ^ (vals > 5)  # placeholder
print('flip_if_greater_than ok?', all(bool(outt[v]) == False for v in range(32)))

# 4. quantum-rhs comparison
b = km.CircuitBuilder()
a = b.create_quantum_register(5, name='a')
r = b.create_quantum_register(5, name='r')
t = b.create_quantum_register(1, name='t')
b.flip_if_greater_than(a, r, target=t[0], or_equal=True)
c = b.finish_circuit()
print('quantum-rhs comparison built, ops', len(c), 'toff', c.operation_statistics().num_toffoli_like)
sim = km.Simulator(batch_size=32, debug_print=False, counting_operations=False, seed=3)
sim.use_same_registers_as(c)
av = np.arange(32) % 16
rv = (np.arange(32) * 7) % 16
def bits_of(v, w):
    return ((v[:, None] >> np.arange(w)) & 1 == 1).T
sim.write_across_shots(km.array([a[i] for i in range(5)]), bits_of(av, 5))
sim.write_across_shots(km.array([r[i] for i in range(5)]), bits_of(rv, 5))
sim.do(c)
outt = sim.read_across_shots(km.array([t[0]]))[0]
print('quantum-rhs cmp ok?', all(bool(outt[v]) == (av[v] >= rv[v]) for v in range(32)))
PYEOF
