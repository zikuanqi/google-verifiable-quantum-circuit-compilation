#!/bin/bash
set -e
export PYTHONPATH="/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix:/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src"
PY=/home/kaggle/miniconda3/envs/py313/bin/python
$PY - <<'PYEOF'
import numpy as np
import kickmix as km

def sim_bits(circuit, regs, vals, widths):
    # regs: list of km.array registers; vals: list of arrays of ints
    batch = len(vals[0])
    if isinstance(widths, int):
        widths = [widths] * len(regs)
    sim = km.Simulator(batch_size=batch, debug_print=False, counting_operations=False, seed=5)
    sim.use_same_registers_as(circuit)
    for reg, v, width in zip(regs, vals, widths):
        bits = ((np.asarray(v, dtype=np.int64)[:, None] >> np.arange(width)) & 1 == 1).T
        sim.write_across_shots(reg, bits)
    sim.do(circuit)
    return sim

b = km.CircuitBuilder()
a = b.create_quantum_register(5, name='a')
r = b.create_quantum_register(5, name='r')
t = b.create_quantum_register(1, name='t')
b.flip_if_greater_than(a, r, target=t[0], or_equal=True)
c = b.finish_circuit()
print('quantum-rhs comparison built, ops', len(c), 'toff', c.operation_statistics().num_toffoli_like)
batch = 32
av = np.arange(batch) % 16
rv = (np.arange(batch) * 7 + 3) % 16
regs = [km.array([a[i] for i in range(5)]), km.array([r[i] for i in range(5)])]
sim = sim_bits(c, regs, [av, rv], 5)
aarr = km.array([a[i] for i in range(5)])
outt = sim.read_across_shots(km.array([t[0]]))[0]
print('quantum-rhs cmp ok?', all(bool(outt[v]) == (av[v] >= rv[v]) for v in range(batch)))

# flip_if_equal with control
b = km.CircuitBuilder()
a = b.create_quantum_register(4, name='a')
ctl = b.create_quantum_register(1, name='ctl')
t = b.create_quantum_register(1, name='t')
b.flip_if_equal(a, 5, target=t[0], control=ctl[0])
c = b.finish_circuit()
print('flip_if_equal ctrl toff', c.operation_statistics().num_toffoli_like, 'ops', len(c))
av = np.arange(16); cv = np.arange(16) % 2
sim = sim_bits(c, [km.array([a[i] for i in range(4)]), km.array([ctl[0]])], [av, cv], [4, 1])
outt = sim.read_across_shots(km.array([t[0]]))[0]
print('flip_if_equal ctrl ok?', all(bool(outt[v]) == (av[v] == 5 and cv[v] == 1) for v in range(16)))

# iadd with quantum control and quantum offset
b = km.CircuitBuilder()
x = b.create_quantum_register(5, name='x')
o = b.create_quantum_register(5, name='o')
ctl = b.create_quantum_register(1, name='ctl')
b.iadd(o, target=x, control=ctl[0])
c = b.finish_circuit()
print('iadd quantum offset+control toff', c.operation_statistics().num_toffoli_like, 'ops', len(c))
xv = np.arange(32); ov = (np.arange(32) * 3) % 16; cv = (np.arange(32) // 3) % 2
sim = sim_bits(c, [km.array([x[i] for i in range(5)]), km.array([o[i] for i in range(5)]), km.array([ctl[0]])], [xv, ov, cv], [5, 5, 1])
out = sim.read_across_shots(km.array([x[i] for i in range(5)]))
outv = np.zeros(32, dtype=np.int64)
for i in range(5):
    outv |= out[i].astype(np.int64) << i
print('iadd qoffset ctrl ok?', all(outv[v] == ((xv[v] + cv[v] * ov[v]) % 32) for v in range(32)))

# right_rotate with quantum shift
b = km.CircuitBuilder()
x = b.create_quantum_register(4, name='x')
s = b.create_quantum_register(2, name='s')
b.right_rotate(x, s)
c = b.finish_circuit()
print('right_rotate quantum shift toff', c.operation_statistics().num_toffoli_like, 'ops', len(c))
xv = np.arange(16) % 16; sv = np.arange(16) % 4
sim = sim_bits(c, [km.array([x[i] for i in range(4)]), km.array([s[i] for i in range(2)])], [xv, sv], [4, 2])
out = sim.read_across_shots(km.array([x[i] for i in range(4)]))
outv = np.zeros(16, dtype=np.int64)
for i in range(4):
    outv |= out[i].astype(np.int64) << i
print('right_rotate quantum ok?', outv.tolist(), [( (v - sv[v]) % 4, v) for v in range(4)])

# cswap cost
b = km.CircuitBuilder()
ctl = b.create_quantum_register(1, name='ctl')
x = b.create_quantum_register(4, name='x'); y = b.create_quantum_register(4, name='y')
b.cswap(ctl[0], x, y)
c = b.finish_circuit()
print('cswap 4 bits toff', c.operation_statistics().num_toffoli_like, 'ops', len(c))
PYEOF

