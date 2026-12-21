import numpy as np
import kickmix as km

gf = km.GF2Field(8)
rng = np.random.default_rng(1)
B = 256
A = rng.integers(0, 256, B)
C = rng.integers(0, 256, B)
C[:8] = 0  # include zero divisors


def bits_of(v, w):
    return ((v[:, None] >> np.arange(w)) & 1 == 1).T


b = km.CircuitBuilder()
a = b.create_quantum_register(8, name='a')
c = b.create_quantum_register(8, name='c')
q, sc = b.init_gf2_div_with_scaffold(a, c, field=gf)
circ = b.finish_circuit()
sim = km.Simulator(batch_size=B, debug_print=False, counting_operations=False, seed=1)
sim.use_same_registers_as(circ)
arr = km.array(list(a) + list(c))
sim.write_across_shots(arr, np.concatenate([bits_of(A, 8), bits_of(C, 8)], axis=0))
sim.do(circ)
out = sim.read_across_shots(q)
qv = sum(out[i].astype(np.int64) << i for i in range(8))
exp = np.array([0 if int(C[i]) == 0 else gf.mul(int(A[i]), gf.invert(int(C[i]))) for i in range(B)])
bad = np.flatnonzero(qv != exp)
print('div bad', len(bad), bad[:10])
for i in bad[:10]:
    print('a,b', int(A[i]), int(C[i]), 'got', int(qv[i]), 'exp', int(exp[i]))
print('phase set', set(int(sim.read_shot_phase(i)) for i in range(B)))
