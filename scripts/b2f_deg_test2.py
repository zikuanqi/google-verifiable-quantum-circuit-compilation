import sys
import numpy as np
import kickmix as km

sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
import b2_build as B

DEG = 8
W0 = 6
BATCH = 64
rng = np.random.default_rng(2)


def bits_of(v, w):
    return ((v[:, None] >> np.arange(w)) & 1 == 1).T


b = km.CircuitBuilder()
words = [b.create_quantum_register(DEG, name=f'w{i}') for i in range(W0)]
e = b.create_quantum_register(5, name='e')
B._deg_plus_one(b, words, e, +1)
c = b.finish_circuit()
print('ops', len(c), 'toff', c.operation_statistics().num_toffoli_like)

# inputs: random words (biased to have a leading zero word etc)
vals = rng.integers(0, 256, size=(BATCH, W0), dtype=np.int64)
vals[0] = 0
vals[1] = 0; vals[1, 2] = 77
vals[2] = 0; vals[2, 5] = 1
vals[3] = 0; vals[3, 0] = 0
sim = km.Simulator(batch_size=BATCH, debug_print=False, counting_operations=False, seed=3)
sim.use_same_registers_as(c)
arr = km.array([q for w in words for q in w])
sim.write_across_shots(arr, np.concatenate([bits_of(vals[:, i], DEG) for i in range(W0)], axis=0))
sim.do(c)
out = sim.read_across_shots(e)
got = sum(out[i].astype(np.int64) << i for i in range(5))
def deg(row):
    d = -1
    for i in range(W0):
        if row[i]:
            d = i
    return d
exp = np.array([deg(r) + 1 for r in vals])
bad = np.flatnonzero(got != exp)
print('bad count', len(bad), bad[:10])
for i in bad[:10]:
    print('vals', vals[i].tolist(), 'got', int(got[i]), 'exp', int(exp[i]))
print('phase set', set(int(sim.read_shot_phase(i)) for i in range(BATCH)))


