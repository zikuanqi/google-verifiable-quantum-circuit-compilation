"""Unit test _linear_controls + _apply_controls on a simple case."""
import sys
import numpy as np
import kickmix as km

sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
import b2_build as B

DEG = 8
W = 3
rng = np.random.default_rng(4)
BATCH = 16


def bits_of(v, w):
    return ((v[:, None] >> np.arange(w)) & 1 == 1).T


vals = rng.integers(0, 256, (BATCH, W), dtype=np.int64)
gf = km.GF2Field(DEG)
bitpos = [[b for b in range(DEG) if (v >> b) & 1] for v in range(256)]

b = km.CircuitBuilder()
words = [b.create_quantum_register(DEG, name=f'w{i}') for i in range(W)]
dst = b.alloc_qubits(DEG)
controls = B._linear_controls(words, [1, 2, 3], DEG, gf, bitpos, squared=False)
for bb, lst in enumerate(controls):
    for q in lst:
        b.cx(q, dst[bb])
c = b.finish_circuit()
sim = km.Simulator(batch_size=BATCH, debug_print=False, counting_operations=False, seed=1)
sim.use_same_registers_as(c)
sim.write_across_shots(km.array(list(c.register_data['w0']) + list(c.register_data['w1']) + list(c.register_data['w2'])),
                       np.concatenate([bits_of(vals[:, i], DEG) for i in range(W)], axis=0))
sim.do(c)
out = sim.read_across_shots(dst)
got = sum(out[i].astype(np.int64) << i for i in range(DEG))
exp = np.zeros(BATCH, dtype=np.int64)
for j in range(BATCH):
    v = 0
    for i, co in enumerate([1, 2, 3]):
        v ^= gf.mul(co, int(vals[j, i]))
    exp[j] = v
print('match', bool((got == exp).all()))
print(got[:8].tolist(), exp[:8].tolist())



print('len controls', [len(x) for x in controls][:8])
ok_par = True
for bb in range(DEG):
    par = np.zeros(BATCH, dtype=bool)
    for q in controls[bb]:
        par ^= sim.read_across_shots(q)
    if not (par == ((got >> bb) & 1).astype(bool)).all():
        ok_par = False
        print('bit', bb, 'parity != dst', par[:8].tolist(), ((got >> bb) & 1)[:8].tolist())
print('parity matches dst?', ok_par)
