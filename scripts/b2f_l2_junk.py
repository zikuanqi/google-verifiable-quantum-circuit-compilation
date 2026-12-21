"""Identify which reconstruction buffers stay nonzero at level 2."""
import sys
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import numpy as np
import kickmix as km
import b2_build as B
from b2f_debug_small import sample, bits_of, M, N, DEG

groups = []
orig = B._alloc_words


def rec(builder, count, degree):
    ws = orig(builder, count, degree)
    groups.append((count, ws))
    return ws


B._alloc_words = rec
rng = np.random.default_rng(5)
samples = [sample(rng, k=int(x)) for x in [0, 1, 2, 5, 11, 3, 0, 1]]
c = B.build_circuit(M, N, DEG, 2)
print('groups', [(cnt, len(ws)) for cnt, ws in groups])
regs = c.register_data
sarr = km.array([q for i in range(N) for q in regs[f'S{i}']])
earr = km.array([q for j in range(M) for q in regs[f'E{j}']])
syn = np.array([s[0] for s in samples])
mbu = np.array([s[1] for s in samples])
sim = km.Simulator(batch_size=8, debug_print=False, counting_operations=False, seed=17)
sim.use_same_registers_as(c)
sim.write_across_shots(sarr, bits_of(syn, DEG))
sim.write_across_shots(earr, bits_of(mbu, DEG))
sim.do(c)
names = ['r0', 'r1', 's0', 's1', 't0', 't1']
for gi, (cnt, ws) in enumerate(groups):
    nz = 0
    for w in ws:
        b = sim.read_across_shots(w)
        nz += int(b.any(axis=0).sum())
    print(names[gi] if gi < len(names) else gi, 'qubits with any nonzero across shots:', nz)
    if gi in (2, 3, 4, 5):
        for wi, w in enumerate(ws):
            b = sim.read_across_shots(w)
            if b.any():
                vals = (b.astype(np.int64) << np.arange(DEG)[:, None]).sum(axis=0)
                print('   word', wi, vals.tolist())
