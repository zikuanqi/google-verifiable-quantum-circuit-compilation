import sys
import numpy as np
import kickmix as km

sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import b2_build as B
import b2f_model_small as MS
from b2f_debug_small import sample, M, N, DEG

rng = np.random.default_rng(5)
samples = [sample(rng, k=int(x)) for x in [0, 3, 5, 11, 2, 3, 0, 1]][1:5]
gf = MS.SmallGF(DEG)
L = N // 2
W0 = L // 2 + 1
dw = (L + W0).bit_length()
Elist, Olist, d0s, d1s = [], [], [], []
for s in samples:
    ms = dict(syndromes=s[0], mbuc=s[1], phase=s[2], errors={})
    sigma, syn2, E, O, s0v, dd = MS.prep_after_bm(ms, gf, N)
    Elist.append(E); Olist.append(O)
    d0s.append(MS._poly_deg(E)); d1s.append(MS._poly_deg(O))


def bits_of(v, w):
    return ((v[:, None] >> np.arange(w)) & 1 == 1).T


b = km.CircuitBuilder()
r0 = [b.create_quantum_register(DEG, name=f'a{w}') for w in range(W0)]
r1 = [b.create_quantum_register(DEG, name=f'b{w}') for w in range(W0)]
park = b.create_quantum_register(DEG, name='park')
e0 = b.create_quantum_register(dw, name='e0')
e1 = b.create_quantum_register(dw, name='e1')
c = b.create_quantum_register(dw, name='c')
f = b.create_quantum_register(1, name='f')
hc = b.create_quantum_register(dw, name='hc')
topc = b.create_quantum_register(DEG, name='topc')
e0i = b.create_quantum_register(dw, name='e0i')
e1i = b.create_quantum_register(dw, name='e1i')
B._deg_plus_one(b, r0, e0, +1)
B._deg_plus_one(b, r1, e1, +1)
b.cx(e0, e0i)
b.cx(e1, e1i)
c0 = b.finish_circuit()
sim = km.Simulator(batch_size=4, debug_print=False, counting_operations=False, seed=17)
sim.use_same_registers_as(c0)
arr0 = km.array([q for w in r0 for q in w])
bits0 = np.concatenate([bits_of(np.array([E[i] for E in Elist]), DEG) for i in range(W0)], axis=0)
sim.write_across_shots(arr0, bits0)
arr1 = km.array([q for w in r1 for q in w])
bits1 = np.concatenate([bits_of(np.array([O[i] for O in Olist]), DEG) for i in range(W0)], axis=0)
sim.write_across_shots(arr1, bits1)
sim.do(c0)
out = sim.read_across_shots(e0)
got = sum(out[i].astype(np.int64) << i for i in range(dw))
out2 = sim.read_across_shots(e1)
got2 = sum(out2[i].astype(np.int64) << i for i in range(dw))
print('e0', got.tolist(), 'exp', [d + 1 for d in d0s])
print('e1', got2.tolist(), 'exp', [d + 1 for d in d1s])
rr0 = [sum(sim.read_across_shots(r0[i])[k].astype(np.int64) << k for k in range(DEG)) for i in range(W0)]
print('r0 word0 read', rr0[0].tolist(), 'expected', [E[0] for E in Elist])
