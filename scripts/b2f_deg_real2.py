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
W0 = (N // 2) // 2 + 1
Elist, Olist, d0s, d1s = [], [], [], []
for s in samples:
    ms = dict(syndromes=s[0], mbuc=s[1], phase=s[2], errors={})
    sigma, syn2, E, O, s0v, dd = MS.prep_after_bm(ms, gf, N)
    Elist.append(E); Olist.append(O)
    d0s.append(MS._poly_deg(E)); d1s.append(MS._poly_deg(O))
print('Elist')
for E, O, d0, d1 in zip(Elist, Olist, d0s, d1s):
    print(d0, E)
    print(d1, O)


def bits_of(v, w):
    return ((v[:, None] >> np.arange(w)) & 1 == 1).T


b = km.CircuitBuilder()
words = [b.create_quantum_register(DEG, name=f'w{i}') for i in range(W0)]
words2 = [b.create_quantum_register(DEG, name=f'v{i}') for i in range(W0)]
e = b.alloc_qubits(5)
e2 = b.alloc_qubits(5)
B._deg_plus_one(b, words, e, +1)
B._deg_plus_one(b, words2, e2, +1)
e0i = b.alloc_qubits(5)
b.cx(e, e0i)
c = b.finish_circuit()
sim = km.Simulator(batch_size=4, debug_print=False, counting_operations=False, seed=17)
sim.use_same_registers_as(c)
arr = km.array([q for w in words for q in w] + [q for w in words2 for q in w])
bits = np.concatenate([bits_of(np.array([E[i] for E in Elist]), DEG) for i in range(W0)]
                      + [bits_of(np.array([O[i] for O in Olist]), DEG) for i in range(W0)], axis=0)
sim.write_across_shots(arr, bits)
sim.do(c)
out = sim.read_across_shots(e); out2 = sim.read_across_shots(e2); out3 = sim.read_across_shots(e0i)
got = sum(out[i].astype(np.int64) << i for i in range(5))
got2 = sum(out2[i].astype(np.int64) << i for i in range(5))
got3 = sum(out3[i].astype(np.int64) << i for i in range(5))
print('got e', got.tolist(), 'exp', [d + 1 for d in d0s])
print('got e2', got2.tolist(), 'exp', [d + 1 for d in d1s])
print('got e0i', got3.tolist())

