"""Single elimination step test: circuit _eea_step_fwd vs model."""
import sys
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import numpy as np
import kickmix as km
import b2_build as B
import b2f_model_small as MS
from b2f_debug_small import sample, M, N, DEG

L = N // 2
W0 = L // 2 + 1
dw = (L + W0).bit_length()

gfk = km.GF2Field(DEG)
gfm = MS.SmallGF(DEG)


def bits_of(v, w):
    return ((v[:, None] >> np.arange(w)) & 1 == 1).T


def to_int(bs):
    return sum(bs[i].astype(np.int64) << i for i in range(bs.shape[0]))


rng = np.random.default_rng(5)
samples = [sample(rng, k=int(x)) for x in [0, 3, 5, 11, 2, 3, 0, 1]][1:5]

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
B._eea_step_fwd(b, r0, r1, park, e0, e1, c, f[0], hc, topc, gfk, DEG)
circ = b.finish_circuit()

init_r0, init_r1, init_e0, init_e1 = [], [], [], []
exp_r0, exp_r1, exp_q, exp_f, exp_c = [], [], [], [], []
exp_e0, exp_e1 = [], []
for s in samples:
    ms = dict(syndromes=s[0], mbuc=s[1], phase=s[2], errors={})
    sigma, syn2, E, O, s0, dd = MS.prep_after_bm(ms, gfm, N)
    d0, d1 = MS._poly_deg(E), MS._poly_deg(O)
    a0, a1 = MS._align(E, W0), MS._align(O, W0)
    init_r0.append(a0); init_r1.append(a1)
    init_e0.append(d0 + 1); init_e1.append(d1 + 1)
    q = gfm.mul(a0[W0 - 1], gfm.inv(a1[W0 - 1]))
    b0 = [a0[i] ^ gfm.mul(q, a1[i]) for i in range(W0)]
    b0 = [b0[-1]] + b0[:-1]
    cc = 1
    fire = (d1 >= 0) and cc >= d0 - d1 + 1 and (b0[W0 - 1] != 0 or d1 == 0)
    exp_q.append(q); exp_f.append(int(fire))
    if fire:
        exp_r0.append(a1); exp_r1.append(b0); exp_e0.append(d1 + 1); exp_e1.append(0); exp_c.append(0)
    else:
        exp_r0.append(b0); exp_r1.append(a1); exp_e0.append(d0 + 1); exp_e1.append(d1 + 1); exp_c.append(1)

batch = len(samples)
sim = km.Simulator(batch_size=batch, debug_print=False, counting_operations=False, seed=17)
sim.use_same_registers_as(circ)

def write_words(regs, vals):
    sim.write_across_shots(km.array(list(regs)),
                           np.concatenate([bits_of(np.array([v[i]] * 1), DEG) for i in range(1)] or [np.zeros((DEG, batch), bool)], axis=0))

arr0 = km.array([q for w in r0 for q in w])
bits0 = np.concatenate([bits_of(np.array([init_r0[s][i] for s in range(batch)]), DEG) for i in range(W0)], axis=0)
sim.write_across_shots(arr0, bits0)
arr1 = km.array([q for w in r1 for q in w])
bits1 = np.concatenate([bits_of(np.array([init_r1[s][i] for s in range(batch)]), DEG) for i in range(W0)], axis=0)
sim.write_across_shots(arr1, bits1)
# e0/e1 are now computed by the degree circuit (not written)
# c, f, hc, topc, park left 0
sim.do(circ)

def rd_words(regs):
    out = []
    for w in regs:
        v = to_int(sim.read_across_shots(w))
        out.append([int(v[s]) for s in range(batch)])
    return [[out[i][s] for i in range(W0)] for s in range(batch)]

got_r0 = rd_words(r0); got_r1 = rd_words(r1)
got_park = [int(x) for x in to_int(sim.read_across_shots(park))]
got_f = [int(x) for x in to_int(sim.read_across_shots(f))]
got_e0 = [int(x) for x in to_int(sim.read_across_shots(e0))]
got_e1 = [int(x) for x in to_int(sim.read_across_shots(e1))]
got_c = [int(x) for x in to_int(sim.read_across_shots(c))]
for s in range(batch):
    print('shot', s, 'q', got_park[s], exp_q[s], 'f', got_f[s], exp_f[s],
          'r0ok', got_r0[s] == exp_r0[s], 'r1ok', got_r1[s] == exp_r1[s],
          'e0', got_e0[s], exp_e0[s], 'e1', got_e1[s], exp_e1[s], 'c', got_c[s], exp_c[s])
    if got_r0[s] != exp_r0[s]:
        print('  got r0', got_r0[s], '\n  exp r0', exp_r0[s])
    if got_r1[s] != exp_r1[s]:
        print('  got r1', got_r1[s], '\n  exp r1', exp_r1[s])

