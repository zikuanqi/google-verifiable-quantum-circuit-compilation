"""Two elimination step test: circuit _eea_step_fwd x2 vs model."""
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
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 2


def bits_of(v, w):
    return ((v[:, None] >> np.arange(w)) & 1 == 1).T


def to_int(bs):
    return sum(bs[i].astype(np.int64) << i for i in range(bs.shape[0]))


rng = np.random.default_rng(5)
samples = [sample(rng, k=int(x)) for x in [0, 3, 5, 11, 2, 3, 0, 1]][1:5]

b = km.CircuitBuilder()
r0 = [b.create_quantum_register(DEG, name=f'a{w}') for w in range(W0)]
r1 = [b.create_quantum_register(DEG, name=f'b{w}') for w in range(W0)]
parks = [b.create_quantum_register(DEG, name=f'p{w}') for w in range(STEPS)]
e0 = b.create_quantum_register(dw, name='e0')
e1 = b.create_quantum_register(dw, name='e1')
c = b.create_quantum_register(dw, name='c')
fs = [b.create_quantum_register(1, name=f'f{w}') for w in range(STEPS)]
hcs = [b.create_quantum_register(dw, name=f'h{w}') for w in range(STEPS)]
topcs = [b.create_quantum_register(DEG, name=f't{w}') for w in range(STEPS)]
for it in range(STEPS):
    B._eea_step_fwd(b, r0, r1, parks[it], e0, e1, c, fs[it][0], hcs[it], topcs[it], gfk, DEG)
circ = b.finish_circuit()

init_r0, init_r1, exp = [], [], []
for s in samples:
    ms = dict(syndromes=s[0], mbuc=s[1], phase=s[2], errors={})
    sigma, syn2, E, O, s0, dd = MS.prep_after_bm(ms, gfm, N)
    d0, d1 = MS._poly_deg(E), MS._poly_deg(O)
    a0, a1 = MS._align(E, W0), MS._align(O, W0)
    init_r0.append(a0); init_r1.append(a1)
    c0 = 0
    qs = []; fires = []
    for it in range(STEPS):
        q = gfm.mul(a0[W0 - 1], gfm.inv(a1[W0 - 1]))
        qs.append(q)
        a0 = [a0[i] ^ gfm.mul(q, a1[i]) for i in range(W0)]
        a0 = [a0[-1]] + a0[:-1]
        c0 += 1
        fire = (d1 >= 0) and c0 >= d0 - d1 + 1 and (a0[W0 - 1] != 0 or d1 == 0)
        fires.append(int(fire))
        if fire:
            a0, a1 = a1, a0
            d0, d1 = d1, d0 - c0
            c0 = 0
    exp.append((a0, a1, d0 + 1, d1 + 1, c0, qs, fires))

batch = 4
sim = km.Simulator(batch_size=batch, debug_print=False, counting_operations=False, seed=17)
sim.use_same_registers_as(circ)
for regs, init in ((r0, init_r0), (r1, init_r1)):
    arr = km.array([q for w in regs for q in w])
    bits = np.concatenate([bits_of(np.array([init[s][i] for s in range(batch)]), DEG)
                           for i in range(W0)], axis=0)
    sim.write_across_shots(arr, bits)
sim.write_across_shots(e0, bits_of(np.array([MS._poly_deg(MS.prep_after_bm(dict(syndromes=samples[s][0], mbuc=samples[s][1], phase=samples[s][2], errors={}), gfm, N)[2]) + 1 for s in range(batch)]), dw))
sim.write_across_shots(e1, bits_of(np.array([MS._poly_deg(MS.prep_after_bm(dict(syndromes=samples[s][0], mbuc=samples[s][1], phase=samples[s][2], errors={}), gfm, N)[3]) + 1 for s in range(batch)]), dw))
sim.do(circ)

def rw(regs):
    vals = [[int(to_int(sim.read_across_shots(w))[s]) for w in regs] for s in range(batch)]
    return vals

got_r0 = rw(r0); got_r1 = rw(r1)
got_e0 = [int(x) for x in to_int(sim.read_across_shots(e0))]
got_e1 = [int(x) for x in to_int(sim.read_across_shots(e1))]
got_c = [int(x) for x in to_int(sim.read_across_shots(c))]
got_f = [[int(x) for x in to_int(sim.read_across_shots(fs[it]))] for it in range(STEPS)]
got_q = [[int(x) for x in to_int(sim.read_across_shots(parks[it]))] for it in range(STEPS)]
for s in range(batch):
    e = exp[s]
    ok = (got_r0[s] == e[0] and got_r1[s] == e[1] and got_e0[s] == e[2]
          and got_e1[s] == e[3] and got_c[s] == e[4])
    qok = all(got_q[it][s] == e[5][it] for it in range(STEPS))
    fok = all(got_f[it][s] == e[6][it] for it in range(STEPS))
    print(f'shot{s}: state_ok={ok} q_ok={qok} f_ok={fok} e=({got_e0[s]},{got_e1[s]}) vs {e[2:4]} c={got_c[s]} vs {e[4]}')
    if not qok:
        print('   got q', [got_q[it][s] for it in range(STEPS)], 'exp', e[5])
    if not fok:
        print('   got f', [got_f[it][s] for it in range(STEPS)], 'exp', e[6])
