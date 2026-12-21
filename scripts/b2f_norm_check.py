"""Check rotated+normalized A,B buffers at the 'norm' stop vs model."""
import sys
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import numpy as np
import kickmix as km
import b2_build as B
import b2f_model_small as MS
from b2f_debug_small import sample, bits_of, M, N, DEG

groups = []
orig_alloc = B._alloc_words


def rec(builder, count, degree):
    ws = orig_alloc(builder, count, degree)
    groups.append(ws)
    return ws


B._alloc_words = rec
rng = np.random.default_rng(5)
samples = [sample(rng, k=int(x)) for x in [0, 3, 5, 11, 2, 3, 0, 1]]
c = B.build_circuit(M, N, DEG, 2, 'norm')
B._alloc_words = orig_alloc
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
L = N // 2
W0 = L // 2 + 1
W = W0 + 1
gf = MS.SmallGF(DEG)
ok = True
for si, s in enumerate(samples):
    ms = dict(syndromes=s[0], mbuc=s[1], phase=s[2], errors={})
    sigma, syn2, E, O, s0v, dd = MS.prep_after_bm(ms, gf, N)
    d0, d1 = MS._poly_deg(E), MS._poly_deg(O)
    r0 = MS._align(E, W0); r1 = MS._align(O, W0)
    r0f, r1f, qs, fires, d0f, d1f, a_f = MS.eea_eliminate(r0, r1, d0, d1, gf, W0, L)
    s0f, s1f, t0f, t1f, a_s = MS.eea_reconstruct(qs, fires, d0, d1, gf, W0, L, W)
    a_s %= W
    c_gcd = r0f[a_f % W0]
    invg = gf.inv(c_gcd)
    Aw = [s0f[(a_s + i) % W] for i in range(W0)]
    Bw = [t0f[(a_s + i) % W] for i in range(W0 - 1)]
    exp_s0 = [gf.mul(x, invg) for x in Aw] + [0]
    exp_t0 = [gf.mul(x, invg) for x in Bw] + [0, 0]
    got = []
    for g in groups[2:6]:
        for w in g:
            v = sum(int(sim.read_across_shots(w)[k][si]) << k for k in range(DEG))
            got.append(v)
    gs0, gs1, gt0, gt1 = [got[i * W:(i + 1) * W] for i in range(4)]
    match = (gs0 == exp_s0 and gt0 == exp_t0 and all(v == 0 for v in gs1 + gt1))
    if not match:
        ok = False
        print('shot', si, 'MISMATCH')
        print(' s0 got', gs0); print(' s0 exp', exp_s0)
        print(' t0 got', gt0); print(' t0 exp', exp_t0)
        print(' s1', gs1, 't1', gt1)
    else:
        print('shot', si, 'norm match')
print('ALL', ok)
