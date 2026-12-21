"""Find first elimination iteration at which the full build diverges from the model."""
import sys
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import numpy as np
import kickmix as km
import b2_build as B
import b2f_model_small as MS
from b2f_debug_small import sample, bits_of, M, N, DEG

rng = np.random.default_rng(5)
samples = [sample(rng, k=int(x)) for x in [0, 3, 5, 11, 2, 3, 0, 1]]
syn = np.array([s[0] for s in samples])
mbu = np.array([s[1] for s in samples])
L = N // 2
W0 = L // 2 + 1
gf = MS.SmallGF(DEG)
models = []
for s in samples:
    ms = dict(syndromes=s[0], mbuc=s[1], phase=s[2], errors={})
    sigma, syn2, E, O, s0v, dd = MS.prep_after_bm(ms, gf, N)
    d0, d1 = MS._poly_deg(E), MS._poly_deg(O)
    r0 = MS._align(E, W0)
    r1 = MS._align(O, W0)
    r0f, r1f, qs, fires, d0f, d1f, a_f = MS.eea_eliminate(r0, r1, d0, d1, gf, W0, L)
    models.append((qs, fires))

for K in range(1, L + 1):
    c = B.build_circuit(M, N, DEG, 1, f'elim{K}')
    regs = c.register_data
    sarr = km.array([q for i in range(N) for q in regs[f'S{i}']])
    earr = km.array([q for j in range(M) for q in regs[f'E{j}']])
    sim = km.Simulator(batch_size=8, debug_print=False, counting_operations=False, seed=17)
    sim.use_same_registers_as(c)
    sim.write_across_shots(sarr, bits_of(syn, DEG))
    sim.write_across_shots(earr, bits_of(mbu, DEG))
    sim.do(c)
    bad = []
    for si in range(8):
        got = [sum(int(sim.read_across_shots(regs[f'S{L + it}'])[k][si]) << k for k in range(DEG)) for it in range(K)]
        if got[-1] != models[si][0][K - 1]:
            bad.append(si)
    print('K', K, 'mismatch samples', bad, flush=True)
    if bad and K <= 4:
        for si in bad:
            got = [sum(int(sim.read_across_shots(regs[f'S{L + it}'])[k][si]) << k for k in range(DEG)) for it in range(K)]
            print('   shot', si, 'got', got, 'exp', models[si][0][:K], 'fires', [int(x) for x in models[si][1][:K]])
        break
