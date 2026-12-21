"""Check model-level fix for dE<dO: swap roles (A,B) after EEA when swapped."""
import sys
import numpy as np
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/verifiers/dqi")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import verify_submission_dqi as V
import b2f_model_small as MS
import kickmix as km

M, N, DEG = 255, 22, 8
NSHOTS = 4096
spec = V.ProblemSpecDQI.benchmark_instance(m=M, n=N, degree=DEG, num_shots=NSHOTS)
tables = V.FieldTables(km.GF2Field(DEG))
rng = np.random.default_rng(12345)
w = V.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
weights = rng.choice(len(w), size=NSHOTS, p=w)
mbuc_all = rng.integers(0, (1 << DEG) - 1, size=(NSHOTS, M), endpoint=True, dtype=np.int64)
syn_all = np.zeros((NSHOTS, N), dtype=np.int64)
phase_all = np.zeros(NSHOTS, dtype=bool)
errs = [None] * NSHOTS
rows = np.arange(1, N + 1, dtype=np.int64)[:, None]
for shot in np.flatnonzero(weights):
    k = int(weights[shot])
    pos = rng.choice(spec.m, size=k, replace=False)
    vals = rng.integers(1, (1 << DEG) - 1, size=k, endpoint=True, dtype=np.int64)
    exps = (tables.log[vals][None, :] + rows * pos[None, :]) % tables.order
    syn_all[shot] = np.bitwise_xor.reduce(tables.antilog[exps], axis=1)
    phase_all[shot] = sum(int(x).bit_count() for x in vals & mbuc_all[shot, pos]) & 1 == 1
    errs[shot] = dict(zip(pos.tolist(), vals.tolist()))

gf = MS.SmallGF(DEG)
L = N // 2
W0 = L // 2 + 1
W = W0 + 1
tested = 0
ok = 0
for shot in [7, 1650, 1855, 2055, 2456]:
    ms = dict(syndromes=syn_all[shot].tolist(), mbuc=mbuc_all[shot].tolist(),
              phase=bool(phase_all[shot]), errors=errs[shot])
    sigma, syn2, E, O, s0v, dd = MS.prep_after_bm(ms, gf, N)
    dE, dO = MS._poly_deg(E), MS._poly_deg(O)
    r0, r1 = MS._align(E, W0), MS._align(O, W0)
    d0, d1 = dE, dO
    swapped = d0 < d1
    if swapped:
        r0, r1 = r1, r0
        d0, d1 = d1, d0
    r0f, r1f, qs, fires, d0f, d1f, a_f = MS.eea_eliminate(r0, r1, d0, d1, gf, W0, L)
    s0f, s1f, t0f, t1f, a_s = MS.eea_reconstruct(qs, fires, d0, d1, gf, W0, L, W)
    a_s %= W
    Aw = [s0f[(a_s + i) % W] for i in range(W)]
    Bw = [t0f[(a_s + i) % W] for i in range(W)]
    c_gcd = r0f[a_f % W0]
    if swapped:
        Aw, Bw = Bw, Aw   # exchange roles after swap
    c_inv2 = gf.mul(gf.inv(c_gcd), gf.inv(c_gcd))
    ph = 0
    beta = 1
    gamma_inv = gf.inv(gf.primitive_element)
    for j in range(M):
        if j:
            beta = gf.mul(beta, gamma_inv)
        e = MS.eval_poly(E, beta, gf)
        o = MS.eval_poly(O, beta, gf)
        sig = gf.sq(e) ^ gf.mul(beta, gf.sq(o))
        if sig == 0:
            mu_j = gf.mul(gf.mask_to_mu(int(mbuc_all[shot][j])), c_inv2)
            om = MS.eval_poly(list(syn2[:L]), beta, gf)
            a = MS.eval_poly(Aw, beta, gf)
            b = MS.eval_poly(Bw, beta, gf)
            ps = gf.sq(b) ^ gf.mul(beta, gf.sq(a))
            ph ^= gf.mul(gf.mul(mu_j, om), ps).bit_count() & 1
    tested += 1
    ok += int(bool(ph) == bool(phase_all[shot]))
    print('shot', shot, 'swapped', swapped, 'dE,dO', dE, dO, 'phase got', ph, 'expected', int(phase_all[shot]),
          'OK' if bool(ph) == bool(phase_all[shot]) else 'BAD')
print(tested, ok)

