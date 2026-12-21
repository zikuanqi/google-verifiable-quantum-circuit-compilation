"""Check c==threshold on DQI-distributed small samples (m=255,n=22,deg=8)."""
import numpy as np
import sys
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import b2f_model_small as MS

M, N, DEG = 255, 22, 8
gf = MS.SmallGF(DEG)
dist = MS.SmallDist(M, N, DEG)
rng = np.random.default_rng(999)
W0 = 6
L = 11
bad = 0
fires = 0
samples_checked = 0
for it in range(400):
    s = dist.sample(rng)
    ms = dict(syndromes=s['syndromes'], mbuc=s['mbuc'], phase=s['phase'], errors=s['errors'])
    sigma, syn2, E, O, s0v, dd = MS.prep_after_bm(ms, gf, N)
    d0, d1 = MS._poly_deg(E), MS._poly_deg(O)
    if d0 < d1:
        continue
    samples_checked += 1
    a0, a1 = MS._align(E, W0), MS._align(O, W0)
    c = 0
    done = d1 < 0
    for it2 in range(L):
        q = gf.mul(a0[W0 - 1], gf.inv(a1[W0 - 1]))
        for i in range(W0):
            a0[i] ^= gf.mul(q, a1[i])
        a0 = [a0[-1]] + a0[:-1]
        c += 1
        thr = d0 - d1 + 1
        fire = (not done) and c >= thr and (a0[W0 - 1] != 0 or d1 == 0)
        if fire:
            fires += 1
            if c != thr:
                bad += 1
            a0, a1 = a1, a0
            d0, d1 = d1, d0 - c
            c = 0
            done = d1 < 0
print('samples', samples_checked, 'fires', fires, 'c>thr', bad)
