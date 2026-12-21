"""Check the identity: every fire happens exactly at c == d0-d1+1 (so hc storage is unnecessary)."""
import numpy as np
import sys
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import b2f_model_small as MS
from b2f_debug_small import sample, M, N, DEG

gf = MS.SmallGF(DEG)
W0 = 6
T = 11
rng = np.random.default_rng(7)
bad = 0
fires = 0
trials = 0

# random polynomials
for it in range(20000):
    d0 = int(rng.integers(0, W0 + 1))
    d1 = int(rng.integers(0, W0 + 1))
    E = list(rng.integers(0, 256, W0))
    O = list(rng.integers(0, 256, W0))
    for i in range(d0, W0):
        E[i] = 0
    for i in range(d1, W0):
        O[i] = 0
    if d0 < W0:
        E[d0] = int(rng.integers(1, 256))
    if d1 < W0:
        O[d1] = int(rng.integers(1, 256))
    # d0,d1 are poly degrees; treat -1 for zero polynomials
    d0 = MS._poly_deg(E) if any(E) else -1
    d1 = MS._poly_deg(O) if any(O) else -1
    r0 = MS._align(E, W0) if d0 >= 0 else [0] * W0
    r1 = MS._align(O, W0) if d1 >= 0 else [0] * W0
    # skip if not d0>=d1 (circuit assumes no pre-swap)
    if d0 < d1:
        continue
    trials += 1
    c = 0
    done = d1 < 0
    a0, a1 = list(r0), list(r1)
    dd0, dd1 = d0, d1
    for it2 in range(T):
        q = gf.mul(a0[W0 - 1], gf.inv(a1[W0 - 1]))
        for i in range(W0):
            a0[i] ^= gf.mul(q, a1[i])
        a0 = [a0[-1]] + a0[:-1]
        c += 1
        thr = dd0 - dd1 + 1
        fire = (not done) and c >= thr and (a0[W0 - 1] != 0 or dd1 == 0)
        if fire:
            fires += 1
            if c != thr:
                bad += 1
                if bad < 5:
                    print('c>thr', c, thr, dd0, dd1)
            a0, a1 = a1, a0
            dd0, dd1 = dd1, dd0 - c
            c = 0
            done = dd1 < 0
print('trials', trials, 'fires', fires, 'bad', bad)
