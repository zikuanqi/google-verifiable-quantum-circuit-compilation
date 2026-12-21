"""Quick test: does the aligned fixed-schedule EEA work without the initial d0>=d1 swap?"""
import sys
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
import numpy as np
import b2_model as M

gf = M.GF12()
rng = np.random.default_rng(999)
T = 35
W0 = 18
W = 19


def trial(E, O, swap):
    dE, dO = M._poly_deg(E), M._poly_deg(O)
    r0, r1 = M._align(E), M._align(O)
    d0, d1 = dE, dO
    if swap and d0 < d1:
        r0, r1 = r1, r0
        d0, d1 = d1, d0
    r0i, r1i = r0[:], r1[:]
    r0f, r1f, qs, fires, d0f, d1f, a_f = M.eea_eliminate(r0, r1, d0, d1, gf, max_iters=T)
    c_gcd = r0f[a_f % 18]
    s0f, s1f, t0f, t1f, a_s = M.eea_reconstruct(qs, fires, d0, d1, gf, max_iters=T)
    a_s %= W
    Aw = [s0f[(a_s + i) % W] for i in range(18)]
    Bw = [t0f[(a_s + i) % W] for i in range(17)]
    prod = [0] * 35
    for i in range(18):
        for j in range(18):
            if Aw[i] and E[j]:
                prod[i + j] ^= gf.mul(Aw[i], E[j])
    for i in range(17):
        for j in range(18):
            if Bw[i] and O[j]:
                prod[i + j] ^= gf.mul(Bw[i], O[j])
    bez = prod[0] == c_gcd and all(x == 0 for x in prod[1:])
    r1z = all(x == 0 for x in r1f)
    # gcd value check: expected gcd = monic normalization? compare with poly gcd via repeated division
    return r1z, bez, c_gcd


# synthetic random polys of degrees <= 17
bad = 0
nlt = 0
for it in range(2000):
    dE = int(rng.integers(0, 18))
    dO = int(rng.integers(0, 18))
    E = [int(x) for x in rng.integers(0, 1 << 12, size=18)]
    O = [int(x) for x in rng.integers(0, 1 << 12, size=18)]
    for i in range(dE + 1, 18):
        E[i] = 0
    for i in range(dO + 1, 18):
        O[i] = 0
    if dE >= 0:
        E[dE] = int(rng.integers(1, 1 << 12))
    if dO >= 0:
        O[dO] = int(rng.integers(1, 1 << 12))
    if dE >= dO:
        continue
    nlt += 1
    for swap in (False, True):
        r1z, bez, cg = trial(E, O, swap)
        if not (r1z and bez):
            if swap:
                bad += 1
            if nlt <= 5:
                print('fail', swap, dE, dO, r1z, bez)
print('dE<dO trials', nlt, 'with pre-swap failures', bad)

# also test dE == dO etc for sanity both ways
bad2 = 0
for it in range(500):
    E = [int(x) for x in rng.integers(0, 1 << 12, size=18)]
    O = [int(x) for x in rng.integers(0, 1 << 12, size=18)]
    r1z, bez, cg = trial(E, O, True)
    if not (r1z and bez):
        bad2 += 1
        print('fail same', M._poly_deg(E), M._poly_deg(O), r1z, bez)
print('random degree-equal trials failures', bad2)
