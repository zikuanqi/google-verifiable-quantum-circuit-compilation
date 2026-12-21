"""Probe the model EEA fixed-schedule invariants at full scale (n=70)."""
import sys, collections
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
import numpy as np
import b2_model as M

gf = M.GF12()
dist = M.DQIDistribution(m=4095, n=70, degree=12, r=2016, gf=gf)
cutoffs = [min(r, 35) for r in range(1, 71)]
rng = np.random.default_rng(123)

cgcds = collections.Counter()
dEs = collections.Counter()
dOs = collections.Counter()
d0s = collections.Counter()
nswap = 0
nfire = collections.Counter()
aends = collections.Counter()
finalpos = collections.Counter()
r1zero = 0
bad = 0
N = 300
W0 = 18
W = 19
T = 35

for it in range(N):
    s = dist.sample(rng)
    syn = s['syndromes'][:]
    bm = M.BMState(gf, cutoffs, n=70)
    for r in range(1, 71):
        bm.round_fwd(r, syn)
    sigma = bm.sigma
    sig0 = sigma[0]
    delta = gf.inv(sig0)
    sigma = [gf.mul(x, delta) for x in sigma]
    M.omega_product(syn, sigma, 35, gf, reverse=False)
    E, O = M.sigma_to_eo(sigma, gf)
    dE, dO = M._poly_deg(E), M._poly_deg(O)
    dEs[dE] += 1
    dOs[dO] += 1
    r0 = M._align(E); r1 = M._align(O)
    d0, d1 = dE, dO
    if d0 < d1:
        nswap += 1
        r0, r1 = r1, r0
        d0, d1 = d1, d0
    d0s[(d0, d1)] += 1
    r0i, r1i = r0[:], r1[:]
    r0f, r1f, qs, fires, d0f, d1f, a_f = M.eea_eliminate(r0, r1, d0, d1, gf, max_iters=T)
    nfire[sum(fires)] += 1
    aends[a_f] += 1
    c_gcd = r0f[a_f % 18]
    cgcds[c_gcd] += 1
    if not all(x == 0 for x in r1f):
        bad += 1
    else:
        r1zero += 1
    finalpos[(a_f % 18, c_gcd, r0f[a_f % 18])] += 1
    s0f, s1f, t0f, t1f, a_s = M.eea_reconstruct(qs, fires, d0, d1, gf, max_iters=T)
    a_s %= W
    Aw = [s0f[(a_s + i) % W] for i in range(18)]
    Bw = [t0f[(a_s + i) % W] for i in range(17)]
    # bezout check
    prod = [0] * 35
    for i in range(18):
        for j in range(18):
            if Aw[i] and E[j]:
                prod[i + j] ^= gf.mul(Aw[i], E[j])
    for i in range(17):
        for j in range(18):
            if Bw[i] and O[j]:
                prod[i + j] ^= gf.mul(Bw[i], O[j])
    ok = prod[0] == c_gcd and all(x == 0 for x in prod[1:])
    if not ok:
        bad += 1
    # check s1f, t1f zero?
    if any(s1f) or any(t1f):
        print('nonzero s1/t1', it)

print('N', N, 'bad', bad, 'r1zero', r1zero, 'nswap', nswap)
print('cgcds', dict(cgcds))
print('dE', dict(dEs))
print('dO', dict(dOs))
print('fires', dict(nfire))
print('aends', dict(aends))
print('finalpos', list(finalpos.items())[:10])
print('d0s range', min(k[0] for k in d0s), max(k[0] for k in d0s), 'd1 range', min(k[1] for k in d0s), max(k[1] for k in d0s))
print('sample d0s', list(d0s.items())[:30])
