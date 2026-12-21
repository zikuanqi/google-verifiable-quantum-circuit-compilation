"""Instrument model EEA: fire timing, d1_new range, a_s vs a_f, aligned top words."""
import sys, collections
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
import numpy as np
import b2_model as M

gf = M.GF12()
dist = M.DQIDistribution(m=4095, n=70, degree=12, r=2016, gf=gf)
cutoffs = [min(r, 35) for r in range(1, 71)]
rng = np.random.default_rng(123)
T = 35
W0 = 18
W = 19
strict = 0
fires_total = 0
d1neg = collections.Counter()
eq_as = 0
topword_nonzero = 0
A18_nonzero = 0
Btop_nonzero = 0
N = 100
for it in range(N):
    s = dist.sample(rng)
    syn = s['syndromes'][:]
    bm = M.BMState(gf, cutoffs, n=70)
    for r in range(1, 71):
        bm.round_fwd(r, syn)
    sigma = bm.sigma
    delta = gf.inv(sigma[0])
    sigma = [gf.mul(x, delta) for x in sigma]
    M.omega_product(syn, sigma, 35, gf, reverse=False)
    E, O = M.sigma_to_eo(sigma, gf)
    dE, dO = M._poly_deg(E), M._poly_deg(O)
    r0 = M._align(E); r1 = M._align(O)
    d0, d1 = dE, dO
    assert d0 >= d1
    # manual elimination with checks
    qs = []; fires = []
    c = 0; a = 17 - d0; done = d1 < 0
    for j in range(T):
        q = gf.mul(r0[17], gf.inv(r1[17]))
        qs.append(q)
        for i in range(18):
            r0[i] ^= gf.mul(q, r1[i])
        r0 = [r0[-1]] + r0[:-1]
        c += 1; a += 1
        thr = d0 - d1 + 1
        fire = (not done) and c >= thr and (r0[17] != 0 or d1 == 0)
        if fire:
            fires_total += 1
            if c != thr:
                strict += 1
                if strict < 10:
                    print('fire c>thr', c, thr, 'd0,d1', d0, d1, 'r0top', r0[17])
            fires.append(True)
            r0, r1 = r1, r0
            d0, d1 = d1, d0 - c
            d1neg[d1] += 1
            c = 0; a = 17 - d0
            done = d1 < 0
        else:
            fires.append(False)
    # reconstruction
    s0 = [0]*W; t0=[0]*W; s1=[0]*W; t1=[0]*W
    s0[(17-dE)%W] = 1; t1[(17-dO)%W] = 1
    cc = 0; aa = 17 - dE; dd0 = dE; dd1 = dO
    for j in range(T):
        q = qs[j]
        for i in range(W):
            s0[i] ^= gf.mul(q, s1[i]); t0[i] ^= gf.mul(q, t1[i])
        s0 = [s0[-1]] + s0[:-1]; t0 = [t0[-1]] + t0[:-1]
        cc += 1; aa += 1
        if fires[j]:
            s0, s1 = s1, s0; t0, t1 = t1, t0
            dd0, dd1 = dd1, dd0 - cc
            cc = 0; aa = 17 - dd0
    if aa == a:
        eq_as += 1
    asmod = aa % W
    if s0[(asmod + 18) % W] != 0:
        A18_nonzero += 1
    if t0[(asmod + 17) % W] != 0 or t0[(asmod + 18) % W] != 0:
        Btop_nonzero += 1
print('samples', N, 'fires_total', fires_total, 'fire with c>threshold', strict)
print('d1_new distribution', dict(d1neg))
print('a_s == a_f:', eq_as, '/', N)
print('A word18 nonzero:', A18_nonzero, 'B top-ish nonzero:', Btop_nonzero)
