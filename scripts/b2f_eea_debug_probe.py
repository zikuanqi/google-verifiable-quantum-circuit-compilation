"""Debug why random polys fail the bezout check (test dE>dO random too)."""
import sys
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
import numpy as np
import b2_model as M

gf = M.GF12()
rng = np.random.default_rng(999)
T = 35
W0 = 18
W = 19


def randpoly(d):
    p = [int(x) for x in rng.integers(0, 1 << 12, size=18)]
    for i in range(d + 1, 18):
        p[i] = 0
    p[d] = int(rng.integers(1, 1 << 12))
    return p


def check(E, O, label, swap=False):
    dE, dO = M._poly_deg(E), M._poly_deg(O)
    r0, r1 = M._align(E), M._align(O)
    d0, d1 = dE, dO
    if swap and d0 < d1:
        r0, r1 = r1, r0
        d0, d1 = d1, d0
    r0f, r1f, qs, fires, d0f, d1f, a_f = M.eea_eliminate(r0, r1, d0, d1, gf, max_iters=T)
    c_gcd = r0f[a_f % 18]
    s0f, s1f, t0f, t1f, a_s = M.eea_reconstruct(qs, fires, d0, d1, gf, max_iters=T)
    a_s %= W
    Aw = [s0f[(a_s + i) % W] for i in range(18)]
    Bw = [t0f[(a_s + i) % W] for i in range(17)]
    def bezcheck(Aw, Bw):
        prod = [0] * 35
        for i in range(18):
            for j in range(18):
                if Aw[i] and E[j]:
                    prod[i + j] ^= gf.mul(Aw[i], E[j])
        for i in range(17):
            for j in range(18):
                if Bw[i] and O[j]:
                    prod[i + j] ^= gf.mul(Bw[i], O[j])
        return prod[0] == c_gcd and all(x == 0 for x in prod[1:]), prod[0], c_gcd
    ok1, c1, cg = bezcheck(Aw, Bw)
    ok2, c2, _ = bezcheck(Bw + [0], Aw[:17])
    print(label, 'dE,dO', dE, dO, '->d0,d1', d0, d1, 'final d0,d1', d0f, d1f, 'a_f', a_f,
          'fires', sum(fires), 'r1zero', all(x == 0 for x in r1f), 'gcd', cg,
          'bez(A*E+B*O)', ok1, c1, 'bez sw', ok2, c2)
    degA = M._poly_deg(Aw); degB = M._poly_deg(Bw)
    print('  degA', degA, 'degB', degB, 'degE', dE, 'degO', dO)


for it in range(8):
    dE = int(rng.integers(10, 18)); dO = int(rng.integers(10, 18))
    E = randpoly(dE); O = randpoly(dO)
    check(E, O, f'{it} raw', swap=False)
    check(E, O, f'{it} swap', swap=True)
