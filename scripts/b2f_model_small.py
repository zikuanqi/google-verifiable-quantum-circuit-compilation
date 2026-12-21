"""Generic (m,n,degree) classical model of the DQI pipeline, for small-scale tests.

Mirrors b2_model.run_one but parameterized by L = n//2 (W0 = L//2+1, W = W0+1,
T = L).  Uses km.GF2Field(degree).
"""
import sys
import numpy as np

sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
import kickmix as km


class SmallGF:
    def __init__(self, degree):
        self.degree = degree
        self.f = km.GF2Field(degree)
        self.order = (1 << degree) - 1
        prim = self.f.primitive_element
        self.primitive_element = prim
        self.antilog = [self.f.pow(prim, k) for k in range(self.order)]
        self.log = [0] * (1 << degree)
        for k, a in enumerate(self.antilog):
            self.log[a] = k
        self._dual = None

    def mul(self, a, b):
        return self.f.mul(int(a), int(b))

    def inv(self, a):
        return self.f.invert(int(a)) if int(a) != 0 else 0

    def pow(self, a, e):
        return self.f.pow(int(a), int(e))

    def sq(self, a):
        return self.f.mul(int(a), int(a))

    def sqrt(self, a):
        return self.f.pow(int(a), 1 << (self.degree - 1))

    def dual_basis(self):
        if self._dual is not None:
            return self._dual
        d = self.degree
        basis = [1 << k for k in range(d)]
        tr = lambda a: a.bit_count() & 1
        B = np.zeros((d, d), dtype=np.uint8)
        for i in range(d):
            for j in range(d):
                B[i, j] = tr(self.mul(basis[i], basis[j]))
        A = np.hstack([B.copy(), np.eye(d, dtype=np.uint8)])
        for col in range(d):
            piv = next(r for r in range(col, d) if A[r, col])
            if piv != col:
                A[[col, piv]] = A[[piv, col]]
            for r in range(d):
                if r != col and A[r, col]:
                    A[r] ^= A[col]
        Binv = A[:, d:]
        dual = []
        for k in range(d):
            mu = 0
            for j in range(d):
                if Binv[j, k]:
                    mu ^= 1 << j
            dual.append(int(mu))
        self._dual = dual
        return dual

    def mask_to_mu(self, mask):
        mu = 0
        for k in range(self.degree):
            if (mask >> k) & 1:
                mu ^= self.dual_basis()[k]
        return mu


def optimal_dqi_weights(m, max_errors, degree, r):
    q = 1 << degree
    k = np.arange(max_errors + 1, dtype=np.float64)
    off = np.sqrt(k[1:] * (m - k[1:] + 1))
    d = (q - 2 * r) / np.sqrt(r * (q - r))
    _, vecs = np.linalg.eigh(np.diag(k * d) + np.diag(off, 1) + np.diag(off, -1))
    w = np.abs(vecs[:, -1])
    return w / np.linalg.norm(w)


class SmallDist:
    def __init__(self, m=255, n=22, degree=8, r=None):
        self.m, self.n, self.degree = m, n, degree
        self.r = r if r is not None else max(1, ((1 << degree) - int(np.sqrt(1 << degree))) // 2)
        self.gf = SmallGF(degree)
        w = optimal_dqi_weights(m, n // 2, degree, self.r)
        self.weight_probs = w ** 2

    def sample(self, rng):
        gf = self.gf
        m, n = self.m, self.n
        k = int(rng.choice(len(self.weight_probs), p=self.weight_probs))
        pos = rng.choice(m, size=k, replace=False)
        vals = rng.integers(1, 1 << self.degree, size=k, endpoint=False)
        mbuc = rng.integers(0, 1 << self.degree, size=m, dtype=np.int64)
        syndromes = [0] * n
        for p, v in zip(pos, vals):
            lv = gf.log[int(v)]
            for i in range(1, n + 1):
                syndromes[i - 1] ^= gf.antilog[(lv + i * int(p)) % gf.order]
        errors = {int(p): int(v) for p, v in zip(pos, vals)}
        phase = 0
        for p, v in errors.items():
            phase ^= (v & int(mbuc[p])).bit_count() & 1
        return dict(weight=k, errors=errors, syndromes=syndromes,
                    mbuc=[int(x) for x in mbuc], phase=bool(phase))


# ---------------------------------------------------------------------------
# GF(2) linear algebra helpers for degree-8 / generic
# ---------------------------------------------------------------------------
def _sq_mat(gf):
    d = gf.degree
    mat = [0] * d
    for k in range(d):
        v = gf.mul(1 << k, 1 << k)
        for b in range(d):
            if (v >> b) & 1:
                mat[b] |= 1 << k
    return mat


def _inv_mat2(mat, d):
    A = [[(mat[r] >> c) & 1 for c in range(d)] for r in range(d)]
    A = [row + [1 if i == r else 0 for i in range(d)] for r, row in enumerate(A)]
    for col in range(d):
        piv = next(r for r in range(col, d) if A[r][col])
        A[col], A[piv] = A[piv], A[col]
        for r in range(d):
            if r != col and A[r][col]:
                A[r] = [x ^ y for x, y in zip(A[r], A[col])]
    inv = [0] * d
    for r in range(d):
        for c in range(d):
            if A[r][d + c]:
                inv[c] |= 1 << r
    return inv


def apply_mat(mat, x):
    out = 0
    for b in range(len(mat)):
        v = mat[b] & x
        out |= (v.bit_count() & 1) << b
    return out


def _poly_deg(p):
    for i in range(len(p) - 1, -1, -1):
        if p[i]:
            return i
    return -1


def _align(p, W0):
    d = _poly_deg(p)
    arr = [0] * W0
    for i in range(d + 1):
        arr[W0 - 1 - d + i] = p[i]
    return arr


def eea_eliminate(r0, r1, d0, d1, gf, W0, T):
    qs = []
    fires = []
    c = 0
    a_r0 = W0 - 1 - d0
    done = d1 < 0
    for _ in range(T):
        q = gf.mul(r0[W0 - 1], gf.inv(r1[W0 - 1]))
        qs.append(q)
        for i in range(W0):
            r0[i] ^= gf.mul(q, r1[i])
        r0 = [r0[-1]] + r0[:-1]
        c += 1
        a_r0 += 1
        fire = (not done and c >= d0 - d1 + 1 and (r0[W0 - 1] != 0 or d1 == 0))
        if fire:
            r0, r1 = r1, r0
            d0, d1 = d1, d0 - c
            c = 0
            a_r0 = W0 - 1 - d0
            done = d1 < 0
        fires.append(fire)
    return r0, r1, qs, fires, d0, d1, a_r0


def eea_reconstruct(qs, fires, dE, dO, gf, W0, T, W):
    s0 = [0] * W
    t0 = [0] * W
    s1 = [0] * W
    t1 = [0] * W
    s0[(W0 - 1 - dE) % W] = 1
    t1[(W0 - 1 - dO) % W] = 1
    c = 0
    a = W0 - 1 - dE
    dd0, dd1 = dE, dO
    done = dO < 0
    for it in range(T):
        q = qs[it]
        for i in range(W):
            s0[i] ^= gf.mul(q, s1[i])
            t0[i] ^= gf.mul(q, t1[i])
        s0 = [s0[-1]] + s0[:-1]
        t0 = [t0[-1]] + t0[:-1]
        c += 1
        a += 1
        if fires[it]:
            s0, s1 = s1, s0
            t0, t1 = t1, t0
            dd0, dd1 = dd1, dd0 - c
            c = 0
            a = W0 - 1 - dd0
            done = dd1 < 0
    return s0, s1, t0, t1, a


def eval_poly(coeffs, point, gf):
    acc = 0
    for c in reversed(coeffs):
        acc = gf.mul(acc, point) ^ c
    return acc


def bm_fwd(sample, gf, n):
    """Forward BM only; returns (sigma, tau, d, stack)."""
    L = n // 2
    sigma = [0] * (L + 1)
    tau = [0] * (L + 1)
    sigma[0] = 1
    tau[0] = 1
    d = 0
    stack = []
    for r in range(1, n + 1):
        Km = min(r, L)
        K = min(Km, r - 1)
        old = tau[-1]
        tau = [old] + tau[:-1]
        delta = gf.mul(sigma[0], sample['syndromes'][r - 1])
        for i in range(1, K + 1):
            delta ^= gf.mul(sigma[i], sample['syndromes'][r - 1 - i])
        nz = delta != 0
        rep = nz and d >= 0
        alpha = gf.mul(delta, sigma[0])
        alpha_inv = gf.inv(alpha)
        mm = alpha_inv if rep else alpha
        if rep:
            for i in range(Km + 1):
                sigma[i], tau[i] = tau[i], sigma[i]
        for i in range(Km + 1):
            sigma[i] ^= gf.mul(mm, tau[i])
        if d < 0:
            stack.append((r, delta))
        d = -d if rep else d + 1
    return sigma, tau, d, stack


def prep_after_bm(sample, gf, n):
    """State after normalize+omega+sqrt (before EEA): returns sigma_norm, syndromes_omega, E, O."""
    L = n // 2
    W0 = L // 2 + 1
    sigma, tau, d, stack = bm_fwd(sample, gf, n)
    syndromes = sample['syndromes'][:]
    s0 = sigma[0]
    inv0 = gf.inv(s0)
    sigma = [gf.mul(x, inv0) for x in sigma]
    for k in range(n - 1, 0, -1):
        for j in range(1, min(k, L) + 1):
            syndromes[k] ^= gf.mul(sigma[j], syndromes[k - j])
    E = [gf.sqrt(sigma[2 * i]) for i in range(W0)]
    O = [gf.sqrt(sigma[2 * i + 1]) for i in range(W0)]
    return sigma, syndromes, E, O, s0, d


def run_one(sample, gf, n, m, K_cut=None, W0=None):
    L = n // 2
    W0 = L // 2 + 1 if W0 is None else W0
    W = W0 + 1
    T = L
    degree = gf.degree
    if K_cut is None:
        K_cut = L
    syndromes = sample['syndromes'][:]
    errors = sample['errors']

    sigma = [0] * (2 * W0)
    tau = [0] * (2 * W0)
    sigma[0] = 1
    tau[0] = 1
    d = 0
    stack = []
    fail_stack = False
    fail_cutoff = False
    for r in range(1, n + 1):
        Km = min(min(r, L), L)
        K = min(Km, r - 1)
        old = tau[-1]
        tau = [old] + tau[:-1]
        delta = gf.mul(sigma[0], syndromes[r - 1])
        for i in range(1, K + 1):
            delta ^= gf.mul(sigma[i], syndromes[r - 1 - i])
        for i in range(Km + 1, 2 * W0):
            if sigma[i] or tau[i]:
                fail_cutoff = True
        nz = delta != 0
        rep = nz and d >= 0
        alpha = gf.mul(delta, sigma[0])
        alpha_inv = gf.inv(alpha)
        mm = alpha_inv if rep else alpha
        if rep:
            for i in range(Km + 1):
                sigma[i], tau[i] = tau[i], sigma[i]
        for i in range(Km + 1):
            sigma[i] ^= gf.mul(mm, tau[i])
        if d < 0:
            stack.append((r, delta))
            if len(stack) > 3:
                fail_stack = True
        d = -d if rep else d + 1
    locator_deg = _poly_deg(sigma)

    sigma0_pre = sigma[0]
    delta = gf.inv(sigma0_pre)
    sigma = [gf.mul(x, delta) for x in sigma]
    if K_cut < L and any(sigma[j] for j in range(K_cut, 2 * W0)):
        fail_cutoff = True

    # omega product
    for k in range(n - 1, 0, -1):
        for j in range(1, min(k, K_cut) + 1):
            syndromes[k] ^= gf.mul(sigma[j], syndromes[k - j])
    omega_words = syndromes[:L]
    tail_ok = all(x == 0 for x in syndromes[L:n])

    # sqrt transform (generic): word i <- sqrt(sigma[2i mod L]) for i=1..L-1, 0,L fixed
    # model here: E_i = sqrt(sigma[2i]) for i<W0, O_i = sqrt(sigma[2i+1]) for i<W0
    E = [gf.sqrt(sigma[2 * i]) for i in range(W0)]
    O = [gf.sqrt(sigma[2 * i + 1]) for i in range(W0)]

    r0 = _align(E, W0)
    r1 = _align(O, W0)
    d0, d1 = _poly_deg(E), _poly_deg(O)
    if d0 < d1:
        r0, r1 = r1, r0
        d0, d1 = d1, d0
    r0_init, r1_init = r0[:], r1[:]
    r0f, r1f, qs, fires, d0f, d1f, a_f = eea_eliminate(r0, r1, d0, d1, gf, W0, T)
    s0f, s1f, t0f, t1f, a_s = eea_reconstruct(qs, fires, d0, d1, gf, W0, T, W)
    a_s %= W
    Aw = [s0f[(a_s + i) % W] for i in range(W0)]
    Bw = [t0f[(a_s + i) % W] for i in range(W0 - 1)]
    c_gcd = r0f[a_f % W0]
    prod = [0] * (2 * W0 - 1)
    for i in range(W0):
        for j in range(W0):
            if Aw[i] and E[j]:
                prod[i + j] ^= gf.mul(Aw[i], E[j])
    for i in range(W0 - 1):
        for j in range(W0):
            if Bw[i] and O[j]:
                prod[i + j] ^= gf.mul(Bw[i], O[j])
    bezout_ok = prod[0] == c_gcd and all(x == 0 for x in prod[1:])

    c_inv2 = gf.mul(gf.inv(c_gcd), gf.inv(c_gcd))
    phase = 0
    beta = 1
    gamma_inv = gf.inv(gf.primitive_element)
    for j in range(m):
        if j:
            beta = gf.mul(beta, gamma_inv)
        e = eval_poly(E, beta, gf)
        o = eval_poly(O, beta, gf)
        sig = gf.sq(e) ^ gf.mul(beta, gf.sq(o))
        if sig == 0:
            mu_j = gf.mul(gf.mask_to_mu(int(sample['mbuc'][j])), c_inv2)
            om = eval_poly(omega_words, beta, gf)
            a = eval_poly(Aw, beta, gf)
            b = eval_poly(Bw, beta, gf)
            ps = gf.sq(b) ^ gf.mul(beta, gf.sq(a))
            phase ^= gf.mul(gf.mul(mu_j, om), ps).bit_count() & 1

    # reverse
    # unreconstruct
    s0, s1, t0, t1 = s0f[:], s1f[:], t0f[:], t1f[:]
    for it in range(T - 1, -1, -1):
        if fires[it]:
            s0, s1 = s1, s0
            t0, t1 = t1, t0
        q = qs[it]
        s0 = s0[1:] + [s0[0]]
        t0 = t0[1:] + [t0[0]]
        for i in range(W):
            s0[i] ^= gf.mul(q, s1[i])
            t0[i] ^= gf.mul(q, t1[i])
    r0, r1 = r0f[:], r1f[:]
    for it in range(T - 1, -1, -1):
        if fires[it]:
            r0, r1 = r1, r0
        q = qs[it]
        r0 = r0[1:] + [r0[0]]
        for i in range(W0):
            r0[i] ^= gf.mul(q, r1[i])
    eea_ok = (r0 == r0_init and r1 == r1_init and s1 == [0] * W and t0 == [0] * W)
    for k in range(1, n):
        for j in range(1, min(k, K_cut) + 1):
            syndromes[k] ^= gf.mul(sigma[j], syndromes[k - j])
    sigma = [gf.mul(sigma[i], sigma0_pre) for i in range(2 * W0)]

    return dict(ok=(bool(phase) == sample['phase']) and eea_ok and not fail_stack
                and not fail_cutoff,
                phase_ok=(bool(phase) == sample['phase']), bezout_ok=bezout_ok,
                eea_ok=eea_ok, tail_ok=tail_ok, fail_stack=fail_stack,
                fail_cutoff=fail_cutoff, locator_deg=locator_deg,
                a_f=a_f, a_s=a_s, c_gcd=c_gcd)


if __name__ == '__main__':
    M, N, DEG = 255, 22, 8
    gf = SmallGF(DEG)
    dist = SmallDist(M, N, DEG)
    rng = np.random.default_rng(12345)
    nfail = nphase = nbez = neea = nstack = ncut = 0
    for it in range(200):
        s = dist.sample(rng)
        r = run_one(s, gf, N, M)
        if not r['ok']:
            nfail += 1
        if not r['phase_ok']:
            nphase += 1
        if not r['bezout_ok']:
            nbez += 1
        if not r['eea_ok']:
            neea += 1
        if r['fail_stack']:
            nstack += 1
        if r['fail_cutoff']:
            ncut += 1
    print(f'small model: 200 samples failures={nfail} phase={nphase} bezout={nbez} '
          f'eea={neea} stack={nstack} cutoff={ncut}')
