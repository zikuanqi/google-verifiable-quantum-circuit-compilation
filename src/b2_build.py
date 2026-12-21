"""b2_build.py — kickmix circuit builder for the reversible Berlekamp-Massey
Reed-Solomon MBUC decoder (Benchmark II DQI), per Gu et al. arXiv:2610.22367.

Mirrors the register-level protocol validated in src/b2_model.py:

  1. Forward BM (n rounds): rescaled updates, shared MADD via conditional
     routing (CSWAP under the replace flag), fused-Q shift stack: a push of
     (tag, delta) fires on EVERY round with d < 0 (pre-update); overflow
     (drop) is the declared-failure class.
  2. Reverse BM: branch detection replace = d7 AND NOT (top tag == r) after
     undoing the +1 (the reference's exact SGN scheme; no coincidence
     conjuncts); the discrepancy comes back either from the stack (rt) or
     from the scaled identity sigma0*delta == 1 (rep).
  3. Normalize sigma (sigma0 -> 1), keep sigma0_pre in a keeper.
  4. In-place omega product over all n syndrome words (descending order).
  5. sqrt permutation + linear maps: sigma -> (E, O) at sigma[0..17]/[18..35].
  6. Aligned fixed-schedule EEA (35 iterations) with quotients parked in the
     zeroed syndrome words S[L+1..n-1], then a 2-pass continued-fraction
     reconstruction of (A, B) (19-word cyclic buffers; gcd kept in a keeper).
  7. Chien scan over all m positions: root test (12 T) + bilinear phase via
     rank-1 decomposition of Tr(mu_j * x * y) with 12 CCZ gates; mu_j folds
     the classical mask and the constant 1/c_gcd^2.
  8. Exact mirrors of 3-6 and the full restoration.

Registers: exactly S0..S{n-1} (quantum) and E0..E{m-1} (classical), all width
`degree`.  Everything else is anonymous alloc_qubits/alloc_bits.
"""

from __future__ import annotations

import argparse

import kickmix as km


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------

def _not(builder, q):
    """t = not q into a fresh qubit."""
    t = builder.alloc_qubits(1)[0]
    builder.cx(q, t)
    builder.x(t)
    return t


def _and(builder, a, b):
    t = builder.alloc_qubits(1)
    builder.init_and(a, b, t)
    return t[0]


def _or(builder, a, b):
    """t = a or b into a fresh qubit (clear via _unor)."""
    t = builder.alloc_qubits(1)[0]
    builder.cx(a, t)
    builder.cx(b, t)
    builder.ccx(a, b, t)
    return t


def _unor(builder, a, b, t):
    builder.ccx(a, b, t)
    builder.cx(b, t)
    builder.cx(a, t)


def _cond_clear(builder, qbits, control):
    """Clear each qubit in qbits under control: q ^= (control and q)."""
    for q in qbits:
        builder.ccx(control, q, q)


def _xor_imm_under(builder, qbits, value, control):
    """qbits ^= value when control (value is a classical int)."""
    for i, q in enumerate(qbits):
        if (value >> i) & 1:
            builder.cx(control, q)


def _assign(builder, dst, value, control):
    """dst := value under control; dst must have been 0 or xor'd cleanly."""
    _xor_imm_under(builder, dst, value, control)


def bitlist(v, width):
    return [(v >> bp) & 1 for bp in range(width)]


# ----------------------------------------------------------------------------
# Berlekamp-Massey (rescaled, register-level)
# ----------------------------------------------------------------------------

class BMRegs:
    """Register file for the rescaled BM.

    The stack follows the reference's fused-Q scheme: a CAPS-slot shift
    stack of (tag, delta) entries; a push fires on EVERY round with d < 0
    (pre-update), so on the reverse the branch bit is
        rep = SGN(d) AND NOT (top tag == r)
    where d is the post-(+1)-undo (complemented) counter -- an exact
    detection with no coincidence conjuncts.  Overflow (drop) is the
    declared-failure class.
    """

    def __init__(self, builder, n, degree, caps=2):
        self.n = n
        self.L = n // 2
        self.degree = degree
        self.caps = caps
        self.tagw = (n - 1).bit_length()
        self.sigma = [builder.alloc_qubits(degree) for _ in range(self.L + 1)]
        self.tau = [builder.alloc_qubits(degree) for _ in range(self.L + 1)]
        self.d = builder.alloc_qubits(8)
        self.stk = [builder.alloc_qubits(degree + self.tagw) for _ in range(caps)]
        # classical MBU outcome bits (kept for the reverse-pass neg corrections)
        self.c_delta = [builder.alloc_bits(degree) for _ in range(n)]
        self.c_alpha = [builder.alloc_bits(degree) for _ in range(n)]
        # reverse-pass HMR outcomes (sigma0 keeper and the rep flag)
        self.c_keep = [builder.alloc_bits(degree) for _ in range(n)]
        self.c_rep = [builder.alloc_bits(1) for _ in range(n)]
        # forward-pass MBU bits for the leftover dn2 (= old rep flag) and
        # nz (= delta != 0).  Those qubits are erased by HMR in the forward
        # round (their value cannot be uncomputed from delta_t on pushed
        # rounds); the reverse round cancels the HMR kick with these bits
        # and the recomputed rep2 / nz2.
        self.c_dn2 = [builder.alloc_bits(1) for _ in range(n)]
        self.c_nz = [builder.alloc_bits(1) for _ in range(n)]
        # init: sigma0 = tau0 = 1
        builder.x(self.sigma[0][0])
        builder.x(self.tau[0][0])


def _neg_correct(builder, reg, cbits):
    """Apply phase (-1)^{<c, reg>} via Z gates conditioned on classical bits."""
    for i in range(len(reg)):
        builder.push_condition(cbits[i])
        builder.z(reg[i])
        builder.pop_condition()


def bm_round_fwd(builder, bm, gf, syndromes, r, K_r):
    """Forward BM round r (1-based).  K_r = active sigma range cap."""
    L = bm.L
    degree = bm.degree
    sigma, tau = bm.sigma, bm.tau
    K = min(K_r, r - 1)
    Km = min(K_r, L)
    stk = bm.stk
    tagw = bm.tagw

    # 1. shift tau: cyclic left rotate by one word (0 Toffoli)
    for bit in range(degree):
        lane = km.array([tau[w][bit] for w in range(L + 1)])
        builder.left_rotate(lane, 1)

    # 2. discrepancy delta = sigma0*S_r + sum sigma_i * S_{r-i}
    delta_t = builder.alloc_qubits(degree)
    builder.ixor_gf2_mul(sigma[0], syndromes[r - 1], target=delta_t, field=gf)
    for i in range(1, K + 1):
        builder.ixor_gf2_mul(sigma[i], syndromes[r - 1 - i], target=delta_t,
                             field=gf)

    # 3. flags: eq0 = (delta == 0); nz = not eq0; dn = not d7;
    #    rep = nz and dn
    eq0 = builder.alloc_qubits(1)[0]
    builder.flip_if_equal(delta_t, 0, target=eq0)
    nz = _not(builder, eq0)
    dn = _not(builder, bm.d[7])          # d >= 0
    rep = _and(builder, nz, dn)
    nrep = _not(builder, rep)

    # 4. alpha = delta * sigma0 ; alpha_inv = inv(alpha)
    alpha_t = builder.alloc_qubits(degree)
    builder.init_gf2_mul(delta_t, sigma[0], target=alpha_t, field=gf)
    alpha_inv, inv_scaff = builder.init_gf2_inverse_with_scaffold(
        alpha_t, field=gf)

    # 5. conditional routing: swap sigma <-> tau under rep
    for i in range(Km + 1):
        builder.cswap(rep, sigma[i], tau[i])

    # 6. shared MADD: select the multiplier by cswap(rep, alpha, alpha_inv)
    #    (12 Toffolis) and then multiply uncontrolled (63 Toffolis per word),
    #    instead of two classically/quantum-controlled multiplications (75
    #    each).  The cswap is undone after the loop.
    builder.cswap(rep, alpha_t, alpha_inv)
    for i in range(Km + 1):
        builder.ixor_gf2_mul(alpha_t, tau[i], target=sigma[i], field=gf)
    builder.cswap(rep, alpha_t, alpha_inv)

    # 7. alpha clears: del-with-scaffold, then MBU-erase by HMR
    builder.del_gf2_inverse_with_scaffold(alpha_t, target=alpha_inv,
                                          scaffold=inv_scaff, field=gf)
    builder.free(inv_scaff)
    builder.free(alpha_inv)
    builder.hmr(alpha_t, bm.c_alpha[r - 1])
    builder.free(alpha_t)

    # 8. clear nrep (mirror of its creation)
    builder.cx(rep, nrep)
    builder.x(nrep)
    builder.free(nrep)

    # 9. dn2 := dn (copy of the pre-update sign flag; dn itself must later
    #    mirror d7_new, so rep's clear uses this copy)
    dn2 = builder.alloc_qubits(1)[0]
    builder.cx(dn, dn2)

    # 10. clear eq0 while delta_t still holds delta (pre-push)
    builder.flip_if_equal(delta_t, 0, target=eq0)

    # 11. fused-Q push on every d < 0 round (control = d7, pre-update);
    #     delta_t swaps its delta into the stack (and becomes 0 on correct
    #     paths, since the vacated slot is empty)
    for i in range(bm.caps - 2, -1, -1):
        builder.cswap(bm.d[7], stk[i], stk[i + 1])
    for i in range(degree):
        builder.cswap(bm.d[7], delta_t[i], stk[0][i])
    for bp, on in enumerate(bitlist(r, tagw)):
        if on:
            builder.cx(bm.d[7], stk[0][degree + bp])

    # 12. d := -d if rep (the complement); d7 = d7_new
    builder.cx(rep, bm.d)

    # 13. dn -> 1  (dn = not(d7_pre) ^ d7_new ^ rep = 1)
    builder.cx(bm.d[7], dn)
    builder.cx(rep, dn)

    # 14. clear rep: rep ^= nz * dn2 == nz * not(d7_pre) == rep
    builder.del_and(nz, dn2, rep)
    builder.free(rep)

    # 15-16. clear dn2 = not(d7_pre): dn2 ^= dn(=1) -> d7_pre,
    #         dn2 ^= d7_new -> d7_pre ^ d7_new = rep = 0
    builder.cx(dn, dn2)
    builder.cx(bm.d[7], dn2)
    # dn2 now equals the old rep flag: MBU-erase it; the reverse round cancels
    # the HMR kick with c_dn2 and rep2.
    builder.hmr(dn2, bm.c_dn2[r - 1])
    builder.free(dn2)

    # 17. clear dn
    builder.x(dn)
    builder.free(dn)

    # 18. nz = (delta != 0) can no longer be cleared from delta_t here
    #     (on pushed rounds delta_t was zeroed by the stack swap):
    #     MBU-erase it; the reverse round cancels the kick with c_nz, nz2.
    builder.hmr(nz, bm.c_nz[r - 1])
    builder.free(nz)
    builder.free(eq0)

    # 19. the +1 (completes d := -d or d := d+1)
    builder.iadd(1, target=bm.d)

    # 20. MBU-erase delta by HMR (post-push value: 0 on push rounds, delta
    #     otherwise; the reverse pass matches this exactly)
    builder.hmr(delta_t, bm.c_delta[r - 1])
    builder.free(delta_t)


def bm_round_rev(builder, bm, gf, syndromes, r, K_r):
    """Reverse BM round r (1-based)."""
    L = bm.L
    degree = bm.degree
    sigma, tau = bm.sigma, bm.tau
    Km = min(K_r, L)
    K = min(K_r, r - 1)
    stk = bm.stk
    tagw = bm.tagw

    # 1. undo the +1: d = the complemented value (sign = rep OR pushed)
    builder.isub(1, target=bm.d)

    # 2. branch detection: rt = (top tag == r); rep = d7 AND NOT rt
    rt = builder.alloc_qubits(1)[0]
    builder.flip_if_equal(stk[0][degree:], r, target=rt)
    rep = builder.alloc_qubits(1)[0]
    builder.cx(bm.d[7], rep)
    builder.ccx(bm.d[7], rt, rep)
    nrep = _not(builder, rep)

    # 3. rt2 := d7 AND nrep (equals rt on correct paths; survives rt's clear)
    rt2 = _and(builder, bm.d[7], nrep)

    # 4. clear rt while the top tag is still the original (pre-shift)
    builder.flip_if_equal(stk[0][degree:], r, target=rt)
    builder.free(rt)

    # 5. un-tag under rt2 (mirror of the forward tag write)
    _xor_imm_under(builder, stk[0][degree:], r, rt2)

    # 6. pop the value under rt2 (mirror of the forward push), then un-shift
    delta_t = builder.alloc_qubits(degree)
    for i in range(degree):
        builder.cswap(rt2, delta_t[i], stk[0][i])
    for i in range(bm.caps - 1):
        builder.cswap(rt2, stk[i], stk[i + 1])
    builder.del_and(bm.d[7], nrep, rt2)
    builder.free(rt2)

    # 7. delta_inv := inv(sigma0_post); under rep, delta_t ^= delta_inv turns
    #    delta_t into inv(sigma0_post) == delta (the scaled identity).  The
    #    scaffold is kept alive until step 13: its del needs sigma0_post,
    #    which the MADD would destroy -- hence the keeper at step 8.
    delta_inv, dinv_scaff = builder.init_gf2_inverse_with_scaffold(
        sigma[0], field=gf)
    for i in range(degree):
        builder.ccx(rep, delta_inv[i], delta_t[i])

    # 8. keep sigma0_post (for the step-13 del)
    s0_keep = builder.alloc_qubits(degree)
    for i in range(degree):
        builder.cx(sigma[0][i], s0_keep[i])

    # 9. multipliers: alpha_a = delta'*sigma0 (retain m), alpha_b = delta'*tau0
    #    (forward alpha), binv = inv(alpha_b) (replace m).
    alpha_a = builder.alloc_qubits(degree)
    builder.init_gf2_mul(delta_t, sigma[0], target=alpha_a, field=gf)
    alpha_b = builder.alloc_qubits(degree)
    builder.init_gf2_mul(delta_t, tau[0], target=alpha_b, field=gf)
    binv, bscaff = builder.init_gf2_inverse_with_scaffold(alpha_b, field=gf)

    # 10. reverse MADD: select alpha_a (nrep) or binv (rep) by cswap, then
    #     one uncontrolled multiplication per word; undo the cswap after.
    builder.cswap(rep, alpha_a, binv)
    for i in range(Km + 1):
        builder.ixor_gf2_mul(alpha_a, tau[i], target=sigma[i], field=gf)
    builder.cswap(rep, alpha_a, binv)

    # 11. neg corrections for the forward MBU kickbacks.
    #   <c_alpha, alpha> per branch: the forward alpha is reconstructed as
    #   alpha_a (retain) / alpha_b (replace).
    #   <c_delta, delta_postpush> is split over two points: here delta_t is
    #   delta exactly on the rep branch (so gate on rep), and after step 14
    #   it is delta exactly on the nrep/non-pushed branch.
    for i in range(degree):
        builder.push_condition(bm.c_delta[r - 1][i])
        builder.cz(rep, delta_t[i])
        builder.pop_condition()
    for i in range(degree):
        builder.push_condition(bm.c_alpha[r - 1][i])
        builder.cz(nrep, alpha_a[i])
        builder.cz(rep, alpha_b[i])
        builder.pop_condition()

    # 12. clear the multiplier temps (operands still valid here)
    builder.del_gf2_inverse_with_scaffold(alpha_b, target=binv,
                                          scaffold=bscaff, field=gf)
    builder.free(bscaff)
    builder.free(binv)
    builder.del_gf2_mul(delta_t, tau[0], target=alpha_b, field=gf)
    builder.free(alpha_b)
    # (sigma[0] is modified by the reverse MADD on replace rounds; the
    # keeper holds the sigma0_post value used when alpha_a was formed)
    builder.del_gf2_mul(delta_t, s0_keep, target=alpha_a, field=gf)
    builder.free(alpha_a)

    # 13. delta' clear, replace branch: delta_t ^= delta_inv == delta
    for i in range(degree):
        builder.ccx(rep, delta_inv[i], delta_t[i])
    builder.del_gf2_inverse_with_scaffold(s0_keep, target=delta_inv,
                                          scaffold=dinv_scaff, field=gf)
    builder.free(dinv_scaff)
    builder.free(delta_inv)

    # 14. delta' clear, retain/no-op branch: reverse convolution with the
    #     restored sigma, gated on nrep (on rep rounds sigma is the shifted
    #     tau, whose convolution is not the discrepancy)
    builder.ixor_gf2_mul(sigma[0], syndromes[r - 1], target=delta_t,
                         field=gf, control=nrep)
    for i in range(1, K + 1):
        builder.ixor_gf2_mul(sigma[i], syndromes[r - 1 - i], target=delta_t,
                             field=gf, control=nrep)
    # <c_delta, delta> on the nrep / non-pushed branch (on pushed rounds
    # delta_t is 0 here, matching the forward post-push value).
    for i in range(degree):
        builder.push_condition(bm.c_delta[r - 1][i])
        builder.cz(nrep, delta_t[i])
        builder.pop_condition()
    builder.free(delta_t)

    # 16. un-swap
    for i in range(Km + 1):
        builder.cswap(rep, sigma[i], tau[i])

    # 17. restore the pre-round d: undo the complement under rep
    builder.cx(rep, bm.d)

    # 20. un-shift tau (inverse cyclic rotate)
    for bit in range(degree):
        lane = km.array([tau[w][bit] for w in range(L + 1)])
        builder.right_rotate(lane, 1)

    # ---- final MBU completion block -------------------------------------
    # The state is now the pre-round state again.  Recompute the forward
    # discrepancy delta2 = conv(sigma, S_r); it gives
    #   * rep2 = (delta2 != 0) and (d[7] == 0)  == rep   (so rep / nrep can be
    #     cleared reversibly), and
    #   * inv(delta2) == sigma0_post on replace rounds (the scaled identity),
    #     while sigma[0] == sigma0_post on retain rounds.
    # The keeper's HMR (deferred from step 15) kicks back
    # (-1)^{<c_keep, sigma0_post>}; cancel it with these reconstructed
    # values, then clean everything.
    delta2 = builder.alloc_qubits(degree)
    builder.ixor_gf2_mul(sigma[0], syndromes[r - 1], target=delta2, field=gf)
    for i in range(1, K + 1):
        builder.ixor_gf2_mul(sigma[i], syndromes[r - 1 - i], target=delta2,
                             field=gf)
    eq = builder.alloc_qubits(1)[0]
    builder.flip_if_equal(delta2, 0, target=eq)
    nz2 = builder.alloc_qubits(1)[0]
    builder.cx(eq, nz2)
    builder.x(nz2)
    dn = builder.alloc_qubits(1)[0]
    builder.cx(bm.d[7], dn)
    builder.x(dn)
    rep2 = builder.alloc_qubits(1)[0]
    builder.init_and(nz2, dn, rep2)
    # cancel the forward HMR kicks of dn2 (= old rep = rep2) and nz
    builder.push_condition(bm.c_dn2[r - 1][0])
    builder.z(rep2)
    builder.pop_condition()
    builder.push_condition(bm.c_nz[r - 1][0])
    builder.z(nz2)
    builder.pop_condition()

    invdelta, iscaff = builder.init_gf2_inverse_with_scaffold(delta2, field=gf)
    builder.hmr(s0_keep, bm.c_keep[r - 1])
    for i in range(degree):
        builder.push_condition(bm.c_keep[r - 1][i])
        builder.cz(nrep, sigma[0][i])
        builder.cz(rep, invdelta[i])
        builder.pop_condition()
    builder.free(s0_keep)
    builder.del_gf2_inverse_with_scaffold(delta2, target=invdelta,
                                          scaffold=iscaff, field=gf)
    builder.free(invdelta)
    builder.free(iscaff)

    # clear nrep (mirror of its creation) and then rep (rep == rep2)
    builder.cx(rep, nrep)
    builder.x(nrep)
    builder.free(nrep)
    builder.cx(rep2, rep)
    builder.free(rep)

    # clear the recomputation helpers and delta2
    builder.del_and(nz2, dn, rep2)
    builder.free(rep2)
    builder.x(dn)
    builder.cx(bm.d[7], dn)
    builder.free(dn)
    builder.x(nz2)
    builder.cx(eq, nz2)
    builder.free(nz2)
    builder.flip_if_equal(delta2, 0, target=eq)
    builder.free(eq)
    builder.ixor_gf2_mul(sigma[0], syndromes[r - 1], target=delta2, field=gf)
    for i in range(1, K + 1):
        builder.ixor_gf2_mul(sigma[i], syndromes[r - 1 - i], target=delta2,
                             field=gf)
    builder.free(delta2)


# ----------------------------------------------------------------------------
# Normalization, product, sqrt transform
# ----------------------------------------------------------------------------

def normalize_sigma(builder, sigma, sigma0_keep, gf):
    """sigma := sigma * inv(sigma0); keeps sigma0_pre in sigma0_keep."""
    L1 = len(sigma) - 1
    degree = len(sigma[0])
    # delta = inv(sigma0)
    delta, dscaff = builder.init_gf2_inverse_with_scaffold(sigma[0], field=gf)
    # keep sigma0_pre
    for i in range(degree):
        builder.cx(sigma[0][i], sigma0_keep[i])
    for w in range(L1 + 1):
        t = builder.alloc_qubits(degree)
        builder.init_gf2_mul(delta, sigma[w], target=t, field=gf)
        builder.cx(t, sigma[w])
        builder.cx(sigma[w], t)
        builder.cx(t, sigma[w])
        builder.ixor_gf2_mul(sigma0_keep, sigma[w], target=t, field=gf)
        builder.free(t)
    # NOTE: sigma[0] now holds the normalized value, so the inverse's input
    # is the keeper (the original sigma0_pre).
    builder.del_gf2_inverse_with_scaffold(sigma0_keep, target=delta,
                                          scaffold=dscaff, field=gf)
    builder.free(dscaff)
    builder.free(delta)


def unnormalize_sigma(builder, sigma, sigma0_keep, gf):
    """sigma := sigma * sigma0_pre (reverse of normalize_sigma)."""
    L1 = len(sigma) - 1
    degree = len(sigma[0])
    delta, dscaff = builder.init_gf2_inverse_with_scaffold(sigma0_keep, field=gf)
    for w in range(L1 + 1):
        t = builder.alloc_qubits(degree)
        builder.init_gf2_mul(sigma0_keep, sigma[w], target=t, field=gf)
        builder.cx(t, sigma[w])
        builder.cx(sigma[w], t)
        builder.cx(t, sigma[w])
        builder.ixor_gf2_mul(delta, sigma[w], target=t, field=gf)
        builder.free(t)
    builder.del_gf2_inverse_with_scaffold(sigma0_keep, target=delta,
                                          scaffold=dscaff, field=gf)
    builder.free(dscaff)
    builder.free(delta)


def omega_product(builder, syndromes, sigma, K_cut, gf, *, reverse=False):
    n = len(syndromes)
    if reverse:
        for k in range(1, n):
            for j in range(1, min(k, K_cut) + 1):
                builder.ixor_gf2_mul(sigma[j], syndromes[k - j],
                                     target=syndromes[k], field=gf)
    else:
        for k in range(n - 1, 0, -1):
            for j in range(1, min(k, K_cut) + 1):
                builder.ixor_gf2_mul(sigma[j], syndromes[k - j],
                                     target=syndromes[k], field=gf)


# ----------------------------------------------------------------------------
# Linear maps over F2 (square / sqrt of a field element, in place)
# ----------------------------------------------------------------------------

def _invert_f2_mat(mat, n):
    """Inverse of an invertible F2 matrix given as row bitmasks."""
    A = [mat[r] | (1 << (n + r)) for r in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if (A[r] >> col) & 1)
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
        for r in range(n):
            if r != col and ((A[r] >> col) & 1):
                A[r] ^= A[col]
    return [A[r] >> n for r in range(n)]


def _linear_map_inplace(builder, target, mat):
    """Apply the F2-linear map (mat: list of row masks, little endian) to the
    little-endian register `target`, in place, CNOT-only.  Uses a fresh
    scratch register y := M*x, then a 3-CX swap dance, then y ^= M^-1*x_new
    (== x_old) to clear the scratch."""
    n = len(target)
    inv = _invert_f2_mat(mat, n)
    y = builder.alloc_qubits(n)

    def layer(src, dst, m):
        for b in range(n):
            parity = [src[k] for k in range(n) if (m[b] >> k) & 1]
            if parity:
                builder.cx(parity, dst[b])

    layer(target, y, mat)
    builder.cx(y, target)
    builder.cx(target, y)
    builder.cx(y, target)
    layer(target, y, inv)
    builder.free(y)


def _sq_mat(gf):
    d = gf.degree
    mat = [0] * d
    for k in range(d):
        v = gf.mul(1 << k, 1 << k)
        for b in range(d):
            if (v >> b) & 1:
                mat[b] |= 1 << k
    return mat


def _sqrt_mat(gf):
    # inverse of the squaring map
    d = gf.degree
    sqm = _sq_mat(gf)
    # invert the F2 matrix
    A = [[(sqm[r] >> c) & 1 for c in range(d)] for r in range(d)]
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
                inv[r] |= 1 << c
    return inv


def sqrt_transform(builder, sigma, gf, *, reverse=False):
    """sigma -> (E, O): E_i = sqrt(sigma_{2i}) at sigma[0..17],
    O_i = sqrt(sigma_{2i+1}) at sigma[18..35].  reverse=True undoes it.

    The permutation word i <- word (2i mod L) for i = 1..L-1 (L = n//2) is
    decomposed into cycles and realized as chains of adjacent SWAPs
    (0 Toffoli)."""
    L1 = len(sigma) - 1          # == n//2
    L = L1
    sqrtm = _sqrt_mat(gf)
    sqm = _sq_mat(gf)
    # permutation word i <- word (2i mod L) for i = 1..L-1 (words 0 and L fixed)
    seen = [False] * L
    cycles = []
    for i in range(1, L):
        if seen[i]:
            continue
        cyc = []
        x = i
        while not seen[x]:
            seen[x] = True
            cyc.append(x)
            x = (2 * x) % L
        if len(cyc) > 1:
            cycles.append(cyc)
    mat = sqrtm if not reverse else sqm
    if not reverse:
        for cyc in cycles:
            for j in range(len(cyc) - 1):
                builder.swap(sigma[cyc[j]], sigma[cyc[j + 1]])
    else:
        for cyc in reversed(cycles):
            for j in range(len(cyc) - 2, -1, -1):
                builder.swap(sigma[cyc[j]], sigma[cyc[j + 1]])
    for w in range(L1 + 1):
        _linear_map_inplace(builder, sigma[w], mat)


# ----------------------------------------------------------------------------
# Aligned fixed-schedule EEA, continued-fraction reconstruction, Chien scan
# ----------------------------------------------------------------------------
#
# Widths (all derived from L = n//2):
#     T  = L                number of fixed EEA iterations
#     W0 = L//2 + 1         words in E (and in O); the aligned arrays
#     W  = W0 + 1           cyclic-buffer width for the reconstruction
#     dw = (T + W0).bit_length()   width of the schedule counters
#
# The EEA runs on a *copy* of (E, O) (the sigma array is kept for the root
# test), and its quotients are parked in the zeroed syndrome words
# S[L..n-1].  The schedule decisions (fire flags) are kept as qubits until
# the un-elimination pass; their helper ancillas are cleaned immediately.
#
# Degree encoding: e = degree + 1, so e in [0, W0].  This makes the "done"
# state simply e1 == 0 and removes the need for an explicit done flag.

def _alloc_words(builder, count, degree):
    return [builder.alloc_qubits(degree) for _ in range(count)]


def _free_words(builder, words):
    for w in words:
        builder.free(w)


def _deg_plus_one(builder, words, e, sign):
    """e += sign*(deg(words)+1).  Works for the zero polynomial (deg=-1 -> 0).

    sign=+1 computes; sign=-1 uncomputes (expects e to hold deg+1).
    Helper ancillas are allocated, used and cleared here.
    """
    W = len(words)
    nz = [builder.alloc_qubits(1)[0] for _ in range(W)]
    above = [builder.alloc_qubits(1)[0] for _ in range(max(0, W - 1))]
    ind = [builder.alloc_qubits(1)[0] for _ in range(W)]

    # --- compute helpers ---
    for i in range(W):
        builder.flip_if_equal(words[i], 0, target=nz[i])
        builder.x(nz[i])
    if W >= 2:
        builder.cx(nz[W - 1], above[W - 2])
        for i in range(W - 3, -1, -1):
            a, b, t = above[i + 1], nz[i + 1], above[i]
            builder.cx(a, t)
            builder.cx(b, t)
            builder.ccx(a, b, t)
    for i in range(W):
        builder.cx(nz[i], ind[i])
        if i < W - 1:
            builder.ccx(above[i], nz[i], ind[i])

    # --- accumulate / subtract i+1 for the highest nonzero word ---
    f = builder.iadd if sign > 0 else builder.isub
    for i in range(W):
        f(i + 1, target=e, control=ind[i])

    # --- clear helpers (exact reverse of the computation above) ---
    for i in range(W - 1, -1, -1):
        if i < W - 1:
            builder.ccx(above[i], nz[i], ind[i])
        builder.cx(nz[i], ind[i])
    if W >= 2:
        for i in range(0, W - 2):
            a, b, t = above[i + 1], nz[i + 1], above[i]
            builder.ccx(a, b, t)
            builder.cx(b, t)
            builder.cx(a, t)
        builder.cx(nz[W - 1], above[W - 2])
    for i in range(W - 1, -1, -1):
        builder.x(nz[i])
        builder.flip_if_equal(words[i], 0, target=nz[i])

    for q in nz:
        builder.free(q)
    for q in above:
        builder.free(q)
    for q in ind:
        builder.free(q)


def _fire_cone(builder, e0, e1, c, r0top, target, degree):
    """target ^= fire, where

        fire = (e1 != 0) and (c + e1 > e0) and ((r0top != 0) or (e1 == 1))

    (e = degree+1 encoding; the first factor is "not done", the second is
    c >= d0-d1+1, and the third is r0[top]!=0 or d1==0.)  All helper qubits
    are back at zero on return; `target` is the only thing modified.
    """
    dw = len(e0)
    undo = []

    def act(fn, inv):
        fn()
        undo.append(inv)

    tmp = builder.alloc_qubits(dw)
    act(lambda: builder.iadd(c, target=tmp),
        lambda: builder.isub(c, target=tmp))
    act(lambda: builder.iadd(e1, target=tmp),
        lambda: builder.isub(e1, target=tmp))

    ge = builder.alloc_qubits(1)[0]
    ztop = builder.alloc_qubits(1)[0]
    fz = builder.alloc_qubits(1)[0]
    f1 = builder.alloc_qubits(1)[0]
    nz = builder.alloc_qubits(1)[0]
    orr = builder.alloc_qubits(1)[0]
    t1 = builder.alloc_qubits(1)[0]
    nfz = builder.alloc_qubits(1)[0]
    ff = builder.alloc_qubits(1)[0]

    def c_ge():
        builder.flip_if_greater_than(tmp, e0, target=ge)

    def c_ztop():
        builder.flip_if_equal(r0top, 0, target=ztop)

    def c_fz():
        builder.flip_if_equal(e1, 0, target=fz)

    def c_f1():
        builder.flip_if_equal(e1, 1, target=f1)

    act(c_ge, c_ge)
    act(c_ztop, c_ztop)
    act(c_fz, c_fz)
    act(c_f1, c_f1)

    def g_nz():
        builder.cx(ztop, nz)
        builder.x(nz)

    def g_or():
        builder.cx(nz, orr)
        builder.cx(f1, orr)
        builder.ccx(nz, f1, orr)

    def g_t1():
        builder.ccx(ge, orr, t1)

    def g_nfz():
        builder.cx(fz, nfz)
        builder.x(nfz)

    def g_ff():
        builder.ccx(t1, nfz, ff)

    for fn in (g_nz, g_or, g_t1, g_nfz, g_ff):
        act(fn, fn)

    builder.cx(ff, target)

    for th in reversed(undo):
        th()
    for q in (tmp,):
        builder.free(q)
    for q in (ge, ztop, fz, f1, nz, orr, t1, nfz, ff):
        builder.free(q)


def _eea_step_fwd(builder, r0, r1, park, e0, e1, c, f_it, hc_it,
                  gf, degree):
    """One forward elimination iteration.

    park: zeroed syndrome word that receives q (S[L+it]).  q is cleared by
    X-basis measurement (MBU) and a classically-conditioned Z fixup on the
    parked copy of q; this avoids keeping a 12-bit copy of the old top word
    for every iteration.
    """
    W0 = len(r0)
    top = W0 - 1
    invtop, iscaff = builder.init_gf2_inverse_with_scaffold(
        r1[top], field=gf)
    qreg = builder.alloc_qubits(degree)
    builder.init_gf2_mul(r0[top], invtop, target=qreg, field=gf)
    # park q in the zeroed syndrome word
    for b in range(degree):
        builder.cx(qreg[b], park[b])
    # r0 ^= q * r1
    for i in range(W0):
        builder.ixor_gf2_mul(qreg, r1[i], target=r0[i], field=gf)
    # rotate r0 left by one word
    for b in range(degree):
        lane = km.array([r0[w][b] for w in range(W0)])
        builder.left_rotate(lane, 1)
    # clear qreg by MBU: HMR gives kick (-1)^{c.q}; park still holds q, so a
    # conditioned Z on park cancels it.  (qbits are left allocated: bits do
    # not count toward the score.)
    qbits = builder.alloc_bits(degree)
    builder.hmr(qreg, qbits)
    for b in range(degree):
        builder.push_condition(qbits[b])
        builder.z(park[b])
        builder.pop_condition()
    builder.free(qreg)
    builder.del_gf2_inverse_with_scaffold(r1[top], target=invtop,
                                          scaffold=iscaff, field=gf)
    builder.free(invtop)
    builder.free(iscaff)

    # c += 1
    builder.iadd(1, target=c)
    # fire flag -> f_it
    _fire_cone(builder, e0, e1, c, r0[top], f_it, degree)
    # schedule update under fire
    for i in range(W0):
        builder.cswap(f_it, r0[i], r1[i])
    builder.cswap(f_it, e0, e1)
    builder.isub(c, target=e1, control=f_it)
    for b in range(len(c)):
        builder.cswap(f_it, c[b], hc_it[b])


def _eea_step_rev(builder, r0, r1, park, e0, e1, c, f_it, hc_it,
                  gf, degree):
    """Exact inverse of _eea_step_fwd."""
    W0 = len(r0)
    top = W0 - 1
    # undo the schedule update (reverse gate order)
    for b in range(len(c)):
        builder.cswap(f_it, c[b], hc_it[b])
    builder.iadd(c, target=e1, control=f_it)
    builder.cswap(f_it, e0, e1)
    for i in range(W0):
        builder.cswap(f_it, r0[i], r1[i])
    # recompute the fire cone from the (restored) inputs -> clears f_it
    _fire_cone(builder, e0, e1, c, r0[top], f_it, degree)
    builder.isub(1, target=c)
    # rotate r0 back right by one word
    for b in range(degree):
        lane = km.array([r0[w][b] for w in range(W0)])
        builder.right_rotate(lane, 1)
    # undo r0 ^= q * r1 using the parked q
    for i in range(W0):
        builder.ixor_gf2_mul(park, r1[i], target=r0[i], field=gf)
    # recompute q = r0top / r1top from the restored state, clear the parking
    qreg, scaff = builder.init_gf2_div_with_scaffold(
        r0[top], r1[top], field=gf)
    for b in range(degree):
        builder.cx(qreg[b], park[b])
    builder.del_gf2_div_with_scaffold(r0[top], r1[top], target=qreg,
                                      scaffold=scaff, field=gf)
    builder.free(qreg)
    builder.free(scaff)


def _init_st_buffers(builder, s0, t1, e0i, e1i, W0, W):
    """XOR the one-hot reconstruction initial state into s0 / t1.

    s0[W0 - e0i] = 1  (i.e. word 17-dE),  t1[W0 - e1i] = 1.
    Self-inverse: call twice to clear.
    """
    for p in range(W0):
        flag = builder.alloc_qubits(1)[0]
        builder.flip_if_equal(e0i, W0 - p, target=flag)
        builder.cx(flag, s0[p][0])
        builder.flip_if_equal(e0i, W0 - p, target=flag)
        builder.free(flag)
    for p in range(W):
        flag = builder.alloc_qubits(1)[0]
        builder.flip_if_equal(e1i, W0 - p, target=flag)
        builder.cx(flag, t1[p][0])
        builder.flip_if_equal(e1i, W0 - p, target=flag)
        builder.free(flag)


def _mul_words_inplace(builder, words, mul, cleaner, gf):
    """word := word * mul for every word, via a temporary and a swap.

    `cleaner` must satisfy cleaner * mul == 1 (used to zero the temporary:
    cleaner * (word*mul) == word_old)."""
    degree = len(mul)
    for w in words:
        t = builder.alloc_qubits(degree)
        builder.init_gf2_mul(mul, w, target=t, field=gf)
        builder.cx(t, w)
        builder.cx(w, t)
        builder.cx(t, w)
        builder.ixor_gf2_mul(cleaner, w, target=t, field=gf)
        builder.free(t)


def _linear_controls(words, coeffs, degree, gf, bitpos, squared=False):
    """Linear map  value -> sum_i coeffs[i] * words[i]  as per-output-bit
    lists of input qubits (each list is applied with builder.cx(list, out)).

    squared=True uses coeffs[i] * (word_bit)^2 (Frobenius is F2-linear), i.e.
    the value sum_i coeffs[i] * words[i]^2."""
    masks = [0] * degree
    pos = 0
    for w, co in zip(words, coeffs):
        if co:
            for k in range(degree):
                bk = gf.mul(1 << k, 1 << k) if squared else (1 << k)
                v = gf.mul(co, bk)
                for b in bitpos[v]:
                    masks[b] |= 1 << (pos + k)
        pos += degree
    out = []
    for b in range(degree):
        m = masks[b]
        lst = []
        while m:
            low = m & -m
            idx = low.bit_length() - 1
            r, k = divmod(idx, degree)
            lst.append(words[r][k])
            m ^= low
        out.append(lst)
    return out


def _apply_controls(builder, controls, dst):
    for b, lst in enumerate(controls):
        if lst:
            builder.cx(lst, dst[b])


def eea_scan_stage(builder, syndromes, sigma, error_mbuc, gcd_keep, gf,
                   n, m, degree, level=3, stop_after=None):
    """EEA elimination + reconstruction + Chien scan + all mirrors.

    On return sigma, syndromes and gcd_keep are unchanged; all ancillas are
    cleared and the only net effect is the accumulated global phase.
    """
    L = n // 2
    W0 = L // 2 + 1
    W = W0 + 1
    T = L
    dw = (T + W0).bit_length()
    top = W0 - 1
    assert len(sigma) == 2 * W0

    # ---- working copies of (E, O) -------------------------------------------------
    r0 = _alloc_words(builder, W0, degree)
    r1 = _alloc_words(builder, W0, degree)
    for w in range(W0):
        builder.cx(sigma[w], r0[w])
        builder.cx(sigma[W0 + w], r1[w])
    if stop_after == 'copy':
        return

    with builder.mark('eea_degrees'):
        e0 = builder.alloc_qubits(dw)
        e1 = builder.alloc_qubits(dw)
        _deg_plus_one(builder, r0, e0, +1)
        if stop_after == 'deg0':
            return
        _deg_plus_one(builder, r1, e1, +1)
        e0i = builder.alloc_qubits(dw)
        e1i = builder.alloc_qubits(dw)
        builder.cx(e0, e0i)
        builder.cx(e1, e1i)
    if stop_after == 'deg':
        return

    # if deg(E) < deg(O) (e0 < e1) swap the roles of the working copies and
    # degrees (as in the reference model).  After reconstruction the two
    # coefficient buffers are swapped back (A <-> B) before the Chien scan.
    sw = builder.alloc_qubits(1)[0]
    builder.flip_if_greater_than(e1, e0, target=sw, or_equal=False)
    for w in range(W0):
        builder.cswap(sw, r0[w], r1[w])
    builder.cswap(sw, e0, e1)
    builder.cswap(sw, e0i, e1i)

    # align E and O at the top word (leading coefficient at word W0-1):
    # shift = W0 - e (e = degree+1)
    sh0 = builder.alloc_qubits(dw)
    builder.iadd(W0, target=sh0)
    builder.isub(e0, target=sh0)
    for b in range(degree):
        lane = km.array([r0[w][b] for w in range(W0)])
        builder.left_rotate(lane, sh0)
    sh1 = builder.alloc_qubits(dw)
    builder.iadd(W0, target=sh1)
    builder.isub(e1, target=sh1)
    for b in range(degree):
        lane = km.array([r1[w][b] for w in range(W0)])
        builder.left_rotate(lane, sh1)
    if stop_after == 'align':
        return

    c = builder.alloc_qubits(dw)
    f = [builder.alloc_qubits(1)[0] for _ in range(T)]
    hc = [builder.alloc_qubits(dw) for _ in range(T)]

    with builder.mark('eea_eliminate'):
        for it in range(T):
            _eea_step_fwd(builder, r0, r1, syndromes[L + it], e0, e1, c,
                          f[it], hc[it], gf, degree)
            if stop_after == f'elim{it + 1}':
                return
    if stop_after == 'elim':
        return

    # the aligned remainder array is the (constant) gcd in exactly one word
    # (word a_f mod W0).  Rotate r0 right by shift0 = (W0-e0+c) mod W0 so the
    # gcd sits at word 0; then r0[1:] and all of r1 are zero and are reused
    # as reconstruction-buffer words (s1 and t1 respectively).
    tmp0 = builder.alloc_qubits(dw)
    f0a = builder.alloc_qubits(1)[0]
    f0b = builder.alloc_qubits(1)[0]
    builder.iadd(W0, target=tmp0)
    builder.isub(e0, target=tmp0)
    builder.iadd(c, target=tmp0)
    builder.flip_if_greater_than(tmp0, W0, target=f0a, or_equal=True)
    builder.isub(W0, target=tmp0, control=f0a)
    builder.flip_if_greater_than(tmp0, W0, target=f0b, or_equal=True)
    builder.isub(W0, target=tmp0, control=f0b)
    for b in range(degree):
        lane = km.array([r0[w][b] for w in range(W0)])
        builder.right_rotate(lane, tmp0)
    builder.cx(r0[0], gcd_keep)

    if level >= 2:
        s0 = _alloc_words(builder, W, degree)
        s1 = list(r0[1:]) + [builder.alloc_qubits(degree) for _ in range(2)]
        t0 = _alloc_words(builder, W, degree)
        t1 = list(r1) + [builder.alloc_qubits(degree)]

        with builder.mark('eea_reconstruct'):
            _init_st_buffers(builder, s0, t1, e0i, e1i, W0, W)
            for it in range(T):
                q = syndromes[L + it]
                for i in range(W):
                    builder.ixor_gf2_mul(q, s1[i], target=s0[i], field=gf)
                    builder.ixor_gf2_mul(q, t1[i], target=t0[i], field=gf)
                for b in range(degree):
                    lane = km.array([s0[w][b] for w in range(W)])
                    builder.left_rotate(lane, 1)
                    lane = km.array([t0[w][b] for w in range(W)])
                    builder.left_rotate(lane, 1)
                for i in range(W):
                    builder.cswap(f[it], s0[i], s1[i])
                    builder.cswap(f[it], t0[i], t1[i])
        if stop_after == 'recon':
            return

        # exchanged roles when the initial (e0<e1) swap was applied
        for i in range(W):
            builder.cswap(sw, s0[i], t0[i])
            builder.cswap(sw, s1[i], t1[i])

        # ---- align A, B at coefficient 0 and normalize by 1/gcd ------------------
        tmp = builder.alloc_qubits(dw)
        g1 = builder.alloc_qubits(1)[0]
        g2 = builder.alloc_qubits(1)[0]
        builder.iadd(W0, target=tmp)
        builder.isub(e0, target=tmp)
        builder.iadd(c, target=tmp)
        builder.flip_if_greater_than(tmp, W, target=g1, or_equal=True)
        builder.isub(W, target=tmp, control=g1)
        builder.flip_if_greater_than(tmp, W, target=g2, or_equal=True)
        builder.isub(W, target=tmp, control=g2)
        for b in range(degree):
            lane = km.array([s0[w][b] for w in range(W)])
            builder.right_rotate(lane, tmp)
            lane = km.array([t0[w][b] for w in range(W)])
            builder.right_rotate(lane, tmp)
        invg, invscaff = builder.init_gf2_inverse_with_scaffold(gcd_keep,
                                                                field=gf)
        _mul_words_inplace(builder, s0, invg, gcd_keep, gf)
        _mul_words_inplace(builder, t0, invg, gcd_keep, gf)
        if stop_after == 'norm':
            return

        # ---- Chien scan ---------------------------------------------------------
        bitpos = [[] for _ in range(1 << degree)]
        for v in range(1 << degree):
            bitpos[v] = [b for b in range(degree) if (v >> b) & 1]
        gamma_inv = gf.invert(gf.primitive_element)

        if level >= 3:
            with builder.mark('chien_scan'):
                beta = 1
                for j in range(m):
                    if j:
                        beta = gf.mul(beta, gamma_inv)
                    b2 = gf.mul(beta, beta)
                    p2 = [1] * W
                    for i in range(1, W):
                        p2[i] = gf.mul(p2[i - 1], b2)
                    pows = [1] * max(W, L)
                    for i in range(1, len(pows)):
                        pows[i] = gf.mul(pows[i - 1], beta)
                    coeffs_sig = [p2[i] for i in range(W0)] + \
                        [gf.mul(p2[i], beta) for i in range(W0)]
                    controls_sig = _linear_controls(sigma, coeffs_sig, degree,
                                                    gf, bitpos, squared=True)
                    controls_om = _linear_controls(syndromes[:L], pows[:L],
                                                   degree, gf, bitpos)
                    coeffs_psi = [gf.mul(p2[i], beta) for i in range(W)] + \
                        [p2[i] for i in range(W)]
                    controls_psi = _linear_controls(s0 + t0, coeffs_psi,
                                                    degree, gf, bitpos,
                                                    squared=True)

                    sig = builder.alloc_qubits(degree)
                    om = builder.alloc_qubits(degree)
                    psi = builder.alloc_qubits(degree)
                    rootf = builder.alloc_qubits(1)[0]
                    oroot = builder.alloc_qubits(degree)

                    _apply_controls(builder, controls_sig, sig)
                    builder.flip_if_equal(sig, 0, target=rootf)
                    if stop_after == 'scan0':
                        return
                    _apply_controls(builder, controls_om, om)
                    _apply_controls(builder, controls_psi, psi)
                    for b in range(degree):
                        builder.ccx(rootf, om[b], oroot[b])
                    builder.gf2_phase_by_product(oroot, psi,
                                                 mask=error_mbuc[j], field=gf)
                    for b in range(degree):
                        builder.ccx(rootf, om[b], oroot[b])
                    builder.flip_if_equal(sig, 0, target=rootf)
                    _apply_controls(builder, controls_sig, sig)
                    _apply_controls(builder, controls_om, om)
                    _apply_controls(builder, controls_psi, psi)
                    builder.free(sig)
                    builder.free(om)
                    builder.free(psi)
                    builder.free(rootf)
                    builder.free(oroot)

        # ---- exact mirrors --------------------------------------------------------
        with builder.mark('chien_unnormalize'):
            _mul_words_inplace(builder, s0, gcd_keep, invg, gf)
            _mul_words_inplace(builder, t0, gcd_keep, invg, gf)
            builder.del_gf2_inverse_with_scaffold(gcd_keep, target=invg,
                                                  scaffold=invscaff, field=gf)
            builder.free(invg)
            builder.free(invscaff)
            for b in range(degree):
                lane = km.array([s0[w][b] for w in range(W)])
                builder.left_rotate(lane, tmp)
                lane = km.array([t0[w][b] for w in range(W)])
                builder.left_rotate(lane, tmp)
            builder.iadd(W, target=tmp, control=g2)
            builder.flip_if_greater_than(tmp, W, target=g2, or_equal=True)
            builder.iadd(W, target=tmp, control=g1)
            builder.flip_if_greater_than(tmp, W, target=g1, or_equal=True)
            builder.isub(c, target=tmp)
            builder.iadd(e0, target=tmp)
            builder.isub(W0, target=tmp)
            builder.free(g1)
            builder.free(g2)
            builder.free(tmp)

        for i in range(W):
            builder.cswap(sw, s0[i], t0[i])
            builder.cswap(sw, s1[i], t1[i])

        with builder.mark('eea_unreconstruct'):
            for it in range(T - 1, -1, -1):
                q = syndromes[L + it]
                for i in range(W):
                    builder.cswap(f[it], s0[i], s1[i])
                    builder.cswap(f[it], t0[i], t1[i])
                for b in range(degree):
                    lane = km.array([s0[w][b] for w in range(W)])
                    builder.right_rotate(lane, 1)
                    lane = km.array([t0[w][b] for w in range(W)])
                    builder.right_rotate(lane, 1)
                for i in range(W):
                    builder.ixor_gf2_mul(q, s1[i], target=s0[i], field=gf)
                    builder.ixor_gf2_mul(q, t1[i], target=t0[i], field=gf)
            _init_st_buffers(builder, s0, t1, e0i, e1i, W0, W)
            _free_words(builder, s0)
            _free_words(builder, t0)
            for w in s1[W0 - 1:]:
                builder.free(w)
            builder.free(t1[W0])

    with builder.mark('eea_uneliminate'):
        # r0[0] still holds c_gcd: undo the gcd copy, then undo the
        # gcd-alignment rotation and its shift arithmetic.
        builder.cx(r0[0], gcd_keep)
        for b in range(degree):
            lane = km.array([r0[w][b] for w in range(W0)])
            builder.left_rotate(lane, tmp0)
        builder.iadd(W0, target=tmp0, control=f0b)
        builder.flip_if_greater_than(tmp0, W0, target=f0b, or_equal=True)
        builder.iadd(W0, target=tmp0, control=f0a)
        builder.flip_if_greater_than(tmp0, W0, target=f0a, or_equal=True)
        builder.isub(c, target=tmp0)
        builder.iadd(e0, target=tmp0)
        builder.isub(W0, target=tmp0)
        builder.free(f0a)
        builder.free(f0b)
        builder.free(tmp0)
        for it in range(T - 1, -1, -1):
            _eea_step_rev(builder, r0, r1, syndromes[L + it], e0, e1, c,
                          f[it], hc[it], gf, degree)
        # undo the initial alignment and its shift arithmetic
        for b in range(degree):
            lane = km.array([r0[w][b] for w in range(W0)])
            builder.right_rotate(lane, sh0)
        for b in range(degree):
            lane = km.array([r1[w][b] for w in range(W0)])
            builder.right_rotate(lane, sh1)
        builder.iadd(e0, target=sh0)
        builder.isub(W0, target=sh0)
        builder.free(sh0)
        builder.iadd(e1, target=sh1)
        builder.isub(W0, target=sh1)
        builder.free(sh1)
        # undo the initial (e0<e1) role swap
        builder.cswap(sw, e0, e1)
        builder.cswap(sw, e0i, e1i)
        for w in range(W0):
            builder.cswap(sw, r0[w], r1[w])
        # e0,e1 are the original (unswapped) degrees again -> sw := 0
        builder.flip_if_greater_than(e1, e0, target=sw, or_equal=False)
        builder.free(sw)
        builder.cx(e0, e0i)
        builder.cx(e1, e1i)
        builder.free(e0i)
        builder.free(e1i)
        _deg_plus_one(builder, r0, e0, -1)
        _deg_plus_one(builder, r1, e1, -1)
        builder.free(e0)
        builder.free(e1)
        for w in range(W0):
            builder.cx(sigma[w], r0[w])
            builder.cx(sigma[W0 + w], r1[w])
        _free_words(builder, r0)
        _free_words(builder, r1)
        builder.free(c)
        for q in f:
            builder.free(q)
        for q in hc:
            builder.free(q)


# ----------------------------------------------------------------------------
# Main build
# ----------------------------------------------------------------------------

def build_circuit(m=4095, n=70, degree=12, level=3, stop_after=None):
    gf = km.GF2Field(degree)
    L = n // 2
    builder = km.CircuitBuilder()
    syndromes = [builder.create_quantum_register(degree, name=f'S{i}')
                 for i in range(n)]
    error_mbuc = [builder.create_classical_register(degree, name=f'E{j}')
                  for j in range(m)]

    bm = BMRegs(builder, n, degree)
    sigma0_keep = builder.alloc_qubits(degree)
    gcd_keep = builder.alloc_qubits(degree)

    K_r = [min(r, L) for r in range(1, n + 1)]

    with builder.mark('forward_bm'):
        for r in range(1, n + 1):
            bm_round_fwd(builder, bm, gf, syndromes, r, K_r[r - 1])

    with builder.mark('normalize'):
        normalize_sigma(builder, bm.sigma, sigma0_keep, gf)

    with builder.mark('product'):
        omega_product(builder, syndromes, bm.sigma, L, gf, reverse=False)

    with builder.mark('sqrt'):
        sqrt_transform(builder, bm.sigma, gf, reverse=False)

    if stop_after == 'pre':
        return builder.finish_circuit()

    if level > 0:
        with builder.mark('eea_scan'):
            eea_scan_stage(builder, syndromes, bm.sigma, error_mbuc, gcd_keep,
                           gf, n, m, degree, level, stop_after)
        if stop_after is not None:
            return builder.finish_circuit()

    with builder.mark('un_sqrt'):
        sqrt_transform(builder, bm.sigma, gf, reverse=True)

    with builder.mark('un_product'):
        omega_product(builder, syndromes, bm.sigma, L, gf, reverse=True)

    with builder.mark('unnormalize'):
        unnormalize_sigma(builder, bm.sigma, sigma0_keep, gf)
        # after un-normalize sigma[0] == sigma0_pre again: clear the keeper
        builder.cx(bm.sigma[0], sigma0_keep)

    with builder.mark('reverse_bm'):
        for r in range(n, 0, -1):
            bm_round_rev(builder, bm, gf, syndromes, r, K_r[r - 1])
        # undo the two |1> initializations of BMRegs so that all ancillas
        # end at |0>
        builder.x(bm.sigma[0][0])
        builder.x(bm.tau[0][0])

    builder.free(sigma0_keep)
    builder.free(gcd_keep)
    for s in bm.stk:
        builder.free(s)
    builder.free(bm.d)
    for w in bm.tau:
        builder.free(w)
    for w in bm.sigma:
        builder.free(w)
    return builder.finish_circuit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', help='output .kmb path')
    parser.add_argument('--m', type=int, default=4095)
    parser.add_argument('--n', type=int, default=70)
    parser.add_argument('--degree', type=int, default=12)
    args = parser.parse_args()
    circuit = build_circuit(args.m, args.n, args.degree)
    circuit.to_file(args.output, format='kmb')
    st = circuit.operation_statistics()
    print(f'Wrote {args.output}: {st.num_toffoli_like:,} Toffolis, '
          f'{circuit.num_qubits} qubits, {len(circuit):,} ops')


if __name__ == '__main__':
    main()
