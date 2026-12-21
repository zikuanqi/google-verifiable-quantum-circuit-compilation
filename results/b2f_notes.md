# B2 (DQI) completion notes (b2-finish)

## What was added to `src/b2_build.py`

`eea_scan_stage(...)` plus helpers implement the stages that were the placeholder:

* EEA on working copies of (E,O); degree+1 encoded in `dw=(T+W0).bit_length()` bits;
  initial left-align shift `W0-e`; fixed-schedule 35 (T=L) iterations:
  q = top/top via `init_gf2_div_with_scaffold`, q parked in the zeroed syndrome
  word S[L+it], `r0 ^= q*r1`, rotate r0, fire cone (comparison `c+e1>e0`,
  `e1!=0`, `r0top!=0 or e1==1`) into a history qubit `f[it]`, fire updates
  (`cswap(e0,e1)`, `e1 -= c`, `cswap(c,hc[it])`), all mirrored in reverse.
* gcd keeper: after elimination `gcd_keep ^= XOR_w r0[w]` (r0 is the rotated
  constant gcd); uncomputed just before un-elimination.
* continued-fraction reconstruction: 4 cyclic buffers of W=W0+1 words,
  init `s0[W0-e0i]=1`, `t1[W0-e1i]=1`, T iterations
  `s0 ^= q*s1; t0 ^= q*t1; rotl s0,t0; if f: swap`.
* data-dependent shift `(W0 - e0 + c) mod W` (quantum rotations of s0/t0),
  normalization of A,B by `inv(gcd)` (in-place, with `gcd` used as cleaner).
* Chien scan for all m positions: linear map for sigma(beta)=e^2+beta o^2
  (squared-bit/Frobenius coefficients), root flag `flip_if_equal`, linear maps
  for omega(beta) and psi(beta)=(B^2+beta A^2), root-gated omega via 12 CCX,
  `builder.gf2_phase_by_product(oroot, psi, mask=E[j])`; all temps uncomputed
  by applying the same linear maps again.
* exact mirrors: unnormalize -> unrotate -> undo shift -> unreconstruct ->
  undo gcd copy -> un-eliminate -> un-align -> clear degree regs -> free.

Debug-only optional args `level` (default 3) and `stop_after` (default None)
were added to `build_circuit` / `eea_scan_stage`; default behaviour is the
full circuit.

## Pre-existing bugs fixed on the way (they blocked the EEA work)

* `_sqrt_mat` was transposed (sqrt(1) was 3 instead of 1 in GF(2^12)).
* `_linear_map_inplace` left junk unless M^2=I; now it clears the scratch
  with the inverse matrix.
* `normalize_sigma` called `del_gf2_inverse_with_scaffold` with the already
  normalized sigma[0] instead of `sigma0_keep`.
* BM reverse: del of alpha_a used the post-MADD sigma[0]; now uses s0_keep.
* MBU phase corrections: HMR is never phase-free.  Added/corrected:
  - c_alpha correction (alpha_a on nrep / alpha_b on rep),
  - c_delta split: rep-gated at step 11 (delta_t==delta), nrep-gated after
    step 14 (delta on nrep/non-pushed, 0 on pushed),
  - c_keep: HMR deferred to the end-of-round block where sigma[0]
    (nrep) / inv(delta2) (rep, scaled identity) reconstruct sigma0_post,
  - removed hmr(rep): rep is cleared by recomputing
    rep2 = (delta2 != 0) and (d[7]==0) from the restored state and
    `cx(rep2, rep)`.
  - missing cleanup: sigma0_keep (clear via cx from sigma[0] after
    unnormalize), the two |1> init bits of BMRegs (x at the very end),
    dirty dn2 (kept in `bm.dn2_keep[r-1]` until the reverse round clears it
    with rep2), dirty nz on zero-discrepancy rounds
    (`flip_if_equal(delta_t,0,nz); x(nz)`).
* initial alignment of E/O was missing (model aligns at word W0-1 before the
  schedule).  Implemented with a quantum left_rotate by `W0-e`.

## Validation

Small (m=255, n=22, degree=8):
* stage tests (8 hand shots): level0/1/2 junk=0, syndromes restored;
  level3 phase exact in 8/8.
* official verifier, 4096 shots: empirical 0.0337 (9 value + 129 phase),
  eps_plus 0.0841 -> FAIL at this size.  Residual failures are high-weight
  shots (>=4 errors), all `model_ok` in b2f_model_small.

Full (m=4095, n=70, degree=12) `results/b2_dqi.kmb`:
* official verifier 1024 shots: 1 value + 6 phase, eps_plus 0.1052 (FAIL,
  small-sample CI only);
* official verifier 4096 shots: **PASS**, score 237,229,236,007,279.38,
  1 value + 32 phase errors, empirical .008057, eps_plus .04179;
* official verifier 102400 shots: **PASS**, score 68,143,066,625,392.75,
  11 value + 772 phase errors, empirical .007646, eps_plus .011773,
  repetition factor 2.08357;
* circuit stats: num_toffoli_like 2,019,753; num_qubits 4024;
  num_bits 51743; num_ops 83,741,139; reaction_depth 62512;
  sha256 fd0927430f6ff88c7248af2ae8b8f5081d663288ee077b50f1eafa5f2726252b.

## Remaining issue (not blocking)

Residual ~0.76% full-scale failure, all phase errors.  It is a residual
seed-dependent phase in BM rounds on push branches (d<0 with delta!=0):
for small shot 47 the first non-deterministic round is round 5 (pattern
R,R,z,R,Pn); the state after the forward round equals the model, and the
phase is not a linear function of the recorded c_alpha/c_delta/c_keep bits
alone, so one of the MBU phase fixups for the pushed branch (possibly in a
library `del_gf2_*` scaffold with special inputs, e.g. tau[0]==0 ->
alpha_b==0) is still not exactly cancelled.  Not root-caused; the official
verifier passes with margin at 102400 shots (eps_plus .0118 << 1/16).

## Optimization round (same session, v2)

### Residual phase bug root cause (fixed)
In bm_round_fwd step 18 the nz cleanup `flip_if_equal(delta_t,0,nz); x(nz)`
was wrong on push rounds with delta!=0 ("Pn"): the push moved delta into
the stack, leaving delta_t==0, so nz ended as 1 and was freed dirty.
(Dirty freed qubits are later picked up by allocator (e.g. iadd workspace)
whose reset on |1> randomises the phase.)  Final fix: MBU-erase nz and dn2
by HMR (c_nz, c_dn2 classical bits) and cancel the kick in the reverse
final block with Z(rep2)/Z(nz2), conditionally on those bits.
(An earlier attempt kept them as 70+70 qubits; with MBU both are gone.)
After this, 4096-shot full verifier: 0 value / 0 phase errors.

### Q reductions (4024 -> 3122)
* 420: topcopy (T*degree qubits) removed.  q is now computed with
  init_gf2_inverse_with_scaffold(r1[top]) + init_gf2_mul(r0[top],invtop)
  and erased by HMR with a classically-conditioned Z fixup on the parked q
  (park==q), then del_gf2_inverse_with_scaffold(r1[top],...).
* 210: (was kept as nz_keep/dn2_keep 140 + ...) MBU bits c_nz/c_dn2.
* 384: buffer words reused: after elimination rotate r0 right by
  (W0-e0+c) mod W0 so gcd sits at word 0; r0[1:] (W0-1 words) are the first
  W0-1 words of s1, all of r1 is the first W0 words of t1; only the extra
  buffer words are allocated (s1: +2, t1: +1).  All undone after
  unreconstruct (gcd clear from r0[0], left_rotate back, undo shift arith).

Remaining peak (allocated, stage max): root 1774, forward_bm 1815,
normalize 1846, eea_degrees 2271, eea_eliminate 2565, eea_reconstruct 2994,
chien_scan 3110 (circuit num_qubits 3122).
Extras over pre-EEA base 1786: r0/r1 copies 432, new buffer words 492,
hc 210, f 35, e/e0i/e1i 24, c 6, sh0/sh1 12, tmp0/flags ~8, invg+scaffold
~50, scan temps 49.

### T reductions (2,019,753 -> 1,688,763)
* 331,590: merged MADD.  forward: cswap(rep,alpha_t,alpha_inv) once (12 T),
  then one uncontrolled ixor_gf2_mul per word (63 T instead of two
  controlled ones at 75 each), cswap back.  Same for reverse
  (cswap(rep,alpha_a,binv), single multiply, cswap back).
* Level breakdown of the v2 circuit (measured by building with levels):
  level0 (BM/normalize/product/sqrt + mirrors) 1,143,002 T / 1944 q;
  +eliminate 1,278,824; +reconstruct 1,492,203; +scan 1,688,763 T / 3122 q.
  (EEA additions: elim 135.8k, recon 213.4k, scan 196.6k.)

### v2 official verifier results (results/b2_dqi.kmb, sha256 18e4cd74...)
* 4096 shots: PASS, score 49,129,934,861,898.99 (small-shot R=2.985),
  0 value / 0 phase errors, empirical 0, effective 0.021428.
* 102400 shots: PASS, score 20,575,586,550,520.43, 18 value / 0 phase
  errors, empirical 0.00017578, effective 0.00138216, repetition 1.25002.
* stats: toffoli 1,688,763, qubits 3122, num_bits 52303, num_ops 79,170,660,
  reaction_depth 62510.
* Baseline comparison: 24,439,463,583,672.93 -> 20,575,586,550,520.43
  (=0.842x baseline, 1.19x better).  Remaining 18 value errors are the
  rare dE<dO samples (same declared-failure class as before).

## Optimization round 2 (v3): dE<dO role-swap fix, 0 errors at 102400 shots

### Root cause of the 18 value errors
All were samples with deg(E) < deg(O) (bias e0 < e1).  The reference model
swaps the two working copies in that case; our circuit did not, so the
extended-Euclid reconstruction produced wrong/short Bezout data and some
ancillas were left non-zero (after the swap attempt: syndrome restored but
7-8 junk qubits remained; that was the still-dirty `sw` flag being freed
without being cleared -> clear it by re-applying flip_if_greater_than(e1,e0)
after the reverse swaps).

### Circuit change (small, ~1.4k T, +1 qubit)
* after `_deg_plus_one` and the e0i/e1i copies:
  `sw = flip_if_greater_than(e1, e0)` (e1>e0 <=> dE<dO)
  if sw: cswap(r0[w],r1[w]) for all w, cswap(e0,e1), cswap(e0i,e1i)
  (the alignment shifts sh0/sh1 are then computed from the swapped degrees)
* after the reconstruction loop (before shift/normalize):
  if sw: cswap(s0[i],t0[i]) and cswap(s1[i],t1[i]) for all i (exchange the
  roles A<->B: after the swap s0 is the coefficient of O = B, t0 that of
  E = A).
* after the un-normalize/un-shift block (before unreconstruct): same
  s0<->t0, s1<->t1 swaps again.
* after un-align (in eea_uneliminate): undo e0/e1, e0i/e1i, r0/r1 swaps,
  re-apply flip_if_greater_than(e1,e0,target=sw) to reset sw to 0, free sw.
* Model check (`scripts/b2h_deswap_model_check.py`): all 5 sampled
  dE<dO shots give expected phase after exchanging (A,B).
* `scripts/b2h_shot7_diag.py`: the 5 error shots now have 0 syndrome diff,
  0 junk qubits and correct phase.
* `scripts/b2f_check_shots.py` (small m=255,n=22,deg=8, 4096 shots):
  value errors 0, phase errors 0 (was 5 / 0).

### v3 official verifier results (results/b2_dqi.kmb, sha256 1a2262bf...)
* 4096 shots: PASS, score 49,201,586,319,236.06, 0 value / 0 phase errors,
  empirical 0, effective 0.021428 (R 2.9848).
* 102400 shots: PASS, score 19,636,955,154,112.375, 0 value / 0 phase
  errors, empirical 0, effective 0.00086606, repetition 1.191260.
* stats: toffoli 1,690,143, qubits 3123, num_bits 52303, num_ops 79,172,208,
  reaction_depth 62533.
* Baseline 24,439,463,583,672.93 -> 19,636,955,154,112.375 (0.803x baseline,
  1.244x improvement).
