"""Fit the round-5 phase as a GF2-linear function of all classical measurement bits."""
import sys
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/verifiers/dqi")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import numpy as np
import kickmix as km
import b2_build as B

M, N, DEG = 255, 22, 8
src = open("/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts/b2f_round_shot47.py").read().split("def build(R)")[0]
ns = {}
exec(src, ns)
syn = ns["syn"]


def build(R):
    gf = km.GF2Field(DEG)
    builder = km.CircuitBuilder()
    syndromes = [builder.create_quantum_register(DEG, name=f'S{i}') for i in range(N)]
    error_mbuc = [builder.create_classical_register(DEG, name=f'E{j}') for j in range(M)]
    bm = B.BMRegs(builder, N, DEG)
    L = N // 2
    K_r = [min(r, L) for r in range(1, N + 1)]
    for r in range(1, R + 1):
        B.bm_round_fwd(builder, bm, gf, syndromes, r, K_r[r - 1])
    for r in range(R, 0, -1):
        B.bm_round_rev(builder, bm, gf, syndromes, r, K_r[r - 1])
    return builder.finish_circuit(), bm


def bits_of(v, w):
    return ((v[:, None] >> np.arange(w)) & 1 == 1).T


c, bm = build(5)
print('num_bits', c.num_bits)
regs = c.register_data
sarr = km.array([q for i in range(N) for q in regs[f'S{i}']])
SEEDS = list(range(1, 49))
P = []
BITS = []
for seed in SEEDS:
    sim = km.Simulator(batch_size=1, debug_print=False, counting_operations=False, seed=seed)
    sim.use_same_registers_as(c)
    sim.write_across_shots(sarr, np.concatenate([bits_of(np.array([syn[0][i]]), DEG) for i in range(N)], axis=0))
    sim.do(c)
    P.append(int(sim.read_shot_phase(0)))
    allb = km.array([km.b(i) for i in range(c.num_bits)])
    BITS.append(sim.read_across_shots(allb)[:, 0].astype(np.uint8))
P = np.array(P, dtype=np.uint8)
BITS = np.array(BITS, dtype=np.uint8).T   # num_bits x SEEDS
print('phase sum', int(P.sum()))

# single-bit matches
for i in range(c.num_bits):
    if (BITS[i] == P).all():
        print('single bit matches phase:', i)
# combined with our known c bits: find bit positions of bm.c_alpha[4] etc by value pattern? print some.
# Solve GF2 system for coefficient vector: P = BITS^T c
A = BITS.T.copy()
b = P.copy()
# Gaussian elimination to find a solution
m, n = A.shape
aug = np.concatenate([A, b[:, None]], axis=1).astype(np.uint8)
piv = []
row = 0
for col in range(n):
    sel = None
    for r in range(row, m):
        if aug[r, col]:
            sel = r
            break
    if sel is None:
        continue
    aug[[row, sel]] = aug[[sel, row]]
    for r in range(m):
        if r != row and aug[r, col]:
            aug[r] ^= aug[row]
    piv.append(col)
    row += 1
    if row == m:
        break
# check consistency
bad = False
for r in range(row, m):
    if aug[r, n]:
        bad = True
print('consistent linear?', not bad, 'rank', row)
if not bad:
    # pick free vars = 0 -> particular solution
    sol = np.zeros(n, dtype=np.uint8)
    for r in range(row):
        sol[piv[r]] = aug[r, n]
    idx = np.flatnonzero(sol)
    print('n sol bits', len(idx), idx.tolist()[:100])
    print('c_alpha[4] expected bits:')
    # bm.c_alpha[4] bit ids unknown here but we can get from bm object values? just print
