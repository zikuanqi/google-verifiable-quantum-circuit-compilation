"""Test whether the round-5 phase residual is dot(c_delta, w) for some w."""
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
regs = c.register_data
sarr = km.array([q for i in range(N) for q in regs[f'S{i}']])
SEEDS = list(range(1, 129))
P = []
CA = []
CD = []
CK = []
for seed in SEEDS:
    sim = km.Simulator(batch_size=1, debug_print=False, counting_operations=False, seed=seed)
    sim.use_same_registers_as(c)
    sim.write_across_shots(sarr, np.concatenate([bits_of(np.array([syn[0][i]]), DEG) for i in range(N)], axis=0))
    sim.do(c)
    P.append(int(sim.read_shot_phase(0)))
    for lst, arr in ((CA, bm.c_alpha[4]), (CD, bm.c_delta[4]), (CK, bm.c_keep[4])):
        b = sim.read_across_shots(arr)[:, 0].astype(np.uint8)
        lst.append(sum(int(b[i]) << i for i in range(DEG)))
P = np.array(P, dtype=np.uint8)
CA = np.array(CA, dtype=np.int64)
CD = np.array(CD, dtype=np.int64)
CK = np.array(CK, dtype=np.int64)


def dot(mask, val):
    return np.array([bin(int(m) & int(v)).count("1") & 1 for m, v in zip(mask, val)], dtype=np.uint8)


def gf2_consistent(cols, target):
    A = np.array(cols, dtype=np.uint8).T
    aug = np.concatenate([A, target[:, None]], axis=1).astype(np.uint8)
    m, n = A.shape
    row = 0
    piv = []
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
    if any(aug[r, n] for r in range(row, m)):
        return None
    sol = np.zeros(n, dtype=np.uint8)
    for r in range(row):
        sol[piv[r]] = aug[r, n]
    return sol


def dotconst(mask, w):
    return np.array([bin(int(m) & w).count("1") & 1 for m in mask], dtype=np.uint8)
res = P ^ dotconst(CA, 173) ^ dotconst(CK, 18)
print('residual sum', int(res.sum()))
for nm, mask in (('ca', CA), ('cd', CD), ('ck', CK)):
    cols = [(mask >> b) & 1 for b in range(DEG)]
    sol = gf2_consistent(cols, res)
    if sol is None:
        print(nm, 'no linear fit')
    else:
        w = sum(int(sol[b]) << b for b in range(DEG))
        print(nm, 'linear fit w =', w)
# also test residual against pairs (cd bits and ck bits)
cols = [(CD >> b) & 1 for b in range(DEG)] + [(CK >> b) & 1 for b in range(DEG)]
sol = gf2_consistent(cols, res)
print('cd+ck fit:', None if sol is None else [int(x) for x in sol])


