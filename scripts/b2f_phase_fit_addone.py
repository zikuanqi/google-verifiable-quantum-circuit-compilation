"""Which extra recorded bit (from any round) explains the round-5 phase residual?"""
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
SEEDS = list(range(1, 257))
P = []
ROWS = []
NAMES = []
for rr in range(5):
    for typ in ('c_alpha', 'c_delta', 'c_keep'):
        for bit in range(DEG):
            NAMES.append((rr, typ, bit))
for extra in range(2590, 2599):
    NAMES.append((9, 'internal', extra))
for seed in SEEDS:
    sim = km.Simulator(batch_size=1, debug_print=False, counting_operations=False, seed=seed)
    sim.use_same_registers_as(c)
    sim.write_across_shots(sarr, np.concatenate([bits_of(np.array([syn[0][i]]), DEG) for i in range(N)], axis=0))
    sim.do(c)
    P.append(int(sim.read_shot_phase(0)))
    row = []
    for rr in range(5):
        for arr in (bm.c_alpha[rr], bm.c_delta[rr], bm.c_keep[rr]):
            b = sim.read_across_shots(arr)[:, 0].astype(np.uint8)
            row.extend(b.tolist())
    for extra in range(2590, 2599):
        row.append(int(sim.read_across_shots(km.b(extra))[0]))
    ROWS.append(row)
P = np.array(P, dtype=np.uint8)
R = np.array(ROWS, dtype=np.uint8)


def consistent(cols):
    A = R[:, cols]
    aug = np.concatenate([A, P[:, None]], axis=1).astype(np.uint8)
    m, n = A.shape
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
        row += 1
    return not any(aug[r, n] for r in range(row, m)), row


cols=list(range(129))
print('all recorded + internal consistency', consistent(cols))
cols2=list(range(120))
print('recorded only consistency', consistent(cols2))
for j in range(120,129):
    print('internal bit', j, 'marginal test', consistent(cols2+[j]))




