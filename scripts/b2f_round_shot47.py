"""Find first BM round pair with random phase for the failing shot 47."""
import sys
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/verifiers/dqi")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import numpy as np
import kickmix as km
import verify_submission_dqi as V
import b2_build as B

M, N, DEG = 255, 22, 8
NSHOTS = 4096
SHOT = 47
spec = V.ProblemSpecDQI.benchmark_instance(m=M, n=N, degree=DEG, num_shots=NSHOTS)
tables = V.FieldTables(km.GF2Field(DEG))
rng = np.random.default_rng(12345)
weight_probs = V.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
weights = rng.choice(len(weight_probs), size=NSHOTS, p=weight_probs)
mbuc_all = rng.integers(0, (1 << DEG) - 1, size=(NSHOTS, M), endpoint=True, dtype=np.int64)
syn_all = np.zeros((NSHOTS, N), dtype=np.int64)
rows = np.arange(1, N + 1, dtype=np.int64)[:, None]
for shot in np.flatnonzero(weights):
    k = int(weights[shot])
    pos = rng.choice(spec.m, size=k, replace=False)
    vals = rng.integers(1, (1 << DEG) - 1, size=k, endpoint=True, dtype=np.int64)
    exps = (tables.log[vals][None, :] + rows * pos[None, :]) % tables.order
    syn_all[shot] = np.bitwise_xor.reduce(tables.antilog[exps], axis=1)
syn = syn_all[SHOT:SHOT + 1].tolist()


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
    return builder.finish_circuit()


def bits_of(v, w):
    return ((v[:, None] >> np.arange(w)) & 1 == 1).T


for R in range(1, N + 1):
    c = build(R)
    regs = c.register_data
    sarr = km.array([q for i in range(N) for q in regs[f'S{i}']])
    ph = []
    for seed in (1, 2, 3, 4):
        sim = km.Simulator(batch_size=1, debug_print=False, counting_operations=False, seed=seed)
        sim.use_same_registers_as(c)
        sim.write_across_shots(sarr, np.concatenate([bits_of(np.array([syn[0][i]]), DEG) for i in range(N)], axis=0))
        sim.do(c)
        ph.append(int(sim.read_shot_phase(0)))
    det = len(set(ph)) == 1
    print('R', R, 'phase', ph, 'deterministic', det, flush=True)
    if not det:
        break
