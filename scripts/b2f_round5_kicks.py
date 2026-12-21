"""Inspect round-5 measurement bits and phase for shot 47."""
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
src = open("/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts/b2f_round_shot47.py").read()
src = src.split("def build(R)")[0]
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


def to_int(bs):
    return sum(bs[i].astype(np.int64) << i for i in range(bs.shape[0]))


c, bm = build(5)
regs = c.register_data
sarr = km.array([q for i in range(N) for q in regs[f'S{i}']])
for seed in (1, 2, 3, 4, 5):
    sim = km.Simulator(batch_size=1, debug_print=False, counting_operations=False, seed=seed)
    sim.use_same_registers_as(c)
    sim.write_across_shots(sarr, np.concatenate([bits_of(np.array([syn[0][i]]), DEG) for i in range(N)], axis=0))
    sim.do(c)
    ca = int(to_int(sim.read_across_shots(bm.c_alpha[4]))[0])
    cd = int(to_int(sim.read_across_shots(bm.c_delta[4]))[0])
    ck = int(to_int(sim.read_across_shots(bm.c_keep[4]))[0])
    cr = int(to_int(sim.read_across_shots(bm.c_rep[4]))[0])
    ph = int(sim.read_shot_phase(0))
    ka = bin(ca & 173).count("1") & 1
    kd = bin(cd & 0).count("1") & 1
    kk = bin(ck & 18).count("1") & 1
    print(f'seed{seed} phase {ph} ca {ca} cd {cd} ck {ck} cr {cr} kicks a{ka} d{kd} k{kk} sum{ka^kd^kk}')
