"""Forward-round-only phase check: does phase == dot(c_alpha,alpha) ^ dot(c_delta,delta)."""
import sys
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import numpy as np
import kickmix as km
import b2_build as B
from b2f_debug_small import sample, bits_of, M, N, DEG


def build(R, do_rev=True):
    gf = km.GF2Field(DEG)
    builder = km.CircuitBuilder()
    syndromes = [builder.create_quantum_register(DEG, name=f'S{i}') for i in range(N)]
    error_mbuc = [builder.create_classical_register(DEG, name=f'E{j}') for j in range(M)]
    bm = B.BMRegs(builder, N, DEG)
    L = N // 2
    K_r = [min(r, L) for r in range(1, N + 1)]
    for r in range(1, R + 1):
        B.bm_round_fwd(builder, bm, gf, syndromes, r, K_r[r - 1])
    if do_rev:
        for r in range(R, 0, -1):
            B.bm_round_rev(builder, bm, gf, syndromes, r, K_r[r - 1])
    return builder.finish_circuit(), bm


def bits_to_int(bits2d):
    v = np.zeros(bits2d.shape[1], dtype=np.int64)
    for i in range(bits2d.shape[0]):
        v |= bits2d[i].astype(np.int64) << i
    return v


def main():
    rng = np.random.default_rng(5)
    samples = [sample(rng, k=int(x)) for x in [1, 2, 5, 11]]
    gf = km.GF2Field(DEG)
    for do_rev in (False, True):
        c, bm = build(1, do_rev)
        regs = c.register_data
        sarr = km.array([q for i in range(N) for q in regs[f'S{i}']])
        earr = km.array([q for j in range(M) for q in regs[f'E{j}']])
        syn = np.array([s[0] for s in samples])
        mbu = np.array([s[1] for s in samples])
        for seed in (17, 18):
            sim = km.Simulator(batch_size=4, debug_print=False,
                               counting_operations=False, seed=seed)
            sim.use_same_registers_as(c)
            sim.write_across_shots(sarr, bits_of(syn, DEG))
            sim.write_across_shots(earr, bits_of(mbu, DEG))
            sim.do(c)
            ph = [int(sim.read_shot_phase(i)) for i in range(4)]
            ca = bits_to_int(sim.read_across_shots(bm.c_alpha[0]))
            cd = bits_to_int(sim.read_across_shots(bm.c_delta[0]))
            ks = []
            for i in range(4):
                s0 = samples[i][0][0]
                ks.append((bin(int(ca[i]) & s0).count('1') ^
                           bin(int(cd[i]) & s0).count('1')) & 1)
            print(f'do_rev={do_rev} seed={seed} phase={ph} kicksAlphaDelta={ks}')


main()
