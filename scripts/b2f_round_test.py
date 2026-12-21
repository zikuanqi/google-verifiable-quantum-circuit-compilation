"""Find the first BM round pair whose forward+reverse leaves a random phase."""
import sys
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import numpy as np
import kickmix as km
import b2_build as B
from b2f_debug_small import sample, bits_of, M, N, DEG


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


def main():
    rng = np.random.default_rng(5)
    samples = [sample(rng, k=int(x)) for x in [1, 2, 5, 11]]
    for R in range(1, N + 1):
        c = build(R)
        regs = c.register_data
        sarr = km.array([q for i in range(N) for q in regs[f'S{i}']])
        earr = km.array([q for j in range(M) for q in regs[f'E{j}']])
        syn = np.array([s[0] for s in samples])
        mbu = np.array([s[1] for s in samples])
        outs = []
        ok = True
        for seed in (17, 18, 19):
            sim = km.Simulator(batch_size=4, debug_print=False,
                               counting_operations=False, seed=seed)
            sim.use_same_registers_as(c)
            sim.write_across_shots(sarr, bits_of(syn, DEG))
            sim.write_across_shots(earr, bits_of(mbu, DEG))
            sim.do(c)
            outs.append(tuple(int(sim.read_shot_phase(i)) for i in range(4)))
            out = sim.read_across_shots(sarr)
            if (out ^ bits_of(syn, DEG)).any():
                ok = False
        det = outs[0] == outs[1] == outs[2]
        print(f'R={R:2d} deterministic={det} phase={outs[0]} synok={ok}', flush=True)
        if not det:
            break


main()
