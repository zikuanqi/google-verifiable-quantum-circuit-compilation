"""Isolate which baseline stage introduces phase flips (small instance)."""
import sys
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import numpy as np
import kickmix as km
import b2_build as B
from b2f_debug_small import sample, bits_of, M, N, DEG


def build(kind):
    gf = km.GF2Field(DEG)
    builder = km.CircuitBuilder()
    syndromes = [builder.create_quantum_register(DEG, name=f'S{i}') for i in range(N)]
    error_mbuc = [builder.create_classical_register(DEG, name=f'E{j}') for j in range(M)]
    bm = B.BMRegs(builder, N, DEG)
    sigma0_keep = builder.alloc_qubits(DEG)
    gcd_keep = builder.alloc_qubits(DEG)
    L = N // 2
    K_r = [min(r, L) for r in range(1, N + 1)]
    for r in range(1, N + 1):
        B.bm_round_fwd(builder, bm, gf, syndromes, r, K_r[r - 1])
    if kind == 'bm':
        for r in range(N, 0, -1):
            B.bm_round_rev(builder, bm, gf, syndromes, r, K_r[r - 1])
        return builder.finish_circuit()
    B.normalize_sigma(builder, bm.sigma, sigma0_keep, gf)
    if kind == 'norm':
        B.unnormalize_sigma(builder, bm.sigma, sigma0_keep, gf)
        for r in range(N, 0, -1):
            B.bm_round_rev(builder, bm, gf, syndromes, r, K_r[r - 1])
        return builder.finish_circuit()
    B.omega_product(builder, syndromes, bm.sigma, L, gf, reverse=False)
    if kind == 'prod':
        B.omega_product(builder, syndromes, bm.sigma, L, gf, reverse=True)
        B.unnormalize_sigma(builder, bm.sigma, sigma0_keep, gf)
        for r in range(N, 0, -1):
            B.bm_round_rev(builder, bm, gf, syndromes, r, K_r[r - 1])
        return builder.finish_circuit()
    B.sqrt_transform(builder, bm.sigma, gf, reverse=False)
    B.sqrt_transform(builder, bm.sigma, gf, reverse=True)
    B.omega_product(builder, syndromes, bm.sigma, L, gf, reverse=True)
    B.unnormalize_sigma(builder, bm.sigma, sigma0_keep, gf)
    for r in range(N, 0, -1):
        B.bm_round_rev(builder, bm, gf, syndromes, r, K_r[r - 1])
    return builder.finish_circuit()


def main():
    rng = np.random.default_rng(5)
    ks = [0, 1, 2, 5, 11, 3, 0, 1]
    samples = [sample(rng, k=int(x)) for x in ks]
    for kind in ('bm', 'norm', 'prod', 'sqrt'):
        c = build(kind)
        sim = km.Simulator(batch_size=8, debug_print=False,
                           counting_operations=False, seed=17)
        sim.use_same_registers_as(c)
        syn = np.array([s[0] for s in samples])
        mbu = np.array([s[1] for s in samples])
        regs = c.register_data
        sarr = km.array([q for i in range(N) for q in regs[f'S{i}']])
        earr = km.array([q for j in range(M) for q in regs[f'E{j}']])
        sim.write_across_shots(sarr, bits_of(syn, DEG))
        sim.write_across_shots(earr, bits_of(mbu, DEG))
        sim.do(c)
        ph = [bool(sim.read_shot_phase(i)) for i in range(8)]
        out = sim.read_across_shots(sarr)
        synbad = int((out ^ bits_of(syn, DEG)).any(axis=0).sum())
        print(f'{kind}: synbad {synbad} phases {[int(x) for x in ph]}')


main()
