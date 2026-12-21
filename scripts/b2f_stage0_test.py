"""Compare builder state with the generic model at intermediate stages (small)."""
import sys
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import numpy as np
import kickmix as km
import b2_build as B
import b2f_model_small as MS
from b2f_debug_small import sample, bits_of, M, N, DEG


def make(stage):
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
    if stage == 'bm':
        return builder.finish_circuit(), bm, gf
    B.normalize_sigma(builder, bm.sigma, sigma0_keep, gf)
    B.omega_product(builder, syndromes, bm.sigma, L, gf, reverse=False)
    B.sqrt_transform(builder, bm.sigma, gf, reverse=False)
    return builder.finish_circuit(), bm, gf


def to_vals(bits):
    # bits shape (width, batch) -> list of ints per shot
    w, b = bits.shape
    v = np.zeros(b, dtype=np.int64)
    for i in range(w):
        v |= bits[i].astype(np.int64) << i
    return v


def main():
    rng = np.random.default_rng(5)
    samples = [sample(rng, k=int(x)) for x in [0, 1, 2, 5]]
    msamples = [dict(syndromes=s[0], mbuc=s[1], phase=s[2]) for s in samples]
    gf = MS.SmallGF(DEG)
    for stage in ('bm', 'pre'):
        circuit, bm, gfb = make(stage)
        sim = km.Simulator(batch_size=len(samples), debug_print=False,
                           counting_operations=False, seed=17)
        sim.use_same_registers_as(circuit)
        syn = np.array([s[0] for s in samples], dtype=np.int64)
        mbu = np.array([s[1] for s in samples], dtype=np.int64)
        regs = circuit.register_data
        sarr = km.array([q for i in range(N) for q in regs[f'S{i}']])
        earr = km.array([q for j in range(M) for q in regs[f'E{j}']])
        sim.write_across_shots(sarr, bits_of(syn, DEG))
        sim.write_across_shots(earr, bits_of(mbu, DEG))
        sim.do(circuit)
        sigv = [to_vals(sim.read_across_shots(bm.sigma[w])) for w in range(len(bm.sigma))]
        tauv = [to_vals(sim.read_across_shots(bm.tau[w])) for w in range(len(bm.tau))]
        dv = to_vals(sim.read_across_shots(bm.d))
        synv = [to_vals(sim.read_across_shots(regs[f'S{i}'])) for i in range(N)]
        for si, (s, ms) in enumerate(zip(samples, msamples)):
            if stage == 'bm':
                msig, mtau, md, mstack = MS.bm_fwd(ms, gf, N)
                got_sig = [int(sigv[w][si]) for w in range(len(bm.sigma))]
                got_tau = [int(tauv[w][si]) for w in range(len(bm.tau))]
                got_d = int(dv[si]) - 256 if int(dv[si]) > 127 else int(dv[si])
                ok = (got_sig == msig and got_tau == mtau and got_d == md)
                print(f'stage bm shot{si} ok={ok}')
                if not ok:
                    print('  model sig', msig); print('  got   sig', got_sig)
                    print('  model tau', mtau); print('  got   tau', got_tau)
                    print('  d', md, got_d)
            else:
                msig, msyn, E, O, s0, d0 = MS.prep_after_bm(ms, gf, N)
                got_sig = [int(sigv[w][si]) for w in range(len(bm.sigma))]
                got_syn = [int(synv[i][si]) for i in range(N)]
                ok = (got_sig == E + O and got_syn == msyn)
                print(f'stage pre shot{si} ok={ok}')
                if not ok:
                    print('  model sig', msig); print('  got   sig', got_sig)
                    print('  model syn', msyn); print('  got   syn', got_syn)


main()




