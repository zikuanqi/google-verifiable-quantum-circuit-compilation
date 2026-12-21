"""Isolated test: copying sigma-word arrays into alloc arrays should not touch S11."""
import sys
import numpy as np
import kickmix as km

sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
import b2_build as B

DEG = 8
N = 22
W0 = 6


def bits_of(v, w):
    return ((v[:, None] >> np.arange(w)) & 1 == 1).T


def test(with_copy):
    b = km.CircuitBuilder()
    synd = [b.create_quantum_register(DEG, name=f'S{i}') for i in range(N)]
    sigma = [b.alloc_qubits(DEG) for _ in range(12)]
    r0 = [b.alloc_qubits(DEG) for _ in range(W0)]
    r1 = [b.alloc_qubits(DEG) for _ in range(W0)]
    if with_copy:
        for w in range(W0):
            b.cx(sigma[w], r0[w])
            b.cx(sigma[W0 + w], r1[w])
    c = b.finish_circuit()
    BATCH = 4
    rng = np.random.default_rng(1)
    s11 = rng.integers(0, 256, BATCH)
    syn = rng.integers(0, 256, (BATCH, N))
    syn[:, 11] = 0
    sig = rng.integers(0, 256, (BATCH, 12))
    sim = km.Simulator(batch_size=BATCH, debug_print=False, counting_operations=False, seed=17)
    sim.use_same_registers_as(c)
    sarr = km.array([q for i in range(N) for q in synd[i]])
    sim.write_across_shots(sarr, bits_of(syn.reshape(-1, 1), DEG)[:, :] if False else
                           np.concatenate([bits_of(syn[:, i], DEG) for i in range(N)], axis=0))
    arrh = km.array([q for w in sigma for q in w])
    sim.write_across_shots(arrh, np.concatenate([bits_of(sig[:, i], DEG) for i in range(12)], axis=0))
    sim.do(c)
    out = sim.read_across_shots(synd[11])
    v = sum(out[k].astype(np.int64) << k for k in range(DEG))
    print('with_copy', with_copy, 'S11 after', v.tolist())


test(False)
test(True)
