"""Debug the small DQI circuit: simulate random valid samples, find junk qubits."""
import sys, time
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
import numpy as np
import kickmix as km
import b2_build as B

M, N, DEG = 255, 22, 8
gf = km.GF2Field(DEG)
prim = gf.primitive_element
order = (1 << DEG) - 1


def sample(rng, k=None):
    if k is None:
        k = int(rng.integers(0, N // 2 + 1))
    pos = rng.choice(M, size=k, replace=False)
    vals = rng.integers(1, 1 << DEG, size=k, endpoint=False, dtype=np.int64)
    syn = [0] * N
    for p, v in zip(pos, vals):
        lv = 0
        # discrete log via brute force pow table
        if v:
            x = 1
            for e in range(order):
                if x == v:
                    lv = e
                    break
                x = gf.mul(x, prim)
        for i in range(1, N + 1):
            syn[i - 1] ^= int(gf.pow(prim, (lv + i * int(p)) % order))
    mbuc = rng.integers(0, 1 << DEG, size=M, dtype=np.int64)
    phase = 0
    for p, v in zip(pos, vals):
        phase ^= (int(v) & int(mbuc[int(p)])).bit_count() & 1
    return syn, mbuc, phase


def bits_of(vals, width):
    v = np.asarray(vals, dtype=np.int64)
    return ((v[:, :, None] >> np.arange(width)) & 1 == 1).transpose(1, 2, 0).reshape(-1, len(v))


def run(circuit, samples, label=''):
    batch = len(samples)
    sim = km.Simulator(batch_size=batch, debug_print=False,
                       counting_operations=False, seed=17)
    sim.use_same_registers_as(circuit)
    syn = np.array([s[0] for s in samples], dtype=np.int64)
    mbu = np.array([s[1] for s in samples], dtype=np.int64)
    regs = circuit.register_data
    sarr = km.array([q for i in range(N) for q in regs[f'S{i}']])
    earr = km.array([q for j in range(M) for q in regs[f'E{j}']])
    sim.write_across_shots(sarr, bits_of(syn, DEG))
    sim.write_across_shots(earr, bits_of(mbu, DEG))
    t0 = time.time()
    sim.do(circuit)
    print(f'{label} sim done in {time.time()-t0:.1f}s')
    out = sim.read_across_shots(sarr)
    diff = out ^ bits_of(syn, DEG)
    print('syndrome mismatches per shot:', diff.any(axis=0).sum(), '/', batch)
    allq = km.array([km.q(k) for k in range(circuit.num_qubits)])
    allbits = sim.read_across_shots(allq)
    junk = allbits.any(axis=0)
    syncopy = np.zeros(circuit.num_qubits, dtype=bool)
    for q in sarr:
        pass
    print('total qubits', circuit.num_qubits, 'shots with any nonzero qubit:', junk.sum())
    # which qubits nonzero (ignore syndrome qubits)
    sset = set(sarr)
    nz = np.array([allbits[q].any() for q in range(circuit.num_qubits)])
    nzq = [(q, int(allbits[q].sum())) for q in range(circuit.num_qubits)
           if nz[q] and km.q(q) not in sset]
    print('nonzero non-syndrome qubits:', len(nzq), nzq[:60])
    ph = np.array([sim.read_shot_phase(i) for i in range(batch)])
    exp = np.array([s[2] for s in samples], dtype=bool)
    print('phase mismatches:', int((ph != exp).sum()), '/', batch)
    return nzq


if __name__ == '__main__':
    t0 = time.time()
    c = B.build_circuit(M, N, DEG)
    print('build', time.time() - t0, 'ops', len(c),
          'toff', c.operation_statistics().num_toffoli_like,
          'qubits', c.num_qubits)
    rng = np.random.default_rng(5)
    samples = [sample(rng, k=int(x)) for x in [0, 1, 2, 5, 11, 3, 0, 1]]
    run(c, samples, 'small')
