"""Staged restoration test for the small DQI circuit (levels 1,2,3)."""
import sys, time
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import numpy as np
import kickmix as km
import b2_build as B
from b2f_debug_small import sample, bits_of, M, N, DEG


def check(circuit, samples):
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
    out = sim.read_across_shots(sarr)
    diff = out ^ bits_of(syn, DEG)
    synbad = int(diff.any(axis=0).sum())
    allq = km.array([km.q(k) for k in range(circuit.num_qubits)])
    allbits = sim.read_across_shots(allq)
    sset = set(sarr)
    nzq = [q for q in range(circuit.num_qubits)
           if allbits[q].any() and km.q(q) not in sset]
    ph = np.array([sim.read_shot_phase(i) for i in range(batch)])
    exp = np.array([s[2] for s in samples], dtype=bool)
    print(f'  sim {time.time()-t0:.1f}s synbad {synbad}/{batch} junk_qubits {len(nzq)} '
          f'phasebad {int((ph != exp).sum())}/{batch}')
    if nzq:
        print('   first junk:', nzq[:20], '... last:', nzq[-10:])
    return synbad, len(nzq), int((ph != exp).sum())


if __name__ == '__main__':
    rng = np.random.default_rng(5)
    ks = [0, 1, 2, 5, 11, 3, 0, 1]
    samples = [sample(rng, k=int(x)) for x in ks]
    for level in (0, 1, 2, 3):
        t0 = time.time()
        c = B.build_circuit(M, N, DEG, level)
        st = c.operation_statistics()
        print(f'level {level}: build {time.time()-t0:.1f}s ops {len(c)} toff '
              f'{st.num_toffoli_like} qubits {c.num_qubits}')
        check(c, samples)

