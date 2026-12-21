"""Diagnose a dE<dO value-error shot after the role-swap change."""
import sys
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/verifiers/dqi")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/verifiers")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import numpy as np
import kickmix as km
import verify_submission_dqi as V
import b2_build as B
import b2f_model_small as MS

M, N, DEG = 255, 22, 8
NSHOTS = 4096
spec = V.ProblemSpecDQI.benchmark_instance(m=M, n=N, degree=DEG, num_shots=NSHOTS)
tables = V.FieldTables(km.GF2Field(DEG))
rng = np.random.default_rng(12345)
w = V.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
weights = rng.choice(len(w), size=NSHOTS, p=w)
mbuc = rng.integers(0, (1 << DEG) - 1, size=(NSHOTS, M), endpoint=True, dtype=np.int64)
syndromes = np.zeros((NSHOTS, N), dtype=np.int64)
phases = np.zeros(NSHOTS, dtype=bool)
rows = np.arange(1, N + 1, dtype=np.int64)[:, None]
for shot in np.flatnonzero(weights):
    k = int(weights[shot])
    pos = rng.choice(spec.m, size=k, replace=False)
    vals = rng.integers(1, (1 << DEG) - 1, size=k, endpoint=True, dtype=np.int64)
    exps = (tables.log[vals][None, :] + rows * pos[None, :]) % tables.order
    syndromes[shot] = np.bitwise_xor.reduce(tables.antilog[exps], axis=1)
    phases[shot] = sum(int(x).bit_count() for x in vals & mbuc[shot, pos]) & 1 == 1

c = B.build_circuit(M, N, DEG, 3)
syndrome_qubits, mbuc_bits, ancilla_qubits = V.validate_registers(c, spec)
sarr = km.array(syndrome_qubits)
earr = km.array(mbuc_bits)
print('num ancilla', len(ancilla_qubits))



for shot in [7, 1650, 1855, 2055, 2456]:
    sim = km.Simulator(batch_size=1, debug_print=False, counting_operations=False, seed=1)
    sim.use_same_registers_as(c)
    sim.write_across_shots(sarr, V.to_bits(syndromes[shot:shot + 1], DEG))
    sim.write_across_shots(earr, V.to_bits(mbuc[shot:shot + 1], DEG))
    sim.do(c)
    sd = sim.read_across_shots(sarr).astype(np.uint8) ^ V.to_bits(syndromes[shot:shot + 1], DEG).astype(np.uint8)
    junk = sim.read_across_shots(ancilla_qubits).astype(np.uint8)
    print('shot', shot, 'syndrome diff bits', int(sd.sum()), 'junk bits', int(junk.sum()),
          'phase', int(sim.read_shot_phase(0)), 'want', int(phases[shot]))

