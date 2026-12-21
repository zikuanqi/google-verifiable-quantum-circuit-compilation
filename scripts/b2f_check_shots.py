"""Instrumented mini-verifier: find which DQI shots fail for the small circuit."""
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
BATCH = 256

spec = V.ProblemSpecDQI.benchmark_instance(m=M, n=N, degree=DEG, num_shots=NSHOTS)
tables = V.FieldTables(km.GF2Field(DEG))
rng = np.random.default_rng(12345)
weight_probs = V.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
weights = rng.choice(len(weight_probs), size=NSHOTS, p=weight_probs)
mbuc = rng.integers(0, (1 << DEG) - 1, size=(NSHOTS, M), endpoint=True, dtype=np.int64)
syndromes = np.zeros((NSHOTS, N), dtype=np.int64)
phases = np.zeros(NSHOTS, dtype=bool)
errlist = []
rows = np.arange(1, N + 1, dtype=np.int64)[:, None]
for shot in np.flatnonzero(weights):
    k = int(weights[shot])
    pos = rng.choice(spec.m, size=k, replace=False)
    vals = rng.integers(1, (1 << DEG) - 1, size=k, endpoint=True, dtype=np.int64)
    exps = (tables.log[vals][None, :] + rows * pos[None, :]) % tables.order
    syndromes[shot] = np.bitwise_xor.reduce(tables.antilog[exps], axis=1)
    phases[shot] = sum(int(x).bit_count() for x in vals & mbuc[shot, pos]) & 1 == 1
    errlist.append(dict(zip(pos.tolist(), vals.tolist())))

c = B.build_circuit(M, N, DEG, 3)
syndrome_qubits, mbuc_bits, ancilla_qubits = V.validate_registers(c, spec)
sarr = km.array(syndrome_qubits)
earr = km.array(mbuc_bits)

bad_value = []
bad_phase = []
for start in range(0, NSHOTS, BATCH):
    sim = km.Simulator(batch_size=BATCH, debug_print=False, counting_operations=False, seed=start)
    sim.use_same_registers_as(c)
    syn = syndromes[start:start + BATCH]
    sim.write_across_shots(sarr, V.to_bits(syn, DEG))
    sim.write_across_shots(earr, V.to_bits(mbuc[start:start + BATCH], DEG))
    sim.do(c)
    ph = sim.read_phase_flipped_across_shots()
    reg_diff = sim.read_across_shots(sarr) ^ V.to_bits(syn, DEG)
    junk = sim.read_across_shots(ancilla_qubits)
    val_err = reg_diff.any(axis=0) | junk.any(axis=0)
    ph_err = (ph ^ phases[start:start + BATCH]) & ~val_err
    for i in np.flatnonzero(val_err):
        bad_value.append(start + int(i))
    for i in np.flatnonzero(ph_err):
        bad_phase.append(start + int(i))
print('value errors', len(bad_value), 'phase errors', len(bad_phase))

print('first bad_phase', bad_phase[:20])
print('first bad_value', bad_value[:20])

from collections import Counter
gf = MS.SmallGF(DEG)
cnt = Counter()
for idx in bad_phase[:200]:
    ms = dict(syndromes=syndromes[idx].tolist(), mbuc=mbuc[idx].tolist(), phase=bool(phases[idx]), errors=errlist[idx])
    r = MS.run_one(ms, gf, N, M)
    sigma, syn2, E, O, s0v, dd = MS.prep_after_bm(ms, gf, N)
    d0, d1 = MS._poly_deg(E), MS._poly_deg(O)
    _, _, _, stk = MS.bm_fwd(ms, gf, N)
    cnt[('model_ok' if (r['phase_ok'] and r['bezout_ok'] and r['eea_ok']) else 'model_bad',
         'dE<dO' if d0 < d1 else 'dE>=dO', int(weights[idx]), 'depth>2' if len(stk) > 2 else 'depth<=2')] += 1
print('phase-failure classes:')
for k, v in cnt.most_common():
    print('  ', k, v)
cnt2 = Counter()
for idx in bad_value[:200]:
    ms = dict(syndromes=syndromes[idx].tolist(), mbuc=mbuc[idx].tolist(), phase=bool(phases[idx]), errors=errlist[idx])
    sigma, syn2, E, O, s0v, dd = MS.prep_after_bm(ms, gf, N)
    d0, d1 = MS._poly_deg(E), MS._poly_deg(O)
    cnt2[('dE<dO' if d0 < d1 else 'dE>=dO', int(weights[idx]))] += 1
print('value-failure classes:', cnt2.most_common(20))


