"""Detailed stage-by-stage diagnosis of one failing DQI shot (small instance)."""
import sys
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/verifiers/dqi")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import numpy as np
import kickmix as km
import verify_submission_dqi as V
import b2_build as B
import b2f_model_small as MS

M, N, DEG = 255, 22, 8
NSHOTS = 4096
SHOT = int(sys.argv[1]) if len(sys.argv) > 1 else 47
spec = V.ProblemSpecDQI.benchmark_instance(m=M, n=N, degree=DEG, num_shots=NSHOTS)
tables = V.FieldTables(km.GF2Field(DEG))
rng = np.random.default_rng(12345)
weight_probs = V.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
weights = rng.choice(len(weight_probs), size=NSHOTS, p=weight_probs)
mbuc_all = rng.integers(0, (1 << DEG) - 1, size=(NSHOTS, M), endpoint=True, dtype=np.int64)
syn_all = np.zeros((NSHOTS, N), dtype=np.int64)
phase_all = np.zeros(NSHOTS, dtype=bool)
err = None
rows = np.arange(1, N + 1, dtype=np.int64)[:, None]
for shot in np.flatnonzero(weights):
    k = int(weights[shot])
    pos = rng.choice(spec.m, size=k, replace=False)
    vals = rng.integers(1, (1 << DEG) - 1, size=k, endpoint=True, dtype=np.int64)
    exps = (tables.log[vals][None, :] + rows * pos[None, :]) % tables.order
    syn_all[shot] = np.bitwise_xor.reduce(tables.antilog[exps], axis=1)
    phase_all[shot] = sum(int(x).bit_count() for x in vals & mbuc_all[shot, pos]) & 1 == 1
    if shot == SHOT:
        err = dict(zip(pos.tolist(), vals.tolist()))

ms = dict(syndromes=syn_all[SHOT].tolist(), mbuc=mbuc_all[SHOT].tolist(),
          phase=bool(phase_all[SHOT]), errors=err)
print('shot', SHOT, 'weight', int(weights[SHOT]), 'expected phase', phase_all[SHOT])
gf = MS.SmallGF(DEG)
r = MS.run_one(ms, gf, N, M)
print('model:', {k: r[k] for k in ('phase_ok', 'bezout_ok', 'eea_ok', 'tail_ok', 'fail_stack', 'fail_cutoff')})
L = N // 2
W0 = L // 2 + 1
W = W0 + 1
sigm, syn2, E, O, s0v, dd = MS.prep_after_bm(ms, gf, N)
d0, d1 = MS._poly_deg(E), MS._poly_deg(O)
r0 = MS._align(E, W0); r1 = MS._align(O, W0)
r0f, r1f, qs, fires, d0f, d1f, a_f = MS.eea_eliminate(r0, r1, d0, d1, gf, W0, L)
s0f, s1f, t0f, t1f, a_s = MS.eea_reconstruct(qs, fires, d0, d1, gf, W0, L, W)
print('d0,d1', d0, d1, 'final', d0f, d1f, 'fires', sum(fires), 'a_f', a_f, 'a_s', a_s, 'a_s%W', a_s % W)
c_gcd = r0f[a_f % W0]
print('c_gcd', c_gcd)

# circuit at level 3 single-shot simulation
c = B.build_circuit(M, N, DEG, 3)
regs = c.register_data
sarr = km.array([q for i in range(N) for q in regs[f'S{i}']])
earr = km.array([q for j in range(M) for q in regs[f'E{j}']])
sim = km.Simulator(batch_size=1, debug_print=False, counting_operations=False, seed=17)
sim.use_same_registers_as(c)
sim.write_across_shots(sarr, V.to_bits(syn_all[SHOT:SHOT + 1], DEG))
sim.write_across_shots(earr, V.to_bits(mbuc_all[SHOT:SHOT + 1], DEG))
sim.do(c)
print('circuit phase', int(sim.read_shot_phase(0)))
out = sim.read_across_shots(sarr)
print('syn restored', bool((out == V.to_bits(syn_all[SHOT:SHOT + 1], DEG)).all()))
anc = km.array([km.q(k) for k in range(c.num_qubits)
                if km.q(k) not in set(sarr)])
print('junk any', bool(sim.read_across_shots(anc).any()))
