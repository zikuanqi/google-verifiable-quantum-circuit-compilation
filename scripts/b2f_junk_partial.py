import sys
import numpy as np
import kickmix as km

sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
from b2f_debug_small import sample, bits_of, M, N, DEG

src = open("/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts/b2f_r1_partial.py").read().split("def main()")[0]
ns = {}
exec(src, ns)
build = ns["build"]

rng = np.random.default_rng(5)
samples = [sample(rng, k=int(x)) for x in [1, 2, 5, 11]]
syn = np.array([s[0] for s in samples])
mbu = np.array([s[1] for s in samples])
for upto in (14, 7, 18, 19, 20):
    c, bm = build(upto)
    regs = c.register_data
    sarr = km.array([q for i in range(N) for q in regs[f'S{i}']])
    earr = km.array([q for j in range(M) for q in regs[f'E{j}']])
    sim = km.Simulator(batch_size=4, debug_print=False,
                       counting_operations=False, seed=17)
    sim.use_same_registers_as(c)
    sim.write_across_shots(sarr, bits_of(syn, DEG))
    sim.write_across_shots(earr, bits_of(mbu, DEG))
    sim.do(c)
    allbits = sim.read_across_shots(km.array([km.q(k) for k in range(c.num_qubits)]))
    state = set(sarr)
    for w in bm.sigma + bm.tau + bm.stk:
        state.update(w)
    state.update(bm.d)
    junk = [q for q in range(c.num_qubits)
            if km.q(q) not in state and allbits[q].any()]
    print('upto', upto, 'nq', c.num_qubits, 'junk count', len(junk), 'ids', junk[:40])
