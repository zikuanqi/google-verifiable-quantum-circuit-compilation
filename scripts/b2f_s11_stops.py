import sys
import numpy as np
import kickmix as km

sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import b2_build as B
from b2f_debug_small import sample, bits_of, M, N, DEG

rng = np.random.default_rng(5)
samples = [sample(rng, k=int(x)) for x in [0, 3, 5, 11, 2, 3, 0, 1]]
syn = np.array([s[0] for s in samples])
mbu = np.array([s[1] for s in samples])
for stop in ('pre', 'copy', 'deg0', 'deg'):
    c = B.build_circuit(M, N, DEG, 1, stop)
    regs = c.register_data
    sarr = km.array([q for i in range(N) for q in regs[f'S{i}']])
    earr = km.array([q for j in range(M) for q in regs[f'E{j}']])
    sim = km.Simulator(batch_size=8, debug_print=False, counting_operations=False, seed=17)
    sim.use_same_registers_as(c)
    sim.write_across_shots(sarr, bits_of(syn, DEG))
    sim.write_across_shots(earr, bits_of(mbu, DEG))
    sim.do(c)
    print(stop, [sum(int(sim.read_across_shots(regs['S11'])[k][si]) << k for k in range(DEG)) for si in range(8)])
