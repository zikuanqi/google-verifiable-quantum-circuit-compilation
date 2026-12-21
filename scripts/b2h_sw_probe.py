import sys
import numpy as np
import kickmix as km

sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")

b = km.CircuitBuilder()
a = b.create_quantum_register(5, name='a')
c = b.create_quantum_register(5, name='c')
t = b.create_quantum_register(1, name='t')
b.flip_if_greater_than(c, a, target=t[0], or_equal=False)
circ = b.finish_circuit()
for av, cv in [(3, 4), (4, 3), (4, 4), (5, 5), (2, 4)]:
    sim = km.Simulator(batch_size=1, debug_print=False, counting_operations=False, seed=1)
    sim.use_same_registers_as(circ)
    for reg, v in ((a, av), (c, cv)):
        bits = np.array([(v >> i) & 1 for i in range(5)], dtype=bool)[:, None]
        sim.write_across_shots(reg, bits)
    sim.do(circ)
    out = sim.read_across_shots(t)[:, 0]
    print(av, cv, '->', int(out[0]))

