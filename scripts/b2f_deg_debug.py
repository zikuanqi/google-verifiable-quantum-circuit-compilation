import numpy as np
import kickmix as km

DEG = 8
W = 6
vals = np.array([[0, 0, 77, 0, 0, 0]], dtype=np.int64)

b = km.CircuitBuilder()
words = [b.create_quantum_register(DEG, name=f'w{i}') for i in range(W)]
nz = [b.alloc_qubits(1)[0] for _ in range(W)]
above = [b.alloc_qubits(1)[0] for _ in range(W - 1)]
ind = [b.alloc_qubits(1)[0] for _ in range(W)]
e = b.alloc_qubits(5)

for i in range(W):
    b.flip_if_equal(words[i], 0, target=nz[i])
    b.x(nz[i])
b.cx(nz[W - 1], above[W - 2])
for i in range(W - 3, -1, -1):
    a, bb, t = above[i + 1], nz[i + 1], above[i]
    b.cx(a, t); b.cx(bb, t); b.ccx(a, bb, t)
for i in range(W):
    b.cx(nz[i], ind[i])
    if i < W - 1:
        b.ccx(above[i], nz[i], ind[i])
for i in range(W):
    b.iadd(i + 1, target=e, control=ind[i])
c = b.finish_circuit()
sim = km.Simulator(batch_size=1, debug_print=False, counting_operations=False, seed=3)
sim.use_same_registers_as(c)
arr = km.array([q for w in words for q in w])
bits = np.concatenate([((np.array([vals[0, i]])[:, None] >> np.arange(DEG)) & 1 == 1).T
                       for i in range(W)], axis=0)
sim.write_across_shots(arr, bits)
sim.do(c)
print('nz', [bool(sim.read_across_shots(nz[i])[0]) for i in range(W)])
print('above', [bool(sim.read_across_shots(above[i])[0]) for i in range(W - 1)])
print('ind', [bool(sim.read_across_shots(ind[i])[0]) for i in range(W)])
out = sim.read_across_shots(e)
print('e', sum(int(out[i][0]) << i for i in range(5)))
