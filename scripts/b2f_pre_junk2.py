"""Which nonzero qubits after the sqrt stage are freed (dirty) qubits, and where from?"""
import sys
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import numpy as np
import kickmix as km
import b2_build as B
from b2f_debug_small import sample, bits_of, M, N, DEG

real_cls = km.CircuitBuilder


class WB:
    last = None

    def __init__(self):
        self._r = real_cls()
        self.alloc_line = {}
        self.allocof = {}
        self.live = set()
        WB.last = self

    def __getattr__(self, name):
        return getattr(self._r, name)

    def alloc_qubits(self, count):
        r = self._r.alloc_qubits(count)
        line = sys._getframe(1).f_lineno
        for q in r:
            self.alloc_line[q.id] = line
            self.live.add(q.id)
        return r

    def alloc_bits(self, count):
        return self._r.alloc_bits(count)

    def free(self, arg):
        try:
            for q in arg:
                self.live.discard(q.id)
        except TypeError:
            self.live.discard(arg.id)
        return self._r.free(arg)


orig = B.km.CircuitBuilder
B.km.CircuitBuilder = WB
rng = np.random.default_rng(5)
samples = [sample(rng, k=int(x)) for x in [0, 3, 5, 11, 2, 3, 0, 1]]
syn = np.array([s[0] for s in samples])
mbu = np.array([s[1] for s in samples])
c = B.build_circuit(M, N, DEG, 1, 'pre')
B.km.CircuitBuilder = orig
wb = WB.last
regs = c.register_data
sarr = km.array([q for i in range(N) for q in regs[f'S{i}']])
earr = km.array([q for j in range(M) for q in regs[f'E{j}']])
sim = km.Simulator(batch_size=8, debug_print=False, counting_operations=False, seed=17)
sim.use_same_registers_as(c)
sim.write_across_shots(sarr, bits_of(syn, DEG))
sim.write_across_shots(earr, bits_of(mbu, DEG))
sim.do(c)
allbits = sim.read_across_shots(km.array([km.q(k) for k in range(c.num_qubits)]))
for s in range(8):
    nz = set(np.flatnonzero(allbits[:, s]).tolist())
    dirty = sorted(nz - wb.live - set(q.id for q in sarr))
    print('shot', s, 'nonzero', len(nz), 'live&nz', len(nz & wb.live),
          'DIRTY-FREE nonzero ids', dirty)
    for q in dirty[:20]:
        print('    q', q, 'alloc_line', wb.alloc_line.get(q))

