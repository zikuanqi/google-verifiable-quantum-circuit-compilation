"""Check for dirty freed qubits at the 'deg' stop using live-allocation tracking."""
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
        self.live = set()
        self.alloc_line = {}
        WB.last = self

    def __getattr__(self, name):
        return getattr(self._r, name)

    def alloc_qubits(self, count):
        r = self._r.alloc_qubits(count)
        for q in r:
            self.live.add(q.id)
            self.alloc_line[q.id] = sys._getframe(1).f_lineno
        return r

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
for stop in ('align', 'elim'):
    B.km.CircuitBuilder = WB
    c = B.build_circuit(M, N, DEG, 1, stop)
    B.km.CircuitBuilder = orig
    wb = WB.last
    regs = c.register_data
    sarr = km.array([q for i in range(N) for q in regs[f'S{i}']])
    earr = km.array([q for j in range(M) for q in regs[f'E{j}']])
    sim = km.Simulator(batch_size=8, debug_print=False, counting_operations=False, seed=17)
    sim.use_same_registers_as(c)
    sim.write_across_shots(sarr, bits_of(np.array([s[0] for s in samples]), DEG))
    sim.write_across_shots(earr, bits_of(np.array([s[1] for s in samples]), DEG))
    sim.do(c)
    allbits = sim.read_across_shots(km.array([km.q(k) for k in range(c.num_qubits)]))
    sset = set(q.id for q in sarr)
    print('=== stop', stop, 'live', len(wb.live))
    for s in range(8):
        nz = set(np.flatnonzero(allbits[:, s]).tolist())
        dirty = sorted(nz - wb.live - sset)
        print('shot', s, 'nonzero', len(nz), 'dirty', len(dirty), dirty[:14],
              [(q, wb.alloc_line.get(q)) for q in dirty[:14]])

