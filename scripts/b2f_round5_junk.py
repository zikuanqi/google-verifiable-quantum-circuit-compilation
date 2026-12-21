"""Check for dirty freed qubits in the R=5 (shot 47) BM round-trip circuit."""
import sys
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/verifiers/dqi")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import numpy as np
import kickmix as km
import b2_build as B

M, N, DEG = 255, 22, 8
src = open("/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts/b2f_round_shot47.py").read().split("def build(R)")[0]
ns = {}
exec(src, ns)
syn = ns["syn"]

real_cls = km.CircuitBuilder


class WB:
    last = None

    def __init__(self):
        self._r = real_cls()
        self.live = set()
        self.line = {}
        WB.last = self

    def __getattr__(self, name):
        return getattr(self._r, name)

    def alloc_qubits(self, count):
        r = self._r.alloc_qubits(count)
        for q in r:
            self.live.add(q.id)
            self.line[q.id] = sys._getframe(1).f_lineno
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
gf = km.GF2Field(DEG)
builder = WB()
syndromes = [builder.create_quantum_register(DEG, name=f'S{i}') for i in range(N)]
error_mbuc = [builder.create_classical_register(DEG, name=f'E{j}') for j in range(M)]
bm = B.BMRegs(builder, N, DEG)
L = N // 2
K_r = [min(r, L) for r in range(1, N + 1)]
for r in range(1, 6):
    B.bm_round_fwd(builder, bm, gf, syndromes, r, K_r[r - 1])
for r in range(5, 0, -1):
    B.bm_round_rev(builder, bm, gf, syndromes, r, K_r[r - 1])
c = builder.finish_circuit()
B.km.CircuitBuilder = orig
wb = WB.last
regs = c.register_data
sarr = km.array([q for i in range(N) for q in regs[f'S{i}']])
sim = km.Simulator(batch_size=1, debug_print=False, counting_operations=False, seed=1)
sim.use_same_registers_as(c)
sim.write_across_shots(sarr, np.concatenate([((np.array([syn[0][i]]))[:, None] >> np.arange(DEG) & 1 == 1).T for i in range(N)], axis=0))
sim.do(c)
allbits = sim.read_across_shots(km.array([km.q(k) for k in range(c.num_qubits)]))
sset = set(q.id for q in sarr)
nz = set(np.flatnonzero(allbits[:, 0]).tolist())
dirty = sorted(nz - wb.live - sset)
print('nonzero total', len(nz), 'dirty', len(dirty))
for q in dirty[:20]:
    print('  dirty q', q, 'alloc line', wb.line.get(q))
print('phase', int(sim.read_shot_phase(0)))
