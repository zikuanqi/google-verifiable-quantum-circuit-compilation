"""Read r0/r1 word values at deg stop and compare to model E/O."""
import sys
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import numpy as np
import kickmix as km
import b2_build as B
import b2f_model_small as MS
from b2f_debug_small import sample, bits_of, M, N, DEG

real_cls = km.CircuitBuilder


class WB:
    last = None

    def __init__(self):
        self._r = real_cls()
        self.calls = []
        WB.last = self

    def __getattr__(self, name):
        return getattr(self._r, name)

    def alloc_qubits(self, count):
        r = self._r.alloc_qubits(count)
        self.calls.append((sys._getframe(1).f_lineno, [q.id for q in r]))
        return r


def to_int(bs):
    return sum(bs[i].astype(np.int64) << i for i in range(bs.shape[0]))


orig = B.km.CircuitBuilder
B.km.CircuitBuilder = WB
rng = np.random.default_rng(5)
samples = [sample(rng, k=int(x)) for x in [0, 3, 5, 11, 2, 3, 0, 1]]
c = B.build_circuit(M, N, DEG, 1, 'deg')
B.km.CircuitBuilder = orig
wb = WB.last
# _alloc_words line number: find line of 'def _alloc_words' +1; get 12 allocs of width 8 that are consecutive
w8 = [a for ln, a in wb.calls if len(a) == DEG and ln >= 645 and ln <= 660]
print('found word allocs', len(w8), [len(a) for a in w8][:15])

regs = c.register_data
sarr = km.array([q for i in range(N) for q in regs[f'S{i}']])
earr = km.array([q for j in range(M) for q in regs[f'E{j}']])
sim = km.Simulator(batch_size=8, debug_print=False, counting_operations=False, seed=17)
sim.use_same_registers_as(c)
sim.write_across_shots(sarr, bits_of(np.array([s[0] for s in samples]), DEG))
sim.write_across_shots(earr, bits_of(np.array([s[1] for s in samples]), DEG))
sim.do(c)
gf = MS.SmallGF(DEG)
W0 = (N // 2) // 2 + 1
for si, s in enumerate(samples):
    ms = dict(syndromes=s[0], mbuc=s[1], phase=s[2], errors={})
    sigma, syn2, E, O, s0v, dd = MS.prep_after_bm(ms, gf, N)
    got = [int(to_int(sim.read_across_shots(km.array([km.q(i) for i in ids])))[si]) for ids in w8]
    print(si, 'r0/r1 == E+O?', got == E + O)
    if got != E + O:
        print(' got', got)
        print(' exp', E + O)
