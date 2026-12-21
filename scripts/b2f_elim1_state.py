"""Read full state after elim1 stop and compare with step-test expected."""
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
c = B.build_circuit(M, N, DEG, 1, 'elim1')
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
words8 = [a for ln, a in wb.calls if len(a) == DEG]
print('word8 allocs', len(words8))
for ln, ids in wb.calls:
    if ln in (968, 969):
        v = to_int(sim.read_across_shots(km.array([km.q(i) for i in ids])))
        print('line', ln, [int(x) for x in v])
# r0/r1 only first 12 allocations of width 8? filter by _alloc_words line numbers: print lines distribution
from collections import Counter
cc = Counter(ln for ln, a in wb.calls if len(a) == DEG)
print(sorted(cc.items())[-12:])


ids12 = [a for ln, a in wb.calls if ln == 652]
import b2f_model_small as MS
gf = MS.SmallGF(DEG)
W0 = (N // 2) // 2 + 1
for si, s in enumerate(samples):
    ms = dict(syndromes=s[0], mbuc=s[1], phase=s[2], errors={})
    sigma, syn2, E, O, s0v, dd = MS.prep_after_bm(ms, gf, N)
    d0, d1 = MS._poly_deg(E), MS._poly_deg(O)
    a0, a1 = MS._align(E, W0), MS._align(O, W0)
    q = gf.mul(a0[W0 - 1], gf.inv(a1[W0 - 1]))
    b0 = [a0[i] ^ gf.mul(q, a1[i]) for i in range(W0)]
    b0 = [b0[-1]] + b0[:-1]
    fire = (d1 >= 0) and 1 >= d0 - d1 + 1 and (b0[W0 - 1] != 0 or d1 == 0)
    if fire: er0, er1 = a1, b0
    else: er0, er1 = b0, a1
    got = [int(to_int(sim.read_across_shots(km.array([km.q(i) for i in ids])))[si]) for ids in ids12]
    print(si, 'fire', fire, 'r0/r1 match', got == er0 + er1, 'q_got_from_state', gf.mul(got[W0-1], gf.inv(got[2*W0-1])), 'q_exp', q)
    if got != er0 + er1:
        print('  got', got); print('  exp', er0 + er1)

for si in range(8):
    v = sum(int(sim.read_across_shots(regs[f'S{11}'])[k][si]) << k for k in range(DEG))
    print('shot', si, 'park=S11 value', v)
