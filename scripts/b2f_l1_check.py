"""Compare level-1 (EEA elimination) circuit state with generic model at small scale."""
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
        self.log = []
        WB.last = self

    def __getattr__(self, name):
        return getattr(self._r, name)

    def alloc_qubits(self, count):
        r = self._r.alloc_qubits(count)
        line = sys._getframe(1).f_lineno
        self.log.append((line, [q.id for q in r]))
        return r


def to_int(bs):
    return sum(bs[i].astype(np.int64) << i for i in range(bs.shape[0]))


orig = B.km.CircuitBuilder
B.km.CircuitBuilder = WB
rng = np.random.default_rng(5)
samples = [sample(rng, k=int(x)) for x in [0, 3, 5, 11, 2, 3, 0, 1]]
c = B.build_circuit(M, N, DEG, 1, 'elim')
B.km.CircuitBuilder = orig
wb = WB.last
byline = {}
for line, ids in wb.log:
    byline.setdefault(line, []).append(ids)

e0ids = byline[968][0]
e1ids = byline[969][0]
e0iids = byline[972][0]
e1iids = byline[973][0]
cids = byline[977][0]
fids = [x[0] for x in byline[978]]
hcids = byline[979]
topcids = byline[980]
print('alloc counts', len(e0ids), len(fids), len(hcids), len(topcids))

regs = c.register_data
sarr = km.array([q for i in range(N) for q in regs[f'S{i}']])
earr = km.array([q for j in range(M) for q in regs[f'E{j}']])
syn = np.array([s[0] for s in samples])
mbu = np.array([s[1] for s in samples])
sim = km.Simulator(batch_size=8, debug_print=False, counting_operations=False, seed=17)
sim.use_same_registers_as(c)
sim.write_across_shots(sarr, bits_of(syn, DEG))
sim.write_across_shots(earr, bits_of(mbu, DEG))
sim.do(c)

def rd(ids):
    return to_int(sim.read_across_shots(km.array([km.q(i) for i in ids])))

e0v, e1v, cv = rd(e0ids), rd(e1ids), rd(cids)
fv = [sim.read_across_shots(km.q(i)) for i in fids]

gf = MS.SmallGF(DEG)
L = N // 2
qall = [to_int(sim.read_across_shots(regs[f"S{L + it}"])) for it in range(L)]
W0 = L // 2 + 1
ok = True
for si, s in enumerate(samples):
    ms = dict(syndromes=s[0], mbuc=s[1], phase=s[2], errors={})
    sigma, syn2, E, O, s0v, dd = MS.prep_after_bm(ms, gf, N)
    d0, d1 = MS._poly_deg(E), MS._poly_deg(O)
    r0 = MS._align(E, W0)
    r1 = MS._align(O, W0)
    r0f, r1f, qs, fires, d0f, d1f, a_f = MS.eea_eliminate(r0, r1, d0, d1, gf, W0, L)
    got_q = [int(qall[it][si]) for it in range(L)]
    got_f = [fv[it][si] for it in range(L)]
    match = (int(e0v[si]) == d0f + 1 and int(e1v[si]) == d1f + 1 and got_q == qs
             and got_f == [int(x) for x in fires])
    print(f'shot{si} d0={d0} d1={d1} df=({d0f},{d1f}) e=({int(e0v[si])},{int(e1v[si])}) '
          f'qmatch={got_q == qs} fmatch={got_f == [int(x) for x in fires]} c={int(cv[si])}')
    if not match:
        ok = False
        print('  got_f', got_f)
        print('  exp_f', [int(x) for x in fires])
        print('  got_q', got_q)
        print('  exp_q', qs)
print('ALL MATCH', ok)




