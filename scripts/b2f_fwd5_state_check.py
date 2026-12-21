"""Compare circuit state after forward BM rounds 1..5 with the model (shot 47)."""
import sys
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/verifiers/dqi")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import numpy as np
import kickmix as km
import b2_build as B
import b2f_model_small as MS

M, N, DEG = 255, 22, 8
src = open("/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts/b2f_round_shot47.py").read().split("def build(R)")[0]
ns = {}
exec(src, ns)
syn = ns["syn"]

b = km.CircuitBuilder()
syndromes = [b.create_quantum_register(DEG, name=f'S{i}') for i in range(N)]
err = [b.create_classical_register(DEG, name=f'E{j}') for j in range(M)]
bm = B.BMRegs(b, N, DEG)
L = N // 2
K_r = [min(r, L) for r in range(1, N + 1)]
for r in range(1, 6):
    B.bm_round_fwd(b, bm, km.GF2Field(DEG), syndromes, r, K_r[r - 1])
c = b.finish_circuit()
sarr = km.array([q for i in range(N) for q in syndromes[i]])
sim = km.Simulator(batch_size=1, debug_print=False, counting_operations=False, seed=1)
sim.use_same_registers_as(c)


def bits_of(v, w):
    return ((v[:, None] >> np.arange(w)) & 1 == 1).T


sim.write_across_shots(sarr, np.concatenate([bits_of(np.array([syn[0][i]]), DEG) for i in range(N)], axis=0))
sim.do(c)


def val(reg):
    out = sim.read_across_shots(reg)
    return sum(int(out[i][0]) << i for i in range(len(reg)))


csig = [val(bm.sigma[w]) for w in range(L + 1)]
ctau = [val(bm.tau[w]) for w in range(L + 1)]
cd = val(bm.d)
cstk = [[val(w) for w in bm.stk]]
print('circuit d', cd, 'stack', cstk)

gf = MS.SmallGF(DEG)
sigma = [0] * (L + 1); tau = [0] * (L + 1); sigma[0] = 1; tau[0] = 1
d = 0
stack = []
for r in range(1, 6):
    K = min(min(r, L), r - 1); Km = min(r, L)
    old = tau[-1]; tau = [old] + tau[:-1]
    delta = gf.mul(sigma[0], syn[0][r - 1])
    for i in range(1, K + 1):
        delta ^= gf.mul(sigma[i], syn[0][r - 1 - i])
    nz = delta != 0; rep = nz and d >= 0
    alpha = gf.mul(delta, sigma[0]); ainv = gf.inv(alpha); m = ainv if rep else alpha
    if rep:
        for i in range(Km + 1):
            sigma[i], tau[i] = tau[i], sigma[i]
    for i in range(Km + 1):
        sigma[i] ^= gf.mul(m, tau[i])
    if d < 0:
        stack.append((r, delta))
    d = (-d if rep else d + 1)
print('model sigma match', csig == sigma)
print('model tau match', ctau == tau)
dc = cd - 256 if cd >= 128 else cd
print('model d', d, 'circuit d signed', dc, 'match', dc == d)
print('model stack', stack, 'circuit stack ints', cstk)
if csig != sigma:
    print('circuit sigma', csig); print('model sigma  ', sigma)
if ctau != tau:
    print('circuit tau', ctau); print('model tau  ', tau)
