"""Skip library del_* primitives in forward round 1 to find unexplained phase kicks."""
import sys
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import numpy as np
import kickmix as km
import b2_build as B
from b2f_debug_small import sample, bits_of, M, N, DEG


class Proxy:
    def __init__(self, real, skip_hmr, skip_names):
        self._r = real
        self._skip_hmr = skip_hmr
        self._skip_names = skip_names
        self.count = 0

    def __getattr__(self, name):
        if name in self._skip_names:
            return lambda *a, **k: None
        return getattr(self._r, name)

    def hmr(self, target, output):
        self.count += 1
        if self.count in self._skip_hmr:
            return None
        return self._r.hmr(target, output)


def build(skip_hmr, skip_names=()):
    gf = km.GF2Field(DEG)
    real = km.CircuitBuilder()
    builder = Proxy(real, skip_hmr, skip_names)
    syndromes = [real.create_quantum_register(DEG, name=f'S{i}') for i in range(N)]
    error_mbuc = [real.create_classical_register(DEG, name=f'E{j}') for j in range(M)]
    bm = B.BMRegs(real, N, DEG)
    L = N // 2
    K_r = [min(r, L) for r in range(1, N + 1)]
    B.bm_round_fwd(builder, bm, gf, syndromes, 1, K_r[0])
    return real.finish_circuit(), bm


def main():
    rng = np.random.default_rng(5)
    samples = [sample(rng, k=int(x)) for x in [1, 2, 5, 11]]
    syn = np.array([s[0] for s in samples])
    mbu = np.array([s[1] for s in samples])
    for name in ('none', 'del_gf2_inverse_with_scaffold', 'del_and', 'both'):
        skip_names = {'both': ('del_gf2_inverse_with_scaffold', 'del_and')}.get(
            name, () if name == 'none' else (name,))
        c, bm = build({1, 2}, skip_names)
        regs = c.register_data
        sarr = km.array([q for i in range(N) for q in regs[f'S{i}']])
        earr = km.array([q for j in range(M) for q in regs[f'E{j}']])
        out = []
        for seed in (17, 18):
            sim = km.Simulator(batch_size=4, debug_print=False,
                               counting_operations=False, seed=seed)
            sim.use_same_registers_as(c)
            sim.write_across_shots(sarr, bits_of(syn, DEG))
            sim.write_across_shots(earr, bits_of(mbu, DEG))
            sim.do(c)
            out.append([int(sim.read_shot_phase(i)) for i in range(4)])
        print('skip', name, out, flush=True)


main()
