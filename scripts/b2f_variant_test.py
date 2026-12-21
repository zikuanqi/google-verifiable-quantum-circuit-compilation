"""Disable correction blocks one at a time (textual variants of b2_build) and
see which removal makes the round-5 phase deterministic."""
import sys
import importlib.util
import numpy as np
import kickmix as km

ROOT = "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation"
src = open(ROOT + "/src/b2_build.py").read()

BLOCKS = {
    'alpha': """    for i in range(degree):
        builder.push_condition(bm.c_alpha[r - 1][i])
        builder.cz(nrep, alpha_a[i])
        builder.cz(rep, alpha_b[i])
        builder.pop_condition()
""",
    'delta_rep': """    for i in range(degree):
        builder.push_condition(bm.c_delta[r - 1][i])
        builder.cz(rep, delta_t[i])
        builder.pop_condition()
""",
    'delta_nrep': """    for i in range(degree):
        builder.push_condition(bm.c_delta[r - 1][i])
        builder.cz(nrep, delta_t[i])
        builder.pop_condition()
""",
    'keep': """    for i in range(degree):
        builder.push_condition(bm.c_keep[r - 1][i])
        builder.cz(nrep, sigma[0][i])
        builder.cz(rep, invdelta[i])
        builder.pop_condition()
""",
}

for name, blk in BLOCKS.items():
    print(name, 'occurrences:', src.count(blk))

sys.path.insert(0, ROOT + "/data/kickmix")
sys.path.insert(0, ROOT + "/data/verifiers/dqi")
sys.path.insert(0, ROOT + "/src")
sys.path.insert(0, ROOT + "/scripts")

spec_src = open(ROOT + "/scripts/b2f_round_shot47.py").read().split("def build(R)")[0]
ns = {}
exec(spec_src, ns)
syn = ns["syn"]
M, N, DEG = ns["M"], ns["N"], ns["DEG"]


def build_with(mod, R=5):
    gf = km.GF2Field(DEG)
    builder = km.CircuitBuilder()
    syndromes = [builder.create_quantum_register(DEG, name=f'S{i}') for i in range(N)]
    error_mbuc = [builder.create_classical_register(DEG, name=f'E{j}') for j in range(M)]
    bm = mod.BMRegs(builder, N, DEG)
    L = N // 2
    K_r = [min(r, L) for r in range(1, N + 1)]
    for r in range(1, R + 1):
        mod.bm_round_fwd(builder, bm, gf, syndromes, r, K_r[r - 1])
    for r in range(R, 0, -1):
        mod.bm_round_rev(builder, bm, gf, syndromes, r, K_r[r - 1])
    return builder.finish_circuit()


def bits_of(v, w):
    return ((v[:, None] >> np.arange(w)) & 1 == 1).T


def phases(circ):
    regs = circ.register_data
    sarr = km.array([q for i in range(N) for q in regs[f'S{i}']])
    out = []
    for seed in (1, 2, 3, 4, 5):
        sim = km.Simulator(batch_size=1, debug_print=False, counting_operations=False, seed=seed)
        sim.use_same_registers_as(circ)
        sim.write_across_shots(sarr, np.concatenate([bits_of(np.array([syn[0][i]]), DEG) for i in range(N)], axis=0))
        sim.do(circ)
        out.append(int(sim.read_shot_phase(0)))
    return out


variants = ['none'] + list(BLOCKS)
for name in variants:
    code = src
    if name != 'none':
        code = code.replace(BLOCKS[name], "    pass\n")
    path = ROOT + f"/scripts/b2f_tmp_variant_{name}.py"
    open(path, 'w').write(code)
    spec = importlib.util.spec_from_file_location(f"b2v_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    c = build_with(mod)
    print(name, phases(c), flush=True)
