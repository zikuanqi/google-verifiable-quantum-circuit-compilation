"""Partial forward round 1: check phase after each step."""
import sys
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/scripts")
import numpy as np
import kickmix as km
import b2_build as B
from b2f_debug_small import sample, bits_of, M, N, DEG


def build(upto):
    gf = km.GF2Field(DEG)
    builder = km.CircuitBuilder()
    syndromes = [builder.create_quantum_register(DEG, name=f'S{i}') for i in range(N)]
    error_mbuc = [builder.create_classical_register(DEG, name=f'E{j}') for j in range(M)]
    bm = B.BMRegs(builder, N, DEG)
    L = N // 2
    r = 1
    K = 0
    Km = 1
    sigma, tau = bm.sigma, bm.tau
    # 1
    for bit in range(DEG):
        lane = km.array([tau[w][bit] for w in range(L + 1)])
        builder.left_rotate(lane, 1)
    delta_t = builder.alloc_qubits(DEG)
    builder.ixor_gf2_mul(sigma[0], syndromes[r - 1], target=delta_t, field=gf)
    if upto <= 2:
        return builder.finish_circuit(), bm
    eq0 = builder.alloc_qubits(1)[0]
    builder.flip_if_equal(delta_t, 0, target=eq0)
    nz = B._not(builder, eq0)
    dn = B._not(builder, bm.d[7])
    rep = B._and(builder, nz, dn)
    nrep = B._not(builder, rep)
    if upto <= 3:
        return builder.finish_circuit(), bm
    alpha_t = builder.alloc_qubits(DEG)
    builder.init_gf2_mul(delta_t, sigma[0], target=alpha_t, field=gf)
    alpha_inv, inv_scaff = builder.init_gf2_inverse_with_scaffold(alpha_t, field=gf)
    if upto <= 4:
        return builder.finish_circuit(), bm
    for i in range(Km + 1):
        builder.cswap(rep, sigma[i], tau[i])
    for i in range(Km + 1):
        builder.ixor_gf2_mul(alpha_t, tau[i], target=sigma[i], field=gf, control=nrep)
        builder.ixor_gf2_mul(alpha_inv, tau[i], target=sigma[i], field=gf, control=rep)
    if upto <= 6:
        return builder.finish_circuit(), bm
    builder.del_gf2_inverse_with_scaffold(alpha_t, target=alpha_inv,
                                          scaffold=inv_scaff, field=gf)
    builder.free(inv_scaff)
    builder.free(alpha_inv)
    if upto <= 7:
        return builder.finish_circuit(), bm
    builder.hmr(alpha_t, bm.c_alpha[r - 1])
    builder.free(alpha_t)
    if upto <= 8:
        return builder.finish_circuit(), bm
    builder.cx(rep, nrep)
    builder.x(nrep)
    builder.free(nrep)
    dn2 = builder.alloc_qubits(1)[0]
    builder.cx(dn, dn2)
    builder.flip_if_equal(delta_t, 0, target=eq0)
    if upto <= 10:
        return builder.finish_circuit(), bm
    for i in range(bm.caps - 2, -1, -1):
        builder.cswap(bm.d[7], bm.stk[i], bm.stk[i + 1])
    for i in range(DEG):
        builder.cswap(bm.d[7], delta_t[i], bm.stk[0][i])
    for bp, on in enumerate(B.bitlist(r, bm.tagw)):
        if on:
            builder.cx(bm.d[7], bm.stk[0][DEG + bp])
    builder.cx(rep, bm.d)
    builder.cx(bm.d[7], dn)
    builder.cx(rep, dn)
    if upto <= 13:
        return builder.finish_circuit(), bm
    builder.del_and(nz, dn2, rep)
    builder.free(rep)
    if upto <= 14:
        return builder.finish_circuit(), bm
    if upto <= 15:
        return builder.finish_circuit(), bm
    builder.cx(dn, dn2)
    builder.cx(bm.d[7], dn2)
    builder.free(dn2)
    if upto <= 16:
        return builder.finish_circuit(), bm
    builder.x(dn)
    builder.free(dn)
    if upto <= 17:
        return builder.finish_circuit(), bm
    builder.cx(eq0, nz)
    builder.x(nz)
    builder.free(nz)
    builder.free(eq0)
    if upto <= 18:
        return builder.finish_circuit(), bm
    builder.iadd(1, target=bm.d)
    if upto <= 19:
        return builder.finish_circuit(), bm
    builder.hmr(delta_t, bm.c_delta[r - 1])
    builder.free(delta_t)
    return builder.finish_circuit(), bm


def bits_to_int(bits2d):
    v = np.zeros(bits2d.shape[1], dtype=np.int64)
    for i in range(bits2d.shape[0]):
        v |= bits2d[i].astype(np.int64) << i
    return v


def main():
    rng = np.random.default_rng(5)
    samples = [sample(rng, k=int(x)) for x in [1, 2, 5, 11]]
    syn = np.array([s[0] for s in samples])
    mbu = np.array([s[1] for s in samples])
    for upto in (14, 15, 16, 17, 18, 19, 20):
        c, bm = build(upto)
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
            ph = [int(sim.read_shot_phase(i)) for i in range(4)]
            if upto == 20:
                ca = bits_to_int(sim.read_across_shots(bm.c_alpha[0]))
                cd = bits_to_int(sim.read_across_shots(bm.c_delta[0]))
                kicks = [(bin(int(ca[i]) & int(syn[i][0])).count('1') ^ bin(int(cd[i]) & int(syn[i][0])).count('1')) & 1 for i in range(4)]
                out.append((ph, kicks))
            else:
                out.append(ph)
        print('upto', upto, out, flush=True)


main()


