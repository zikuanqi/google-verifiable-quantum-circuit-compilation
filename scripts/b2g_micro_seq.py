"""Micro-repro of the round-5 reverse multiplier temps with alpha_b=0 (push round)."""
import sys
import numpy as np
import kickmix as km

sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
gf = km.GF2Field(8)


def bits_of(v, w):
    return ((np.array([v])[:, None] >> np.arange(w)) & 1 == 1).T


def phases(c, writes, seeds=range(1, 13)):
    out = []
    for seed in seeds:
        sim = km.Simulator(batch_size=1, debug_print=False, counting_operations=False, seed=seed)
        sim.use_same_registers_as(c)
        for arr, v in writes:
            sim.write_across_shots(arr, bits_of(v, 8))
        sim.do(c)
        out.append(int(sim.read_shot_phase(0)))
    return out


# full sequence: delta_t=24, sigma0=18, tau0=0
b = km.CircuitBuilder()
dt = b.create_quantum_register(8, name='dt')
s0 = b.create_quantum_register(8, name='s0')
t0 = b.create_quantum_register(8, name='t0')
alpha_a = b.alloc_qubits(8)
alpha_b = b.alloc_qubits(8)
b.init_gf2_mul(dt, s0, target=alpha_a, field=gf)
b.init_gf2_mul(dt, t0, target=alpha_b, field=gf)
binv, bscaff = b.init_gf2_inverse_with_scaffold(alpha_b, field=gf)
b.del_gf2_inverse_with_scaffold(alpha_b, target=binv, scaffold=bscaff, field=gf)
b.del_gf2_mul(dt, t0, target=alpha_b, field=gf)
b.del_gf2_mul(dt, s0, target=alpha_a, field=gf)
c = b.finish_circuit()
print('full seq phase:', phases(c, [(dt, 24), (s0, 18), (t0, 0)]))

# without the inverse calls
b = km.CircuitBuilder()
dt = b.create_quantum_register(8, name='dt')
s0 = b.create_quantum_register(8, name='s0')
t0 = b.create_quantum_register(8, name='t0')
alpha_a = b.alloc_qubits(8)
alpha_b = b.alloc_qubits(8)
b.init_gf2_mul(dt, s0, target=alpha_a, field=gf)
b.init_gf2_mul(dt, t0, target=alpha_b, field=gf)
b.del_gf2_mul(dt, t0, target=alpha_b, field=gf)
b.del_gf2_mul(dt, s0, target=alpha_a, field=gf)
c = b.finish_circuit()
print('no inverse phase:', phases(c, [(dt, 24), (s0, 18), (t0, 0)]))

# only the inverse with zero input
b = km.CircuitBuilder()
ab = b.create_quantum_register(8, name='ab')
binv, bscaff = b.init_gf2_inverse_with_scaffold(ab, field=gf)
b.del_gf2_inverse_with_scaffold(ab, target=binv, scaffold=bscaff, field=gf)
c = b.finish_circuit()
print('inv(0) phase:', phases(c, [(ab, 0)]))
