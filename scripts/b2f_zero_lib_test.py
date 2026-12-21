"""Micro-test: del primitives with zero inputs (alpha_b=0 case) for phase cleanliness."""
import sys
import numpy as np
import kickmix as km

sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")

gf = km.GF2Field(8)
BATCH = 1


def bits_of(v, w):
    return ((np.array(v)[:, None] >> np.arange(w)) & 1 == 1).T


def run(c, writes, seeds=(1, 2, 3, 4, 5, 6, 7, 8)):
    out = []
    for seed in seeds:
        sim = km.Simulator(batch_size=BATCH, debug_print=False, counting_operations=False, seed=seed)
        sim.use_same_registers_as(c)
        for arr, v in writes:
            sim.write_across_shots(arr, bits_of([v], 8))
        sim.do(c)
        out.append(int(sim.read_shot_phase(0)))
    return out


# A: init inverse of 0, then del with input 0
b = km.CircuitBuilder()
a = b.create_quantum_register(8, name='a')
inv, sc = b.init_gf2_inverse_with_scaffold(a, field=gf)
b.del_gf2_inverse_with_scaffold(a, target=inv, scaffold=sc, field=gf)
c = b.finish_circuit()
print('del_inv(0):', run(c, [(a, 0)]))

# B: del_mul with rhs 0
b = km.CircuitBuilder()
a = b.create_quantum_register(8, name='a')
z = b.create_quantum_register(8, name='z')
t = b.alloc_qubits(8)
b.init_gf2_mul(a, z, target=t, field=gf)
b.del_gf2_mul(a, z, target=t, field=gf)
c = b.finish_circuit()
print('del_mul(a,0):', run(c, [(a, 24), (z, 0)]))

# C: full inverse zero case (init+del) via a fresh random zero only
# D: del_mul(a, s0keep, alpha_a) normal nonzero
b = km.CircuitBuilder()
a = b.create_quantum_register(8, name='a')
z = b.create_quantum_register(8, name='z')
t = b.alloc_qubits(8)
b.init_gf2_mul(a, z, target=t, field=gf)
b.del_gf2_mul(a, z, target=t, field=gf)
c = b.finish_circuit()
print('del_mul(24,18):', run(c, [(a, 24), (z, 18)]))
