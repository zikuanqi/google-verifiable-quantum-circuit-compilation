import numpy as np
import kickmix as km

rng = np.random.default_rng(0)
B = 256
A = rng.integers(0, 256, B)


def bits_of(v, w):
    return ((v[:, None] >> np.arange(w)) & 1 == 1).T


def run(c, regs=None, bits=None):
    sim = km.Simulator(batch_size=B, debug_print=False,
                       counting_operations=False, seed=7)
    sim.use_same_registers_as(c)
    if regs is not None:
        sim.write_across_shots(regs, bits)
    sim.do(c)
    return sim


# flip_if_equal once: target leaves eq flag; phase?
b = km.CircuitBuilder()
a = b.create_quantum_register(8, name='a')
t = b.create_quantum_register(1, name='t')
b.flip_if_equal(a, 0, target=t[0])
c = b.finish_circuit()
sim = run(c, a, bits_of(A, 8))
ph = set(int(sim.read_shot_phase(i)) for i in range(B))
print('flip_if_equal once phase set', ph, 't matches?', bool((sim.read_across_shots(t)[0] == (A == 0)).all()))

# flip_if_equal twice
b = km.CircuitBuilder()
a = b.create_quantum_register(8, name='a')
t = b.create_quantum_register(1, name='t')
b.flip_if_equal(a, 0, target=t[0])
b.flip_if_equal(a, 0, target=t[0])
c = b.finish_circuit()
sim = run(c, a, bits_of(A, 8))
print('flip_if_equal twice phase set', set(int(sim.read_shot_phase(i)) for i in range(B)), 't zero', bool((sim.read_across_shots(t)[0] == 0).all()))

# iadd phase
b = km.CircuitBuilder()
a = b.create_quantum_register(8, name='a')
b.iadd(37, target=a)
c = b.finish_circuit()
sim = run(c, a, bits_of(A, 8))
print('iadd phase set', set(int(sim.read_shot_phase(i)) for i in range(B)))

# init_gf2_mul phase
gf = km.GF2Field(8)
b = km.CircuitBuilder()
a = b.create_quantum_register(8, name='a')
bb = b.create_quantum_register(8, name='b')
t = b.alloc_qubits(8)
b.init_gf2_mul(a, bb, target=t, field=gf)
c = b.finish_circuit()
sim = run(c, km.array(list(a) + list(bb)), np.concatenate([bits_of(A, 8), bits_of(A, 8)], axis=0))
print('init_gf2_mul phase set', set(int(sim.read_shot_phase(i)) for i in range(B)))

# init_gf2_inverse_with_scaffold phase
b = km.CircuitBuilder()
a = b.create_quantum_register(8, name='a')
inv, sc = b.init_gf2_inverse_with_scaffold(a, field=gf)
c = b.finish_circuit()
sim = run(c, a, bits_of(A, 8))
print('init_inverse phase set', set(int(sim.read_shot_phase(i)) for i in range(B)))
