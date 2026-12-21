import numpy as np
import kickmix as km

gf = km.GF2Field(4)
rng = np.random.default_rng(0)
B = 256
A = rng.integers(0, 16, B)
C = rng.integers(0, 16, B)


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


def to_int(bs):
    return sum(bs[i].astype(np.int64) << i for i in range(bs.shape[0]))


b = km.CircuitBuilder()
a = b.alloc_qubits(4)
bb = b.alloc_qubits(4)
t = b.init_gf2_mul(a, bb, field=gf)
c = b.finish_circuit()
sim = run(c, km.array(list(a) + list(bb)),
          np.concatenate([bits_of(A, 4), bits_of(C, 4)], axis=0))
tvr = to_int(sim.read_across_shots(t))
print('init_mul correct?', all(tvr[j] == gf.mul(int(A[j]), int(C[j])) for j in range(B)),
      'phase', set(int(sim.read_shot_phase(i)) for i in range(B)))
b.del_gf2_mul(a, bb, target=t, field=gf)
c = b.finish_circuit()
sim = run(c, km.array(list(a) + list(bb)),
          np.concatenate([bits_of(A, 4), bits_of(C, 4)], axis=0))
tvr = to_int(sim.read_across_shots(t))
print('del_mul clears?', bool((tvr == 0).all()), 'phase',
      set(int(sim.read_shot_phase(i)) for i in range(B)))

# del_mul alone on arbitrary target given a*b: reuse init_mul then del in same builder as above
# del_gf2_inverse_with_scaffold
b = km.CircuitBuilder()
a = b.alloc_qubits(4)
inv, sc = b.init_gf2_inverse_with_scaffold(a, field=gf)
b.del_gf2_inverse_with_scaffold(a, target=inv, scaffold=sc, field=gf)
c = b.finish_circuit()
sim = run(c, km.array(list(a)), bits_of(A, 4))
print('inv del phase', set(int(sim.read_shot_phase(i)) for i in range(B)),
      'inv cleared', bool((to_int(sim.read_across_shots(inv)) == 0).all()))

# del_and
b = km.CircuitBuilder()
a = b.alloc_qubits(4)
bb = b.alloc_qubits(4)
t = b.alloc_qubits(4)
b.init_and(a, bb, t)
b.del_and(a, bb, t)
c = b.finish_circuit()
sim = run(c, km.array(list(a) + list(bb)),
          np.concatenate([bits_of(A, 4), bits_of(C, 4)], axis=0))
print('and+del_and phase', set(int(sim.read_shot_phase(i)) for i in range(B)),
      'cleared', bool((to_int(sim.read_across_shots(t)) == 0).all()))

# del_and when inputs are e.g. 1-bit
bb1 = rng.integers(0, 2, B).astype(np.int64)
b = km.CircuitBuilder()
a = b.alloc_qubits(1)
bb = b.alloc_qubits(1)
t = b.alloc_qubits(1)
b.init_and(a, bb, t)
b.del_and(a, bb, t)
c = b.finish_circuit()
sim = run(c, km.array(list(a) + list(bb)),
          np.concatenate([bits_of(A & 1, 1), bits_of(bb1, 1)], axis=0))
print('del_and 1bit phase', set(int(sim.read_shot_phase(i)) for i in range(B)),
      'cleared', bool((to_int(sim.read_across_shots(t)) == 0).all()))
