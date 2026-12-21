import sys
import kickmix as km

sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
gf = km.GF2Field(8)


def probe(build):
    b = km.CircuitBuilder()
    build(b)
    c = b.finish_circuit()
    return c.num_bits, c.num_qubits


def base(b):
    a = b.create_quantum_register(8, name='a')
    bb = b.create_quantum_register(8, name='b')
    t = b.alloc_qubits(1)
    return a, bb, t


def op_flip(b):
    a, bb, t = base(b); b.flip_if_equal(a, 0, target=t[0])


def op_flipgt(b):
    a, bb, t = base(b); b.flip_if_greater_than(a, 5, target=t[0], or_equal=True)


def op_iadd(b):
    a, bb, t = base(b); b.iadd(1, target=a)


def op_initmul(b):
    a, bb, t = base(b); b.init_gf2_mul(a, bb, target=b.alloc_qubits(8), field=gf)


def op_initinv(b):
    a, bb, t = base(b); b.init_gf2_inverse_with_scaffold(a, field=gf)


def op_delinv(b):
    a, bb, t = base(b); inv, sc = b.init_gf2_inverse_with_scaffold(a, field=gf)
    b.del_gf2_inverse_with_scaffold(a, target=inv, scaffold=sc, field=gf)


def op_delinv_only(b):
    a, bb, t = base(b)
    inv, sc = b.init_gf2_inverse_with_scaffold(a, field=gf)
    # count after init


def op_initand(b):
    a, bb, t = base(b); b.init_and(a[0], bb[0], t[0])


def op_del_and(b):
    a, bb, t = base(b); b.init_and(a[0], bb[0], t[0]); b.del_and(a[0], bb[0], t[0])


def op_nothing(b):
    base(b)


for nm, fn in [('nothing', op_nothing), ('flip_eq', op_flip), ('flip_gt', op_flipgt),
               ('iadd', op_iadd), ('init_mul', op_initmul), ('init_inv', op_initinv),
               ('init_inv+del', op_delinv), ('init_and', op_initand), ('and+del', op_del_and)]:
    print(nm, probe(fn))
