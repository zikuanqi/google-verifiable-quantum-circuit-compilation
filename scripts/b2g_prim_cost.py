import sys
import kickmix as km

sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
D = 12
gf = km.GF2Field(D)


def measure(fn):
    b = km.CircuitBuilder()
    fn(b)
    c = b.finish_circuit()
    st = c.operation_statistics()
    return st.num_toffoli_like, dict(st)


def base(b):
    a = b.create_quantum_register(D, name='a')
    bb = b.create_quantum_register(D, name='b')
    t = b.alloc_qubits(D)
    return a, bb, t


def m_ixor(b):
    a, bb, t = base(b); b.ixor_gf2_mul(a, bb, target=t, field=gf)


def m_initmul(b):
    a, bb, t = base(b); b.init_gf2_mul(a, bb, target=t, field=gf)


def m_initinv(b):
    a, bb, t = base(b); b.init_gf2_inverse_with_scaffold(a, field=gf)


def m_invdel(b):
    a, bb, t = base(b); inv, sc = b.init_gf2_inverse_with_scaffold(a, field=gf)
    b.del_gf2_inverse_with_scaffold(a, target=inv, scaffold=sc, field=gf)


def m_div(b):
    a, bb, t = base(b); b.init_gf2_div_with_scaffold(a, bb, field=gf)


def m_divdel(b):
    a, bb, t = base(b); q, sc = b.init_gf2_div_with_scaffold(a, bb, field=gf)
    b.del_gf2_div_with_scaffold(a, bb, target=q, scaffold=sc, field=gf)


def m_muldel(b):
    a, bb, t = base(b); b.init_gf2_mul(a, bb, target=t, field=gf)
    b.del_gf2_mul(a, bb, target=t, field=gf)


for nm, fn in [('ixor_mul', m_ixor), ('init_mul', m_initmul), ('init_inv_scaff', m_initinv),
               ('inv+del', m_invdel), ('init_div_scaff', m_div), ('div+del', m_divdel),
               ('mul+del', m_muldel)]:
    t, st = measure(fn)
    print(f'{nm:16s} toffoli={t}')
