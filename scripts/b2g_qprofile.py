"""Instrumented full-scale build: per-mark qubit allocation peaks."""
import sys, time, contextlib
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/data/kickmix")
sys.path.insert(0, "/mnt/d/kaggle/google-verifiable-quantum-circuit-compilation/src")
import kickmix as km
import b2_build as B

real_cls = km.CircuitBuilder


class WB:
    last = None

    def __init__(self):
        self._r = real_cls()
        self.cur = 'root'
        self.peak = 0
        self.peak_stage = ''
        self.stage_max = {}
        WB.last = self

    def __getattr__(self, name):
        return getattr(self._r, name)

    def _note(self):
        n = self._r.num_allocated_qubits
        if n > self.peak:
            self.peak = n
            self.peak_stage = self.cur
        if n > self.stage_max.get(self.cur, 0):
            self.stage_max[self.cur] = n

    def alloc_qubits(self, count):
        r = self._r.alloc_qubits(count)
        self._note()
        return r

    def free(self, arg):
        self._r.free(arg)
        self._note()

    @contextlib.contextmanager
    def mark(self, name):
        old = self.cur
        self.cur = name
        try:
            yield
        finally:
            self._note()
            self.cur = old

    def finish_circuit(self):
        return self._r.finish_circuit()


orig = B.km.CircuitBuilder
B.km.CircuitBuilder = WB
t0 = time.time()
c = B.build_circuit(4095, 70, 12)
print('build time', time.time() - t0)
B.km.CircuitBuilder = orig
wb = WB.last
print('peak allocated qubits', wb.peak, 'during', wb.peak_stage)
print('stage max (allocated):')
for k, v in wb.stage_max.items():
    print(f'  {k}: {v}')
print('circuit num_qubits', c.num_qubits)
