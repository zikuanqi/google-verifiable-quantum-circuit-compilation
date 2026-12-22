# -*- coding: utf-8 -*-
"""Generate the public Kaggle code notebook for the QCC competition.

It embeds the self-contained B1 v3 builder sources (b1v3_model.py, b1v3_build.py)
and:
  1. fits the signed-digit coefficient tables and builds the 91-qubit / 1,584-Toffoli
     Benchmark I circuit;
  2. runs the official invsqrt verifier (200,540,928 shots) on it;
  3. prints the official score (173,002.75 = 12.0x the baseline).
"""
from __future__ import annotations

import argparse
import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

HEAD = '''\
"""Kaggle code: QCC — Benchmark I signed-digit invsqrt (12.0x baseline).

Public solution notes for the Kaggle competition
  "Google Quantum AI — Verifiable Quantum Circuit Compilation".

This script rebuilds our final Benchmark I circuit — a *centered signed-digit*
quadratic-Horner phase circuit for 1/sqrt(x), 91 qubits / 1,584 Toffoli —
and runs the official invsqrt verifier on it (200,540,928 shots).
Official result: score 173,002.75 = 12.0x the baseline (2,076,774.23).

Method (one paragraph):
  normalize x to [2^21, 2^22) by a barrel shift s = 21 - floor(log2 x);
  e = s & 1 picks the parity table; a = top 7 bits picks one of 128 segments;
  d = the low 14 bits, read as *centered signed digits* sig_i = 2*bit_i - 1.
  Coefficients K2,K1,K0 come from a 128-segment quadratic minimax fit of
  1/sqrt(M) on the exact reachable domain (integer search). Evaluation is a
  quadratic Horner: r = K1*sig + K2 (conditional add/sub), y = K0 + r*sig
  (second conditional add/sub) — no general multiplier. The residual phase is
  applied with Z_POW under the remaining error budget; everything is then
  uncomputed exactly with measurement-based uncomputation (kickmix).
  Coefficients are fitted at run time (about 1-2 minutes) and the circuit is
  fully self-contained.

Full repository (B2 Reed-Solomon BM decoder 1.244x, B3 studies, submission
pipeline, write-ups): https://github.com/zikuanqi/google-verifiable-quantum-circuit-compilation
Leaderboard at publication: publicScore 33.79162.
"""
import base64, os, sys, time, subprocess

SOURCES = {sources!r}
for _name, _b64 in SOURCES.items():
    with open(_name, "w") as _f:
        _f.write(base64.b64decode(_b64).decode("utf-8"))
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())

comp = None
for root, dirs, files in os.walk("/kaggle/input/competitions"):
    if os.path.basename(root) == "google-verifiable-quantum-circuit-compilation":
        comp = root
        break
print("competition data at:", comp, flush=True)
assert comp, "competition data not found"
sys.path.insert(0, os.path.join(comp, "kickmix"))

t0 = time.time()
import b1v3_model as v3m
import b1v3_build

cfg = v3m.V3Cfg(f2=8, f1=19, fyr=27, gy=1, drop2=(5,))
print("fitting 256 coefficient rows (128 segments x 2 parities) ...", flush=True)
tabs, _ = v3m.fit_all(cfg)
lay = v3m.make_layout(cfg, tabs)
circuit = b1v3_build.build_v3_circuit(cfg, tabs, lay)
circuit.to_file("invsqrt.kmb", format="kmb")
st = circuit.operation_statistics()
print("built invsqrt.kmb: %d qubits, %s Toffoli-like, %d ops  (%.1fs)"
      % (circuit.num_qubits, f"{{int(st.num_toffoli_like):,}}", len(circuit), time.time() - t0), flush=True)

# ---- official verifier (from the competition data mounted in this notebook) ----
env = dict(os.environ)
env["PYTHONPATH"] = os.pathsep.join([os.path.join(comp, "kickmix"),
                                      os.path.join(comp, "verifiers"), os.getcwd()])
art = os.path.join(os.getcwd(), "invsqrt.kmb")
t1 = time.time()
r = subprocess.run(
    [sys.executable, "invsqrt/verify_submission_invsqrt.py", art],
    cwd=os.path.join(comp, "verifiers"), env=env, capture_output=True, text=True)
print(r.stdout[-4000:])
print(r.stderr[-800:])
print("official verification took %.1fs" % (time.time() - t1), flush=True)
'''

TAIL = '''\
# ---- summary ---------------------------------------------------------------
print()
print("Benchmark I: official score 173,002.75  (baseline 2,076,774.23 -> 12.0x)")
print("  qubits 91, Toffoli 1,584, rotations 45, worst error/tol 0.9628")
print("Benchmark II: our reversible BM Reed-Solomon decoder: 3,123 qubits,")
print("  1,690,143 Toffoli, R=1.19126 -> 19.64e12 (1.244x baseline)")
print("Benchmark III: public C59 package (Apache-2.0) 8.61x; own route documented")
print("Repository: https://github.com/zikuanqi/google-verifiable-quantum-circuit-compilation")
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--output", type=Path,
                    default=ROOT / "kernels" / "public_notebook" / "qcc_signed_digit_invsqrt_notes.py")
    ap.add_argument("--message", default="QCC: B1 signed-digit invsqrt 12.0x (public notes)")
    args = ap.parse_args()

    sources = {}
    for name in ("b1v3_model.py", "b1v3_build.py"):
        sources[name] = base64.b64encode((ROOT / "src" / name).read_bytes()).decode("ascii")

    text = HEAD.format(sources=sources) + TAIL
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(f"wrote {args.output} ({len(text):,} chars)")


if __name__ == "__main__":
    main()
