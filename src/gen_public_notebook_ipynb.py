# -*- coding: utf-8 -*-
"""Build the ipynb version of the public QCC solution notebook.

Same content as the script kernel, but split into markdown + code cells so
Kaggle renders it like a normal notebook.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(src: str):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def code(src: str):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}


def main():
    srcs = {}
    for name in ("b1v3_model.py", "b1v3_build.py"):
        srcs[name] = base64.b64encode((ROOT / "src" / name).read_bytes()).decode("ascii")

    intro = """# QCC · Benchmark I — signed-digit 1/√x circuit (12.0× baseline)

Public solution notes for the Kaggle competition
**Google Quantum AI — Verifiable Quantum Circuit Compilation**.

This notebook **rebuilds our final Benchmark I circuit** — a centered *signed-digit*
quadratic-Horner phase circuit for 1/√x — and runs the **official invsqrt verifier**
on it (200,540,928 shots) to produce the official score.

| | |
|---|---|
| Official score | **173,002.75** (baseline 2,076,774.23 → **12.0×**) |
| Qubits | 91 |
| Toffoli | 1,584 |
| Rotations | 45 |
| Worst error / tolerance | 0.9628 |

The two source modules live in the attached public Kaggle dataset
**zikuanqi/qcc-b1v3-signed-digit-source** (`b1v3_model.py`, `b1v3_build.py`).
The coefficient tables are fitted at run time (about 45 s). Full repository
(B2 Reed–Solomon BM decoder 1.244×, B3 studies, submission pipeline, write-ups):
https://github.com/zikuanqi/google-verifiable-quantum-circuit-compilation
"""

    method = """## Method

1. **Normalization** — a barrel shift `s = 21 − floor(log2 x)` brings x into
   `[2^21, 2^22)`. The parity `e = s & 1` selects one of two coefficient tables,
   and the top 7 bits of the normalized value pick one of **128 segments**.
2. **Centered signed digits** — the low 14 bits are read as
   `sig_i = 2·bit_i − 1` (a ±1 "sign digit" representation), so a multiplication
   by the residual is a *conditional add/subtract* only — no general multiplier.
3. **Quadratic Horner** — per segment, `1/√M ≈ K2·sig² + K1·sig + K0`, with
   −\u200bcoefficients from a weighted minimax fit on the *exact reachable domain*
   (integer search). Evaluation: `r = K1·sig + K2`, then `y = K0 + r·sig`
   (two conditional add/sub).
4. **Coefficient lookup** — one kickmix QROM loads K2/K1/K0 for the selected
   segment; the high words are uncomputed early (measurement-based uncompute).
5. **Phase** — the residual phase is applied with Z_POW under the remaining
   error budget; everything else is uncomputed exactly (kickmix MBU).
6. **Verification** — the official invsqrt verifier checks all 200,540,928 shots
   (64 per x, x ∈ [1, 3,133,452]) against the tolerance 2⁻²⁴/√x.
"""

    setup = """import os, sys, time, subprocess

# The B1 v3 sources are in the attached public Kaggle dataset
#   zikuanqi/qcc-b1v3-signed-digit-source  ->  b1v3_model.py, b1v3_build.py
src_dir = None
for root, dirs, files in os.walk("/kaggle/input"):
    if "b1v3_model.py" in files and "b1v3_build.py" in files:
        src_dir = root
        break
print("source dir:", src_dir, flush=True)
assert src_dir, "b1v3 source dataset not attached"
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)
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
print("source path and kickmix path added")
"""

    build = """import b1v3_model as v3m
import b1v3_build

cfg = v3m.V3Cfg(f2=8, f1=19, fyr=27, gy=1, drop2=(5,))
print("fitting 256 coefficient rows (128 segments x 2 parities) ...", flush=True)
t0 = time.time()
tabs, _ = v3m.fit_all(cfg)
lay = v3m.make_layout(cfg, tabs)
circuit = b1v3_build.build_v3_circuit(cfg, tabs, lay)
circuit.to_file("invsqrt.kmb", format="kmb")
st = circuit.operation_statistics()
print("built invsqrt.kmb: %d qubits, %s Toffoli-like, %d ops  (%.1fs)"
      % (circuit.num_qubits, f"{int(st.num_toffoli_like):,}", len(circuit), time.time() - t0), flush=True)
"""

    verify = """env = dict(os.environ)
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
"""

    outro = """## Result

The official invsqrt verifier returns **PASS**:

- **score = 173,002.75** (baseline 2,076,774.23 → **12.0×**)
- 91 qubits, 1,584 Toffoli-equivalent 1,901.13, 45 rotations
- 200,540,928 shots verified, worst error / tolerance **0.9628**
  (worst x = 1,034,666)
- circuit sha256 `ee3bf648…f06496a`

Other benchmarks of our project: B2 (reversible Berlekamp–Massey Reed–Solomon
decoder: 3,123 qubits, 1,690,143 Toffoli, R = 1.19126 → 1.244× baseline) and
B3 studies. Full code and write-ups:
https://github.com/zikuanqi/google-verifiable-quantum-circuit-compilation
"""

    nb = {
        "cells": [md(intro), md(method), code(setup), code(build), code(verify), md(outro)],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }

    out = ROOT / "kernels" / "public_notebook" / "qcc_signed_digit_invsqrt_notes.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
