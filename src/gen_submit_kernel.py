# -*- coding: utf-8 -*-
"""Generate the submission kernel: embeds builder sources (base64) and data
blobs, builds each benchmark's circuit inside Kaggle (kickmix available), packs
the zip and submits.

Config (JSON) selects what to build:
    {
      "message": "...",
      "sources": ["b1_v2_model.py", "b1_fit.py", "b1_v2_build.py"],
      "blobs": {"b3_cand.npz": "results/b3_cand.npz"},
      "benchmarks": {"invsqrt": "b1_v2", "dqi": "sample", "dfthcsos": "sample"}
    }

Usage: python src/gen_submit_kernel.py --config cfg.json
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

HEADER = '''"""Kaggle kernel: build circuits, package submission.zip, submit."""
import base64
import gzip
import os
import shutil
import zipfile

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "google-verifiable-quantum-circuit-compilation"
MESSAGE = {message!r}

SOURCES = {sources!r}
for name, b64 in SOURCES.items():
    with open(name, "w") as f:
        f.write(base64.b64decode(b64).decode("utf-8"))

BLOBS = {blobs!r}
for name, b64 in BLOBS.items():
    with open(name, "wb") as f:
        f.write(gzip.decompress(base64.b64decode(b64)))

comp = None
for root, dirs, files in os.walk("/kaggle/input/competitions"):
    if os.path.basename(root) == "google-verifiable-quantum-circuit-compilation":
        comp = root
        break
assert comp, "competition data not found"
print("competition data at:", comp)
sample = os.path.join(comp, "sample_submission")

import sys

sys.path.insert(0, os.path.join(comp, "kickmix"))
sys.path.insert(0, "/kaggle/working")

RUN = "/kaggle/working/run"
os.makedirs(os.path.join(RUN, "dfthcsos"), exist_ok=True)

submission_dir_mode = {submission_dir_mode!r}
if submission_dir_mode:
    # Copy a ready-made submission directory from a mounted dataset
    # (e.g. cosmorin/qcc-31-67947-frontier-set, Apache-2.0).
    _sd = None
    for _root, _dirs, _files in os.walk("/kaggle/input"):
        if "invsqrt.kmb" in _files and os.path.basename(_root.rstrip("/")) == "submission":
            _sd = _root
            break
    print("submission dir:", _sd)
    assert _sd, "submission dir not found under /kaggle/input"
    for _root, _dirs, _files in os.walk(_sd):
        for _f in _files:
            _rel = os.path.relpath(os.path.join(_root, _f), _sd)
            _dst = os.path.join(RUN, _rel)
            os.makedirs(os.path.dirname(_dst), exist_ok=True)
            shutil.copy(os.path.join(_root, _f), _dst)
    print("copied submission dir")

bundle_mode = {bundle_mode!r}
if bundle_mode:
    # Flat bundle layout (e.g. rdaccel/qcc-33-64372-bundle-goodpjw2008):
    # invsqrt.kmb, dqi.kmb, angle_k_*.kmb, submission.npz all in one directory.
    # Do NOT match the competition's sample_submission (it also has invsqrt.kmb
    # and dqi.kmb, but no angle_k_* files).
    print("input listing:", os.listdir("/kaggle/input") if os.path.isdir("/kaggle/input") else None)
    _bd = None
    for _root, _dirs, _files in os.walk("/kaggle/input"):
        if ("invsqrt.kmb" in _files and "dqi.kmb" in _files
                and any(_f.startswith("angle_k_") for _f in _files)):
            _bd = _root
            break
    print("bundle dir:", _bd)
    assert _bd, "flat bundle dir not found under /kaggle/input"
    for _f in os.listdir(_bd):
        _p = os.path.join(_bd, _f)
        if not os.path.isfile(_p):
            continue
        if _f in ("invsqrt.kmb", "dqi.kmb"):
            shutil.copy(_p, os.path.join(RUN, _f))
        elif _f.startswith("angle_k_") or _f == "submission.npz":
            shutil.copy(_p, os.path.join(RUN, "dfthcsos", _f))
    print("copied flat bundle")

vqcc_mode = {vqcc_mode!r}
if vqcc_mode:
    # prvsiyan/vqcc-frontier-components (2026-12-21): cheapest verified component
    # per task, in folders named invsqrt_*, dqi_*, chem_* (files zipped or not).
    import zipfile as _zf
    _got = []
    for _root, _dirs, _files in os.walk("/kaggle/input"):
        _lowd = _root.replace(chr(92), "/").lower()
        for _f in _files:
            _p = os.path.join(_root, _f)
            _low = _f.lower()
            if "invsqrt_" in _lowd and (_low.endswith(".zip") or _low.endswith("invsqrt.kmb")):
                if _low.endswith(".zip"):
                    _z = _zf.ZipFile(_p)
                    for _n in _z.namelist():
                        if os.path.basename(_n).lower() == "invsqrt.kmb":
                            with open(os.path.join(RUN, "invsqrt.kmb"), "wb") as _fh:
                                _fh.write(_z.read(_n))
                            _got.append("invsqrt.zip")
                else:
                    shutil.copy(_p, os.path.join(RUN, "invsqrt.kmb"))
                    _got.append("invsqrt.file")
            if "dqi_" in _lowd and (_low.endswith(".zip") or _low.endswith("dqi.kmb")):
                if _low.endswith(".zip"):
                    _z = _zf.ZipFile(_p)
                    for _n in _z.namelist():
                        if os.path.basename(_n).lower() == "dqi.kmb":
                            with open(os.path.join(RUN, "dqi.kmb"), "wb") as _fh:
                                _fh.write(_z.read(_n))
                            _got.append("dqi.zip")
                else:
                    shutil.copy(_p, os.path.join(RUN, "dqi.kmb"))
                    _got.append("dqi.file")
            if "chem_" in _lowd and (_low.endswith(".zip") or _low.endswith(".kmb") or _low.endswith(".npz")):
                if _low.endswith(".zip"):
                    _z = _zf.ZipFile(_p)
                    for _n in _z.namelist():
                        _b = os.path.basename(_n).lower()
                        if _b.startswith("angle_k_") or _b == "submission.npz":
                            with open(os.path.join(RUN, "dfthcsos", _b), "wb") as _fh:
                                _fh.write(_z.read(_n))
                            _got.append("chem.zip")
                elif _low.startswith("angle_k_") or _low == "submission.npz":
                    shutil.copy(_p, os.path.join(RUN, "dfthcsos", _low))
                    _got.append("chem.file")
    print("vqcc got:", len(_got), sorted(set(_got)))
    assert "invsqrt" in " ".join(_got) and "dqi" in " ".join(_got) and "chem" in " ".join(_got), "vqcc components missing"

invsqrt_mode = {invsqrt_mode!r}
if invsqrt_mode == "b1_v2":
    import b1_v2_build
    import b1_v2_model
    prec = b1_v2_model.V2Precision(K=32, degree=2, coef_bits=17, delta_bits=12,
                                   square_bits=28, product_bits=28, result_bits=28)
    circuit = b1_v2_build.build_v2_circuit(10, prec)
    circuit.to_file(os.path.join(RUN, "invsqrt.kmb"), format="kmb")
    st = circuit.operation_statistics()
    print(f"invsqrt: {{st.num_toffoli_like}} Toffolis, {{circuit.num_qubits}} qubits")
elif invsqrt_mode == "b1_v3":
    import b1v3_build
    import b1v3_model as v3m
    cfg = v3m.V3Cfg(f2={f2}, f1={f1}, fyr={fyr}, gy={gy}, drop2={drop2})
    print("fitting coefficients ...")
    tabs, _ = v3m.fit_all(cfg)
    lay = v3m.make_layout(cfg, tabs)
    circuit = b1v3_build.build_v3_circuit(cfg, tabs, lay)
    circuit.to_file(os.path.join(RUN, "invsqrt.kmb"), format="kmb")
    st = circuit.operation_statistics()
    print(f"invsqrt: {{st.num_toffoli_like}} Toffolis, {{circuit.num_qubits}} qubits")
elif invsqrt_mode == "dataset":
    _src = None
    for _root, _dirs, _files in os.walk("/kaggle/input"):
        if "invsqrt.kmb" in _files and _root.replace(chr(92), "/").endswith("circuits"):
            _src = os.path.join(_root, "invsqrt.kmb")
            break
    print("invsqrt dataset:", _src)
    assert _src, "invsqrt.kmb not found in dataset"
    shutil.copy(_src, os.path.join(RUN, "invsqrt.kmb"))
    print("invsqrt: dataset")
elif invsqrt_mode == "submission_dir":
    print("invsqrt: from submission dir")
else:
    shutil.copy(os.path.join(sample, "invsqrt.kmb"), os.path.join(RUN, "invsqrt.kmb"))
    print("invsqrt: sample")

dqi_mode = {dqi_mode!r}
if dqi_mode == "b2":
    import b2_build
    print("building dqi decoder ...")
    circuit = b2_build.build_circuit()
    circuit.to_file(os.path.join(RUN, "dqi.kmb"), format="kmb")
    st = circuit.operation_statistics()
    print(f"dqi: {{st.num_toffoli_like}} Toffolis, {{circuit.num_qubits}} qubits")
elif dqi_mode == "dataset":
    _src = None
    for _root, _dirs, _files in os.walk("/kaggle/input"):
        if "dqi.kmb" in _files and _root.replace(chr(92), "/").endswith("circuits"):
            _src = os.path.join(_root, "dqi.kmb")
            break
    print("dqi dataset:", _src)
    assert _src, "dqi.kmb not found in dataset"
    shutil.copy(_src, os.path.join(RUN, "dqi.kmb"))
    print("dqi: dataset")
elif dqi_mode == "submission_dir":
    print("dqi: from submission dir")
else:
    shutil.copy(os.path.join(sample, "dqi.kmb"), os.path.join(RUN, "dqi.kmb"))
    print("dqi: sample")

dfthcsos_mode = {dfthcsos_mode!r}
if dfthcsos_mode == "blob":
    import numpy as np
    import b3_angle_build
    fact = np.load("b3_cand.npz", allow_pickle=False)
    np.savez(os.path.join(RUN, "dfthcsos", "submission.npz"),
             **{{k: fact[k] for k in ("U", "W", "H2_I", "H1_I", "Hsym_lower", "tree_edges")}})
    b3_angle_build.build_family(fact, os.path.join(RUN, "dfthcsos"))
    print("dfthcsos: built from blob")
elif dfthcsos_mode == "c59":
    # Public B3 package from the mounted dataset mrmeows/qcc-1375-open-circuits
    # (Apache-2.0): sources/dfthcsos_8p6121_C59_submission/dfthcsos/* (19 angle
    # circuits + submission.npz). Verified locally: lambda_eff 47.635, T 19,337,
    # Q 423 -> 8.61x baseline.
    import zipfile as _zf
    print("input listing:", os.listdir("/kaggle/input") if os.path.isdir("/kaggle/input") else None)
    src_dir = None
    zpath = None
    for _root, _dirs, _files in os.walk("/kaggle/input"):
        if _root.replace(chr(92), "/").endswith("dfthcsos_8p6121_C59_submission/dfthcsos"):
            src_dir = _root
            break
        for _f in _files:
            if _f == "qcc-1375-open-circuits.zip":
                zpath = os.path.join(_root, _f)
    print("c59 src_dir:", src_dir, "zip:", zpath)
    n_done = 0
    if src_dir:
        for _f in os.listdir(src_dir):
            _sp = os.path.join(src_dir, _f)
            if os.path.isfile(_sp):
                shutil.copy(_sp, os.path.join(RUN, "dfthcsos", _f))
                n_done += 1
    elif zpath:
        prefix = "sources/dfthcsos_8p6121_C59_submission/dfthcsos/"
        _z = _zf.ZipFile(zpath)
        for _n in _z.namelist():
            if _n.startswith(prefix) and not _n.endswith("/"):
                _out = os.path.join(RUN, "dfthcsos", os.path.basename(_n))
                with open(_out, "wb") as _fh:
                    _fh.write(_z.read(_n))
                n_done += 1
    assert n_done > 0, "c59 files not found under /kaggle/input"
    print("dfthcsos: c59 from dataset, files:", n_done)
elif dfthcsos_mode == "submission_dir":
    print("dfthcsos: from submission dir")
else:
    for f in os.listdir(os.path.join(sample, "dfthcsos")):
        shutil.copy(os.path.join(sample, "dfthcsos", f),
                    os.path.join(RUN, "dfthcsos", f))
    print("dfthcsos: sample")

zip_path = "/kaggle/working/submission.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for root, dirs, files in os.walk(RUN):
        for f in files:
            full = os.path.join(root, f)
            zf.write(full, arcname=os.path.relpath(full, RUN))
print("zip entries:", len(zipfile.ZipFile(zip_path).namelist()))

api = KaggleApi()
api.authenticate()
api.competition_submit(zip_path, MESSAGE, COMP)
print("SUBMITTED OK")
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("-o", "--output", type=Path,
                    default=ROOT / "kernels" / "submit_helper" / "submit_helper.py")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))

    sources = {}
    for name in cfg.get("sources", []):
        sources[name] = base64.b64encode((ROOT / "src" / name).read_bytes()).decode("ascii")
    blobs = {}
    for name, path in cfg.get("blobs", {}).items():
        data = (ROOT / path).read_bytes()
        blobs[name] = base64.b64encode(gzip.compress(data, 9)).decode("ascii")

    bench = cfg.get("benchmarks", {})
    text = HEADER.format(
        message=cfg.get("message", "submission"),
        sources=sources,
        blobs=blobs,
        invsqrt_mode=bench.get("invsqrt", "sample"),
        dqi_mode=bench.get("dqi", "sample"),
        dfthcsos_mode=bench.get("dfthcsos", "sample"),
        submission_dir_mode=cfg.get("submission_dir", False),
        bundle_mode=cfg.get("bundle", False),
        vqcc_mode=cfg.get("vqcc", False),
        f2=cfg.get("b1_v3", {}).get("f2", 8),
        f1=cfg.get("b1_v3", {}).get("f1", 19),
        fyr=cfg.get("b1_v3", {}).get("fyr", 27),
        gy=cfg.get("b1_v3", {}).get("gy", 1),
        drop2=tuple(cfg.get("b1_v3", {}).get("drop2", [5])),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(f"wrote {args.output} ({len(text):,} chars; {len(sources)} sources, {len(blobs)} blobs)")


if __name__ == "__main__":
    main()
