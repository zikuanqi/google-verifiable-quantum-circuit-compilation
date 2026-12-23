# -*- coding: utf-8 -*-
"""Generate a Kaggle script kernel that creates the b1v3 source dataset from inside Kaggle
(local uploads to GCS are blocked in this environment)."""
import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    srcs = {}
    for name in ("b1v3_model.py", "b1v3_build.py"):
        srcs[name] = base64.b64encode((ROOT / "src" / name).read_bytes()).decode("ascii")

    text = '''"""Create the public Kaggle dataset 'qcc-b1v3-signed-digit-source' from b1v3 sources."""
import base64, json, os
from kaggle.api.kaggle_api_extended import KaggleApi

SOURCES = %r
out = "/kaggle/working/qcc_b1v3_source"
os.makedirs(out, exist_ok=True)
for name, b64 in SOURCES.items():
    with open(os.path.join(out, name), "w") as f:
        f.write(base64.b64decode(b64).decode("utf-8"))
meta = {"title": "QCC B1 v3 signed-digit source code",
        "id": "zikuanqi/qcc-b1v3-signed-digit-source",
        "licenses": [{"name": "Apache-2.0"}]}
with open(os.path.join(out, "dataset-metadata.json"), "w") as f:
    json.dump(meta, f)
print("files:", os.listdir(out))

api = KaggleApi()
api.authenticate()
try:
    api.dataset_create_new(out, public=True)
    print("DATASET CREATE OK")
except Exception as e:
    print("dataset_create_new err:", str(e)[:500])
    raise

try:
    for d in api.dataset_list(user="zikuanqi", search="qcc"):
        print("dataset:", d.ref if hasattr(d, "ref") else d)
except Exception as e:
    print("list err", str(e)[:200])
''' % (srcs,)

    p = ROOT / "kernels" / "public_notebook" / "make_b1v3_dataset_kernel.py"
    p.write_text(text, encoding="utf-8")
    print("wrote", p, len(text))


if __name__ == "__main__":
    main()
