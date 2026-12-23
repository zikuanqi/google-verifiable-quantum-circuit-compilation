# -*- coding: utf-8 -*-
import json
from pathlib import Path

p = Path("kernels/public_notebook/push_nb/kernel-metadata.json")
d = json.loads(p.read_text(encoding="utf-8"))
d["id"] = "zikuanqi/qcc-b1-signed-digit-invsqrt-12x-rebuild-verify"
d["dataset_sources"] = ["zikuanqi/qcc-b1v3-signed-digit-source"]
p.write_text(json.dumps(d, indent=1), encoding="utf-8")
print(json.dumps(d, indent=1))
