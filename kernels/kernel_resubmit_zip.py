"""Kaggle kernel: resubmit a submission.zip found in a mounted notebook's output."""
import os
import shutil

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "google-verifiable-quantum-circuit-compilation"
MESSAGE = "qcc 34.02963 notebook output (dosssi4nzk/how-to-hit-34-02963-verified-quantum-portfolio, via kernel data source)"
TARGET = "34-02963"

print("input listing:", os.listdir("/kaggle/input") if os.path.isdir("/kaggle/input") else None, flush=True)

found = None
for root, dirs, files in os.walk("/kaggle/input"):
    if "submission.zip" in files and TARGET in root:
        found = os.path.join(root, "submission.zip")
        break
if found is None:
    for root, dirs, files in os.walk("/kaggle/input"):
        if "submission.zip" in files:
            found = os.path.join(root, "submission.zip")
            break
print("found submission.zip:", found, flush=True)
assert found, "no submission.zip under /kaggle/input"

shutil.copy(found, "/kaggle/working/submission.zip")
api = KaggleApi()
api.authenticate()
api.competition_submit("/kaggle/working/submission.zip", MESSAGE, COMP)
print("SUBMITTED OK")




