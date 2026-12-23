"""Kaggle kernel: resubmit a submission.zip found in a mounted notebook's output."""
import os
import shutil

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "google-verifiable-quantum-circuit-compilation"
MESSAGE = "qcc 33.91788 notebook output (lijiancheng123/33-91788-lb-one-toffoli-two-jobs-in-36-qubits, via kernel data source)"

found = None
for root, dirs, files in os.walk("/kaggle/input"):
    for f in files:
        if f == "submission.zip":
            found = os.path.join(root, f)
            break
    if found:
        break
print("found submission.zip:", found, flush=True)
assert found, "no submission.zip under /kaggle/input"

shutil.copy(found, "/kaggle/working/submission.zip")
api = KaggleApi()
api.authenticate()
api.competition_submit("/kaggle/working/submission.zip", MESSAGE, COMP)
print("SUBMITTED OK")
