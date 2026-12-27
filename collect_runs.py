"""Convert fresh runs into a separate data tree for compare.py."""
from pathlib import Path
import csv
import shutil
import sys
import torch

code = Path(__file__).resolve().parent / "code"
results = code / "results"
target = Path(sys.argv[1]).resolve()
target.mkdir(parents=True, exist_ok=False)
recall = target / "recall"
recall.mkdir()
methods = ["BP", "CBP", "FFT-BP", "FFT-CBP", "Phase-BP", "Amplitude-BP"]
for seed in ("42", "43", "44"):
    (target / seed).mkdir()
    for method in methods:
        shutil.copyfile(code / seed / (method + ".csv"), target / seed / (method + ".csv"))


def merge(name, files):
    with (recall / name).open("w", newline="") as out:
        writer = csv.writer(out)
        for i, path in enumerate(files):
            with path.open() as f:
                rows = csv.reader(f)
                header = next(rows)
                if i == 0:
                    writer.writerow(header)
                writer.writerows(rows)


merge("frozen.csv", [results / d / "frozen.csv" for d in ("recall", "norm", "ro")])
merge("relearn.csv", [results / "recall" / (m + ".csv") for m in methods] +
      [results / "norm/Norm-BP.csv", results / "ro/RO-Phase-BP.csv"])
with (recall / "training.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["method", "task", "correct42", "correct43", "correct44", "max_error", "seconds"])
    for d, label in [("norm", "Norm-BP"), ("ro", "RO-Phase-BP")]:
        state = torch.load(results / d / "state.pt", weights_only=True, map_location="cpu")
        assert state["task"] == 100
        for row in state["records"]:
            writer.writerow([label, *row])
