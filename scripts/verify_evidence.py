"""Verify archived evidence without CUDA or third-party packages."""
from pathlib import Path
import csv
import hashlib
import math
from collections import Counter

root = Path(__file__).resolve().parents[1]
evidence = root / "evidence" / "Anomalib"

def rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

counts = []
for path in sorted(evidence.glob("Experiment_*/trials.csv")):
    status = Counter(row["status"] for row in rows(path))
    counts.append(status["ok"])
    print(path.parent.name, dict(status))
assert counts == [24, 27, 12, 9, 20], counts

base = evidence / "Bottle_PatchCore_Baseline_Verified"
manifest = (base / "manifest.csv").read_bytes()
n = 0
for path in evidence.rglob("predictions.csv"):
    if not (path.parent / "metrics.csv").is_file():
        continue
    data = rows(path)
    assert len(data) == 83 and len({r["image"] for r in data}) == 83, path
    assert (path.parent / "manifest.csv").read_bytes() == manifest, path
    positives = [float(r["anomaly_score"]) for r in data if r["is_anomaly"] == "1"]
    negatives = [float(r["anomaly_score"]) for r in data if r["is_anomaly"] == "0"]
    assert len(positives) == 63 and len(negatives) == 20, path
    assert all(math.isfinite(x) for x in positives + negatives)
    auc = sum((p > q) + 0.5 * (p == q) for p in positives for q in negatives) / (63 * 20)
    assert math.isclose(auc, float(rows(path.parent / "metrics.csv")[0]["image_auroc"]), abs_tol=1e-12), path
    n += 1
assert n == 93, n  # One baseline plus 92 trial records.
print(f"PASS: {n} sets of image scores and identical manifests; pixel metrics require original maps.")
manifest_file = root / "evidence" / "SHA256SUMS.csv"
if manifest_file.exists():
    for row in rows(manifest_file):
        p = root / row["path"]
        assert p.stat().st_size == int(row["bytes"]), p
        assert hashlib.sha256(p.read_bytes()).hexdigest() == row["sha256"], p
    print("PASS: all evidence file hashes.")
