"""Verify the paired test diagnostics in Methodology.typ from saved predictions."""
import csv
from pathlib import Path
from collections import Counter

path = Path(__file__).parent / "runs" / "inverse" / "predictions.csv"
with path.open(encoding="utf-8", newline="") as f:
    rows = [r for r in csv.DictReader(f) if r["model"] == "shared" and r["mask"] == "ban"]

def paired(epsilon):
    subset = [r for r in rows if float(r["eps"]) == epsilon]
    index = {(int(r["seed"]), int(r["graph"]), int(r["day"])): r for r in subset}
    assert len(index) == len(subset) == 297
    assert len({g for _, g, _ in index}) == 61
    assert all(g % 3 == 0 for _, g, _ in index)
    successes = Counter(seed for (seed, _, _), r in index.items() if int(r["success"]))
    feasible = Counter(seed for (seed, _, _), r in index.items() if int(r["feasible"]))
    assert feasible == {seed: (8 if epsilon == .5 else 28) for seed in (41, 42, 43)}
    print(epsilon, "successes", dict(successes), "feasible", dict(feasible))
    return index

strict, relaxed = paired(.5), paired(1.)
assert strict.keys() == relaxed.keys()
changes = sum((strict[k]["a"], strict[k]["b"]) != (relaxed[k]["a"], relaxed[k]["b"])
              for k in strict)
print("Changes in selected pair", changes, "/", len(strict))
assert changes == 0
