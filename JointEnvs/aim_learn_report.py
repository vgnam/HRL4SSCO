"""Table of an aim_learn run: mean return and paired differences to the untrained heuristic.

Intervals are a 95% bootstrap that resamples training seeds and test instances together,
so they cover both sources of noise. Usage: python -m JointEnvs.aim_learn_report --out DIR
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read(path):
    with Path(path).open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def matrix(rows, method, which, count):
    """Returns of one method on instances 0..count-1. Refuses missing or repeated rows."""
    found = [(int(r["episode"]), float(r["reward"])) for r in rows if r["method"] == method and r["set"] == which]
    out = dict(found)
    if len(found) != count or set(out) != set(range(count)):
        raise ValueError(f"{method}: expected instances 0..{count-1} exactly once, got {len(found)} rows")
    return np.array([out[i] for i in range(count)])


def interval(diff, rng, draws=4000):
    """diff[seed, instance]"""
    s, n = diff.shape
    a, b = rng.integers(s, size=(draws, s)), rng.integers(n, size=(draws, n))
    means = np.array([diff[i][:, j].mean() for i, j in zip(a, b)])
    return np.quantile(means, [.025, .975])


def report(folder, which="new"):
    rng, table = np.random.default_rng(0), []
    for cell in sorted(p for p in Path(folder).iterdir() if (p/"references.csv").exists()):
        runs = sorted(cell.glob("s*/test.csv"))
        meta = json.loads((runs[0].parent/"config.json").read_text(encoding="utf8"))
        count = meta["tests"] if which == "new" else meta["old"]
        if not count:
            continue
        refs, tests = read(cell/"references.csv"), [read(p) for p in runs]
        get = {m: matrix(refs, m, which, count)[None] for m in dict.fromkeys(r["method"] for r in refs)}
        for m in dict.fromkeys(r["method"] for r in tests[0]):
            get[m] = np.stack([matrix(t, m, which, count) for t in tests])
        for m, v in get.items():
            row = dict(cell=cell.name, set=which, method=m, seeds=len(v), instances=count, mean=round(v.mean(), 2))
            for name, base in (("heuristic", get["heuristic"]), ("no-buy", get["no-buy"])):
                low, high = interval(v-base, rng)
                row |= {f"vs {name}": round((v-base).mean(), 2), f"{name} low": round(low, 2),
                        f"{name} high": round(high, 2)}
            mine = [r for t in tests for r in t if r["method"] == m and r["set"] == which]
            row["monitors"] = round(np.mean([float(r["monitors"]) for r in mine]), 2) if mine else 0
            row["seeds above heuristic"] = int(((v-get["heuristic"]).mean(1) > 0).sum())
            table.append(row)
    return table


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/aim_learn"))
    a = p.parse_args(argv)
    table = report(a.out)+report(a.out, "old")
    with (a.out/"summary.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)
    for r in table:
        print(f"{r['cell']} {r['set']} {r['method']:14s} {r['mean']:7.1f}  vs heuristic {r['vs heuristic']:+6.1f} "
              f"[{r['heuristic low']:+.1f}, {r['heuristic high']:+.1f}]  vs no-buy {r['vs no-buy']:+6.2f} "
              f"[{r['no-buy low']:+.2f}, {r['no-buy high']:+.2f}]  M={r['monitors']:.2f} "
              f"seeds {r['seeds above heuristic']}/{r['seeds']}")


if __name__ == "__main__":
    main()
