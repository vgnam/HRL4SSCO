"""Summarize fixed-checkpoint WS results, including how often the option matters."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "experiments/runs/ws_routing_42"


def save(path, rows):
    with path.open('w', newline='', encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(task):
    folder = RUN / task
    rows = json.loads((folder / "test.json").read_text())
    group = "family" if task == "dsirp" else "instance"
    days = [d for row in rows for d in row["days"]]
    if task == "dsirp":
        checks = json.loads((folder / "julia_replay.json").read_text())
        native = {x["instance"]:x for x in checks}
        assert len(rows) == len(native) == 30
        assert all(abs(native[x["instance"]]["cost"]-x["cost"]) < 1e-7 for x in rows)
        skipped = (ROOT/"tmp/ws_dsirp_data/missing_mean_demand.txt").read_text().splitlines()
        assert len(skipped) == 10
        (folder / "skipped.txt").write_text("\n".join(skipped)+"\n", encoding="utf-8")
        print("DSIRP max native difference", max(x["max_abs_error"] for x in checks))
        print("Selections", Counter((d["k"], d["feasible_k"]) for d in days))
    else:
        assert len(rows) == len({(r["instance"],r["seed"]) for r in rows}) == 60
        assert all(d["served"] == d["k"] + d["required"] and
                   d["active"] == d["feasible_k"] + d["required"] for d in days)
        print("DDWP requests", sum(d["served"] for d in days), "max seconds", max(d["seconds"] for d in days))
        print("mandatory", sum(d["required"] for d in days), "early", sum(d["k"] for d in days))
    stats = []
    for key in ["all", *sorted({r[group] for r in rows})]:
        subset = [r for r in rows if key == "all" or r[group] == key]
        costs = [r["cost"] for r in subset]
        item = dict(task=task, group=key, episodes=len(subset), mean_cost=mean(costs),
                    sample_sd=stdev(costs))
        for metric in ("holding", "shortage", "travel", "fill_rate", "served", "routes"):
            if metric in rows[0]:
                item["mean_"+metric] = mean(r[metric] for r in subset)
        if key == "all":
            print(item)
        stats.append(item)
    save(folder / "summary.csv", stats)
    options = []
    for t in [-1, *range(len(rows[0]["days"]))]:
        data = days if t == -1 else [r["days"][t] for r in rows]
        item = dict(period="all" if t == -1 else t+1, decisions=len(data),
                    no_choice=sum(d["feasible_k"] == 0 for d in data),
                    none=sum(d["k"] == 0 < d["feasible_k"] for d in data),
                    partial=sum(0 < d["k"] < d["feasible_k"] for d in data),
                    maximum=sum(d["k"] == d["feasible_k"] > 0 for d in data),
                    mean_k=mean(d["k"] for d in data),
                    mean_feasible_k=mean(d["feasible_k"] for d in data))
        assert sum(item[k] for k in ["no_choice","none","partial","maximum"]) == len(data)
        if t == -1:
            print(item)
        options.append(item)
    save(folder / "options.csv", options)


if __name__ == "__main__":
    for task in ("dsirp", "ddwp"):
        if (RUN / task / "test.json").exists():
            report(task)
