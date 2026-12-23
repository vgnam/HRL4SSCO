"""Run from the SSCO root. One final WS checkpoint per task, no test-time tuning."""
import argparse
import csv
import json
from time import perf_counter

import numpy as np
import torch
from agent import ROOT, WS


def write_csv(path, rows):
    with path.open('w', newline='', encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["dsirp", "ddwp"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--check", action="store_true", help="Re-evaluate the saved policy and compare with test.json")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.task == "dsirp":
        import inventory_task as task
    else:
        import wave_task as task
    out = ROOT / "experiments/runs" / f"ws_routing_{args.seed}" / args.task
    out.mkdir(exist_ok=True, parents=True)
    model = WS(task.FEATURES, args.seed)
    saved = out / "ws_option.pt"
    start = perf_counter()
    if not args.check:
        rng = np.random.default_rng(args.seed)
        episodes = task.training(rng, 200)
        history = []
        for i in range(20):
            phase = "sleep" if i < 10 else "wake"
            metrics = np.mean([model.run(next(episodes), phase) for _ in range(10)], axis=0)
            assert np.isfinite(metrics).all()
            row = dict(epoch=i+1, phase=phase, cost=metrics[0], high_mse=metrics[1],
                       low_mse=metrics[2], k=metrics[3], elapsed_s=round(perf_counter()-start,2))
            history.append(row)
            write_csv(out / "training.csv", history)
            print(args.task, i+1, phase, np.round(metrics,4), row["elapsed_s"], flush=True)
        torch.save(dict(high=model.high.state_dict(), low=model.low.state_dict(),
                        seed=args.seed, steps=model.steps, task=args.task, epochs=20), saved)

    ckpt = torch.load(saved, map_location="cpu", weights_only=True)
    model.high.load_state_dict(ckpt["high"])
    model.low.load_state_dict(ckpt["low"])
    model.high.eval()
    model.low.eval()
    rows = []
    for env in task.testing():
        rows.append(model.run(env, "test"))
        if len(rows) % 10 == 0:
            print("tested", len(rows), "mean cost", np.mean([r["cost"] for r in rows]), flush=True)
    assert len(rows) == (60 if args.task == "ddwp" else 30)
    if args.task == "ddwp":
        task.replay(rows)
        print("All DDWP routes revalidated by original Environment.step")
    path = out / "test.json"
    if args.check:
        stored = json.loads(path.read_text())
        for group in (rows, stored):
            for row in group:
                for day in row["days"]:
                    day.pop("seconds", None)
        assert stored == rows
        print("Identical actions and costs from checkpoint")
        return
    path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    write_csv(out / "test.csv", [{k:v for k,v in r.items() if k != "days"} for r in rows])
    print("Done", args.task, "elapsed", round(perf_counter()-start, 2))


if __name__ == "__main__":
    main()
