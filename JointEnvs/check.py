"""Does buying reports pay? Paired arms under an exact posterior and one planner.

keep     never monitors and keeps the cash
withheld pays for monitoring but never sees a report
seen     pays for monitoring and uses the reports
free     receives every report of its own sites at no cost
rush     like keep, but spends as early as the planner can
oracle   knows the hidden law and state, never monitors

select=first buys only on day one, at every site. select=half buys daily at the more
uncertain half of the sites. free covers every site daily, whatever the select rule.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from .stock import StockConfig, StockEnv, StockFilter, plan_stock
from .treatment import TreatmentConfig, TreatmentEnv, TreatmentFilter, plan_treatment

BASE = {"stock": StockConfig(), "treatment": TreatmentConfig()}
# The second variant leaves less for a paid report to reveal.
VARIANTS = {"stock": {"zone": {}, "store": dict(scope="store")},
            "treatment": {"report10": {}, "report50": dict(reporting=.5)}}
BUDGETS = {"stock": (40, 80), "treatment": (36, 72)}
PRICES = (.1, .25, .5)
ARMS = ("keep", "rush", "free", "oracle")
SELECT = ("first", "half")


def make(task, cfg, seed):
    if task == "stock":
        env = StockEnv(cfg, seed)
        return env, StockFilter(cfg, env.group)
    env = TreatmentEnv(cfg, seed)
    return env, TreatmentFilter(cfg, env.group, env.adj)


def decide(task, env, filt, limit, oracle):
    """The intervention, and each site's uncertainty used to rank monitors."""
    cfg = env.cfg
    law, level = filt.posterior()
    if oracle:
        law = np.eye(law.shape[1])[env._law]
        level = np.eye(level.shape[-1])[env._level]
        if task == "treatment":
            level = np.repeat(level[:, None], law.shape[1], 1)
    if task == "stock":
        action = plan_stock(cfg, env.zone, level, limit)
        marginal = level
    else:
        action = plan_treatment(cfg, env.group, env.adj, law, level, env.days_left, limit)
        marginal = (law[env.group][..., None]*level).sum(1)
    h = -(marginal*np.log(marginal.clip(1e-12))).sum(1)
    if task == "treatment":
        h = env.adj @ h
    return action, sorted(action, key=lambda i: (-h[i], i))


def play(task, cfg, seed, arm, select="first"):
    if arm == "free":
        cfg = replace(cfg, price=0.)
    env, filt = make(task, cfg, seed)
    total, bought = 0., 0
    while env.days_left:
        cash = float(env.remaining)
        limit = cash if arm == "rush" else cash/env.days_left
        # Round the daily pace up to one feasible intervention.
        limit = min(cash, max(limit, cfg.min_cost))
        action, ranked = decide(task, env, filt, limit, arm == "oracle")
        monitors = []
        if arm in ("seen", "withheld", "free") and env.days_left > 1 and (
                arm == "free" or select == "half" or env.day == 0):
            room = cash-float(env.cost(action))-cfg.min_cost       # keep one later action
            count = len(ranked) if select == "first" or arm == "free" else (len(ranked)+1)//2
            if cfg.price:
                count = min(count, max(0, int((room+1e-9)/cfg.price)))
            monitors = ranked[:count]
        record, reward, _ = env.step(action, monitors, reveal=arm != "withheld")
        filt.update(record)
        total += reward
        bought += len(monitors)
    return total, bought


def job(args):
    task, variant, budget, first, count = args
    cfg, rows = replace(BASE[task], budget=budget, **VARIANTS[task][variant]), []
    task_id = f"{task}-{variant}"
    for seed in range(first, first+count):
        for arm in ARMS:
            rows.append((task_id, budget, "", "", arm, seed, *play(task, cfg, seed, arm)))
        for price in PRICES:
            for select in SELECT:
                for arm in ("withheld", "seen"):
                    rows.append((task_id, budget, price, select, arm, seed,
                                 *play(task, replace(cfg, price=price), seed, arm, select)))
    return rows


def interval(x, rng):
    means = x[rng.integers(len(x), size=(4000, len(x)))].mean(1)
    return x.mean(), *np.percentile(means, (2.5, 97.5))


def summarize(rows):
    data = {}
    for task, budget, price, select, arm, seed, score, bought in rows:
        data.setdefault((task, budget, price, select, arm), []).append((seed, score, bought))
    data = {k: np.array(sorted(v), float) for k, v in data.items()}
    rng, out = np.random.default_rng(0), []
    for (task, budget, price, select, arm), v in data.items():
        keep = data[task, budget, "", "", "keep"]
        assert (v[:, 0] == keep[:, 0]).all()
        row = dict(task=task, budget=budget, price=price, select=select, arm=arm,
                   episodes=len(v), mean=v[:, 1].mean(), bought=v[:, 2].mean())
        for name, ref in (("vs_keep", keep),
                          ("vs_withheld", data.get((task, budget, price, select, "withheld")))):
            if ref is not None and (name == "vs_keep" or arm == "seen"):
                m, lo, hi = interval(v[:, 1]-ref[:, 1], rng)
                row.update({name: m, name+"_lo": lo, name+"_hi": hi})
        out.append(row)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=700000)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--out", type=Path, default=Path("results/joint_envs"))
    a = p.parse_args()
    size = 20
    jobs = [(t, v, b, a.seed+i, min(size, a.episodes-i)) for t in BASE for v in VARIANTS[t]
            for b in BUDGETS[t]
            for i in range(0, a.episodes, size)]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = [r for part in pool.map(job, jobs) for r in part]
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out/"episodes.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow("task budget price select arm seed reward bought".split())
        w.writerows(rows)
    table = summarize(rows)
    fields = list(max(table, key=len))
    with (a.out/"summary.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(table)
    for r in table:
        text = "{task:18} K={budget:<3} price={price!s:4} {select:5} {arm:8} {mean:8.1f} n={bought:4.1f}".format(**r)
        for k in ("vs_keep", "vs_withheld"):
            if k in r:
                text += f"  {k} {r[k]:+6.2f} [{r[k+'_lo']:+.2f},{r[k+'_hi']:+.2f}]"
        print(text)


if __name__ == "__main__":
    main()
