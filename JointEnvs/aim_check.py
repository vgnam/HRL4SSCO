"""Is a report worth buying in AIM? Bayes and public heuristics only, nothing is trained.

Money is split over the first days by a fixed schedule. Every arm uses the same seeds on
day one, and monitors the seeds of every day except the last spending day.
now       the public score heuristic spends everything on day one
now-bayes the Bayes planner spends everything on day one
keep      splits the money, learns only from public adoptions
free      also gets every report of its own seeds at no cost
oracle    knows every threshold and chance after day one, a ceiling for any report
hidden    pays for reports that are withheld
seen      pays for reports and uses them
h-*       the same arms for a heuristic that knows no model family
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from .aim import AimConfig, AimEnv, AimFilter, PERSONAL, SHARED

VARIANTS = {"shared": dict(mixes=SHARED), "personal": dict(mixes=PERSONAL),
            "wide": dict(mixes=PERSONAL, thresholds=(2, 4, 7))}
CELLS = {"T20K10": (20, 10), "T20K25": (20, 25), "T10K25": (10, 25), "T20K50": (20, 50)}
PLANS = {"80/20": (.8, .2), "60/40": (.6, .4), "60/20/20": (.6, .2, .2)}
SAMPLES = 48


class Planner:
    """Several greedy proposals, compared by simulations from the current posterior."""
    def __init__(self, env, seed):
        self.cfg, self.adj, self.group = env.cfg, env.adj, env.group
        self.sparse = csr_matrix(self.adj.astype(np.float32))
        self.near = [np.flatnonzero(row) for row in self.adj]
        self.degree = self.adj.sum(1)
        self.seed = seed

    def exposure(self, active):
        return np.asarray(self.sparse @ active.astype(np.float32)).round().astype(int)

    def ranked(self, active, size, weight=None):
        """Public heuristic: neighbors still to win, each divided by its degree."""
        w = np.where(active, 0., 1/self.degree)*(1. if weight is None else weight)
        s = np.where(active, -np.inf, np.round(self.sparse @ w, 9))
        return np.argsort(-s, kind="stable")[:size]

    def greedy(self, active, size, value):
        return np.sort(self.greedy_order(active, size, value))

    def greedy_order(self, active, size, value):
        """value[v, e] is what person v is worth with e active neighbors. Every prefix is greedy too."""
        on, e, rows = active.copy(), self.exposure(active), np.arange(len(active))
        step = np.where(on, 0., value[rows, e+1]-value[rows, e])
        score, order = self.sparse @ step, []
        for _ in range(size):
            total = np.where(on, -np.inf, score+1-value[rows, e])
            v = int(total.argmax())
            on[v] = True
            order.append(v)
            changed = np.append(self.near[v], v)
            e[self.near[v]] += 1
            new = np.where(on[changed], 0., value[changed, e[changed]+1]-value[changed, e[changed]])
            for u, d in zip(changed, new-step[changed]):
                if d:
                    score[self.near[u]] += d
            step[changed] = new
        return np.array(order, int)

    def simulate(self, active, options, law, level, days):
        """Mean final adoption of each option under shared posterior draws and noise."""
        cfg, n, b = self.cfg, len(active), SAMPLES
        # The same draws for every arm on the same day.
        rng = np.random.default_rng([self.seed, 991, days])
        flat = law.reshape(len(law), -1).cumsum(1)
        pick = np.minimum((rng.random((b, len(law), 1)) >= flat).sum(2), flat.shape[1]-1)
        mix, chance = np.divmod(pick[:, self.group], len(cfg.chances))
        cut = level[np.arange(n), mix, chance].cumsum(2)
        lv = np.minimum((rng.random((b, n, 1)) >= cut).sum(2), len(cfg.thresholds)-1)
        need, p = np.asarray(cfg.thresholds)[lv], np.asarray(cfg.chances)[chance]
        # Waiting time to adopt once ready is redrawn daily with common numbers.
        noise = rng.random((days, b, n)) < p
        out = []
        for ids in options:
            x = np.tile(active, (b, 1))
            x[:, ids] = True
            for t in range(days):
                x |= (np.asarray(self.sparse @ x.T.astype(np.float32)).T >= need) & noise[t]
            out.append(x.sum(1).mean())
        return np.array(out)

    def choose(self, active, size, law, level, days):
        size = min(int(size), int((~active).sum()))
        if not size:
            return np.zeros(0, int)
        cfg, top = self.cfg, int(self.degree.max())+3
        q = law[self.group][..., None]*level                          # person, mix, chance, level
        q = q.sum(1)
        need = np.asarray(cfg.thresholds)
        e = np.arange(top)[:, None]
        soon = 1-(1-np.asarray(cfg.chances))**min(4, days)
        options = [self.ranked(active, size)]
        for shape in (e >= need, np.minimum(1, e/need), np.minimum(1, e/need)**2):
            options.append(self.greedy(active, size, np.einsum("vpc,p,ec->ve", q, soon, shape*1.)))
        return options[int(self.simulate(active, options, law, level, days).argmax())]

    def monitors(self, seeds, active, law, level, count):
        """Greedy coverage of the people whose report is least predictable."""
        after = active.copy()
        after[seeds] = True
        q = (law[self.group][..., None]*level).sum((1, 2))
        if self.cfg.report == "bit":
            yes = (q*(self.exposure(after)[:, None] >= np.asarray(self.cfg.thresholds))).sum(1)
            doubt = yes*(1-yes)
        else:
            doubt = 1-(q**2).sum(1)
        doubt, left, out = np.where(after, 0, doubt), [int(s) for s in seeds], []
        while left and len(out) < count:
            v = max(left, key=lambda s: doubt[self.near[s]].sum())
            left.remove(v)
            out.append(v)
            doubt[self.near[v]] = 0
        return out


def truth(env):
    """Posterior of someone who knows the hidden state exactly."""
    cfg = env.cfg
    law = np.zeros((cfg.groups, len(cfg.mixes), len(cfg.chances)))
    law[np.arange(cfg.groups), env._mix, env._chance] = 1
    level = np.zeros((cfg.n, len(cfg.mixes), len(cfg.chances), len(cfg.thresholds)))
    level[np.arange(cfg.n), :, :, env._level] = 1
    return law, level


def play(cfg, seed, arm, plan=(1.,), share=1., first=None, env=None):
    """share is the fraction of the seeds that carry a monitor. first caches day one across arms."""
    simple, arm = arm.startswith("h-"), arm.removeprefix("h-")
    if arm == "free":
        cfg = replace(cfg, price=0.)
    env, active = env or AimEnv(cfg, seed), np.zeros(cfg.n, bool)
    filt, planner = AimFilter(cfg, env.group), Planner(env, seed)
    first = {} if first is None else first
    total, bought = 0., 0
    ready = np.zeros(cfg.n, bool)                       # heuristic memory of "threshold met"
    for t in range(cfg.days):
        seeds, chosen = [], []
        if t < len(plan):
            last = t == len(plan)-1
            size = int(env.remaining) if last else min(int(env.remaining), round(plan[t]*cfg.budget))
            law, level = truth(env) if arm == "oracle" and t else filt.posterior()
            key = (simple, size)
            if t == 0 and key in first:
                seeds = first[key]
            elif simple:
                # Do not spend on people who will adopt anyway.
                seeds = [int(v) for v in planner.ranked(active | ready, size)]
            else:
                seeds = [int(v) for v in planner.choose(active, size, law, level, cfg.days-t)]
            if t == 0:
                first[key] = seeds
            if arm in ("free", "hidden", "seen") and not last:
                room = float(env.remaining)-len(seeds)-1               # keep one later seed
                count = int(np.ceil(share*len(seeds)))
                if cfg.price:
                    count = min(count, max(0, int((room+1e-9)/cfg.price)))
                chosen = planner.monitors(seeds, active, law, level, count)
        rec, reward, _ = env.step(seeds, chosen, reveal=arm != "hidden")
        if t < len(plan)-1:
            filt.update(rec)
        for i, z in rec.report.items():
            need = cfg.thresholds[z] if cfg.report == "level" else None
            ready[i] = bool(z) if need is None else rec.exposure[i] >= need
        active = env.active.copy()
        total += reward
        bought += len(chosen)
    return total, bought


def job(a):
    variant, cell, report, seed, arms = a
    days, budget = CELLS[cell]
    cfg = AimConfig(days=days, budget=budget, report=report, **VARIANTS[variant])
    rows, first = [], {}
    for arm, plan, price, share in arms:
        score, bought = play(replace(cfg, price=price), seed, arm, PLANS.get(plan, (1.,)), share, first)
        rows.append((variant, cell, report, arm, plan, price, share, seed, score, bought))
    return rows


FIELDS = "variant cell report arm plan price share seed reward bought".split()


def arms_for(stage):
    base = [("now", "", 0, 0), ("now-bayes", "", 0, 0)]
    base[0] = ("h-now", "", 0, 0)
    if stage == "ceiling":
        return base+[(arm, plan, 0, 1) for plan in PLANS for arm in ("keep", "free", "oracle")]
    if stage == "confirm":
        # Fixed after the development run on seeds 500000+, before any seed of this stage.
        out = base+[("keep", plan, 0, 0) for plan in PLANS]+[("h-keep", "60/40", 0, 0)]
        for plan in ("60/40", "60/20/20"):
            out += [("free", plan, 0, 1), ("oracle", plan, 0, 0)]
            for price, share in ((.05, .5), (.1, .2), (.25, .2)):
                out += [("hidden", plan, price, share), ("seen", plan, price, share)]
        return out+[("h-seen", "60/40", .05, .5)]
    out = list(base)
    for plan in ("80/20", "60/40"):
        out += [("keep", plan, 0, 0), ("h-keep", plan, 0, 0)]
        for price in (.05, .1, .25):
            for share in (.2, .5):
                out += [(arm, plan, price, share) for arm in ("hidden", "seen", "h-seen")]
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--stage", choices=("ceiling", "price", "confirm"), default="ceiling")
    p.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    p.add_argument("--cells", nargs="+", choices=list(CELLS), default=list(CELLS))
    p.add_argument("--reports", nargs="+", choices=("bit", "level"), default=["bit", "level"])
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=500000)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--out", type=Path, default=Path("results/aim_personal"))
    a = p.parse_args(argv)
    arms = arms_for(a.stage)
    jobs = [(v, c, r, a.seed+i, arms) for v in a.variants for c in a.cells for r in a.reports
            for i in range(a.episodes)]
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out/f"{a.stage}.csv"
    with ProcessPoolExecutor(a.workers) as pool, path.open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for part in pool.map(job, jobs, chunksize=4):
            w.writerows(part)
            f.flush()
    print("wrote", path)


if __name__ == "__main__":
    main()
