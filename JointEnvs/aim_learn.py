"""The joint (A, M) method on the original hidden AIM, where it learns how to split the money.

Same principle as `residual.py` on the treatment task. Before training the policy is the
public heuristic: all money on day one, people ranked by their uninformed neighbors.

F(v)   The reward is a sum over people. F predicts the public outcome of person v at the end
       (active or not) from today's decision and the public history. It is a correction on
       top of the heuristic. A later seeding of v is charged c, the gain of a marginal seed.
B      |A| + sum of F(v) after A + c * seeds that the cash left still buys.
D      sum of d(v) over the people covered by M. d is trained on how much a bought report
       improved the next plan, as judged by F with the report.
split  60/20/20 over three days. Training episodes follow randomized schedules, and the split
       changes only if a regression of the return on the schedule clearly favors another one.

All data come from single real trajectories. Nothing is replayed, and hidden laws, states and
the model family are never read.

Test conditions, all with the same trained networks
joint     the method
no-buy    M = {}
buy-half  half of the seeds of every day but the last are monitored
masked    the main method pays but never sees a report
day-one   the learned choice of people, all money on day one
rank      the same split, people chosen by the public heuristic
blind     the same split, but the group response seen so far is hidden from F
"""
import argparse
from collections import namedtuple
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from .aim import AimConfig, AimEnv, SHARED
from .aim_check import Planner, play as reference_play

CELLS = {"A": (20, 10), "B": (20, 25), "C": (20, 50), "D": (20, 75), "E": (10, 50), "F": (40, 50)}
CONDITIONS = ("joint", "no-buy", "buy-half", "masked", "day-one", "rank", "blind")
# (share spent on day one, number of later days that split the rest evenly)
MENU = ((1., 0),)+tuple((f, m) for f in (.8, .6, .4, .2) for m in (1, 2, 4))
DEFAULT = (.6, 2)                          # 60/20/20, as in the Bayes reference
TOP, KNOWN, BINS = 16, 9, 6                # table width, exposures evaluated by F, bins in statistics
Pair = namedtuple("Pair", "nodes monitors", defaults=((),))


def make(cell, price=.5):
    days, budget = CELLS[cell]
    return AimConfig(days=days, budget=budget, price=price, mixes=SHARED)


def seeds(root, split, count):
    stream = {"train": 0, "test": 1, "dev": 2}[split]
    return [int(np.random.SeedSequence([root, stream, i, 7]).generate_state(1)[0]) for i in range(count)]


class History:
    """Public counts: who was exposed how much, who adopted, and the paid reports."""
    def __init__(self, cfg, group):
        self.group = group
        self.risk, self.hits = np.zeros((2, cfg.groups, BINS))
        self.yes, self.no = np.zeros((2, cfg.groups, BINS))
        self.wait = np.zeros((cfg.n, 3))

    def copy(self):
        new = object.__new__(History)
        new.group = self.group
        for k in ("risk", "hits", "yes", "no", "wait"):
            setattr(new, k, getattr(self, k).copy())
        return new

    def update(self, rec, reports=True):
        b, w = np.minimum(rec.exposure, BINS-1), rec.waiting
        np.add.at(self.risk, (self.group[w], b[w]), 1)
        hit = w & rec.adopted
        np.add.at(self.hits, (self.group[hit], b[hit]), 1)
        self.wait += (rec.exposure[:, None] >= [2, 3, 4]) & (w & ~rec.adopted)[:, None]
        for i, z in rec.report.items() if reports else ():
            (self.yes if z else self.no)[self.group[i], b[i]] += 1

    def rate(self):
        return (self.hits+.3)/(self.risk+2)


class State:
    def __init__(self, env, planner, active, hist):
        self.cfg, self.planner, self.active, self.hist = env.cfg, planner, active, hist
        self.cash, self.days = float(env.remaining), env.days_left

    def features(self, after, cash):
        """Columns that do not depend on the person's own exposure, and the exposure itself."""
        cfg, h, p = self.cfg, self.hist, self.planner
        g, rate, e, off = h.group, h.rate(), p.exposure(after), ~after
        soon = rate[g, np.minimum(e, BINS-1)]*off
        near = p.sparse @ np.column_stack([off & (e >= 1), off & (e >= 2), off & (e >= 3), soon,
                                          off*rate[g, 2]*2, off*rate[g, 3]*2, e/8]).astype(np.float32)
        n = cfg.n
        flat = lambda v: np.full(n, v, float)
        total = np.log1p(h.risk[:, 1:].sum(1))
        x = np.column_stack([
            p.degree/8, near/4, h.wait/5,
            rate[g][:, 1:], np.log1p(h.risk[g][:, 1:])/4,
            ((h.yes+1)/(h.yes+h.no+2))[g][:, 2:], np.log1p(h.yes+h.no)[g][:, 2:]/4,
            flat(rate[:, 2:].mean()), flat(total.mean()/4), flat(self.days/cfg.days),
            flat(1/self.days), flat(after.mean()), flat(cash/max(cfg.budget, 1)), flat(self.days == cfg.days)])
        return x.astype(np.float32), e

    def own(self, e):
        """Columns that depend on the exposure e of each person."""
        g, b = self.hist.group, np.minimum(e, BINS-1)
        return np.column_stack([np.eye(8)[np.minimum(e, 7)], e/self.planner.degree, self.hist.rate()[g, b],
                                np.log1p(self.hist.risk[g, b])/4]).astype(np.float32)

    def x(self, after, cash):
        fixed, e = self.features(after, cash)
        return np.column_stack([self.own(e), fixed])


HEUR, DIM = 8, 11+36                       # column of exposure/degree, number of columns


class Net(nn.Module):
    def __init__(self, dim=DIM, width=64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(dim, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                  nn.Linear(width, 1))
        nn.init.zeros_(self.body[4].weight)
        nn.init.zeros_(self.body[4].bias)
        self.register_buffer("scale", torch.tensor(1.))
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("sd", torch.ones(dim))

    def forward(self, x):
        return self.scale*x[:, HEUR]+self.body((x-self.mean)/self.sd)[:, 0]


class Info(nn.Module):
    def __init__(self, dim=DIM, width=24):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(dim, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.body[2].weight)
        nn.init.constant_(self.body[2].bias, -5.)

    def forward(self, x):
        return nn.functional.softplus(self.body(x))[:, 0]


def day_size(schedule, day, cash, days):
    """Seeds to buy today. The last spending day takes what is left."""
    share, later = schedule
    left = int(cash+1e-9)
    if day == 0 and share < 1:
        return max(1, min(left, round(share*left)))
    remaining = max(1, min(1+later-day, days))
    return -(-left//remaining)


def shapes(s):
    """Values of exposure read off the observed adoption rates, for proposals only.

    `reach` is the chance to adopt within four days at each exposure of the group. The other
    two also reward progress toward an exposure that works, linearly or late.
    """
    rate, e = s.hist.rate(), np.arange(TOP)
    reach = 1-(1-rate)**min(4, s.days)                                   # group, exposure bin
    need = np.arange(1, BINS)
    ramp = np.minimum(1, e[:, None]/need)
    tables = [np.maximum.accumulate(reach[:, np.minimum(e, BINS-1)], 1)]
    tables[0][:, 0] = 0
    tables += [(reach[:, None, 1:]*ramp**k).max(2) for k in (1, 2)]
    return [t[s.hist.group] for t in tables]


class Policy:
    def __init__(self):
        self.net, self.info, self.charge, self.schedule, self.trained = Net(), Info(), 1., MENU[0], False

    @torch.no_grad()
    def f(self, x):
        return self.net(torch.from_numpy(x)).numpy().astype(float)

    def total(self, s, nodes, cash):
        """|A| + sum F(v) of the people still inactive after A."""
        after = s.active.copy()
        after[list(nodes)] = True
        x = s.x(after, cash)[~after]
        return len(nodes)+float(self.f(x).sum())

    def table(self, s, near, cash):
        """F(v) at every possible exposure, other columns as if `near` were seeded."""
        after = s.active.copy()
        after[list(near)] = True
        fixed, _ = s.features(after, cash)
        n = len(fixed)
        x = np.concatenate([np.column_stack([s.own(np.full(n, e)), fixed]) for e in range(KNOWN)])
        value = self.f(x).reshape(KNOWN, n).T
        return np.column_stack([value]+[value[:, -1]]*(TOP-KNOWN))       # flat beyond eight neighbors

    def plans(self, s, size):
        """Feasible seed sets of one size. The heuristic set always comes first."""
        base = tuple(s.planner.ranked(s.active, size).tolist())
        if not self.trained or not size:
            return [base]
        out, near, cash = [base], base, s.cash-size
        for _ in range(2):
            value = self.table(s, near, cash)
            near = tuple(s.planner.greedy(s.active, size, value).tolist())
            out.append(near)
        out += [tuple(s.planner.greedy(s.active, size, v).tolist()) for v in shapes(s)]
        # The same table, forced to be monotone, is less sensitive to rare exposures.
        out.append(tuple(s.planner.greedy(s.active, size, np.maximum.accumulate(value, 1)).tolist()))
        return list(dict.fromkeys(out))

    def best(self, s, size):
        plans = self.plans(s, size)
        values = [self.total(s, p, s.cash-size) for p in plans] if len(plans) > 1 else [0.]
        return plans[int(np.argmax(values))], plans, values

    @torch.no_grad()
    def worth(self, s, nodes, cash):
        after = s.active.copy()
        after[list(nodes)] = True
        d = self.info(torch.from_numpy(s.x(after, cash))).numpy().astype(float)
        return np.where(after, 0., d)


def cover(s, nodes, worth, most):
    """Nested greedy monitoring sets, by newly covered value."""
    chosen, open_, sites, near = [], worth.copy(), list(nodes), s.planner.near
    while sites and len(chosen) < most:
        v = max(sites, key=lambda i: open_[near[i]].sum())
        sites.remove(v)
        chosen.append(v)
        open_[near[v]] = 0
        yield tuple(chosen)


def room(s, size, last):
    """Most monitors that still leave one later seed."""
    left = s.cash-size-1
    if last or left < 0:
        return 0
    return size if not s.cfg.price else min(size, int((left+1e-9)/s.cfg.price))


def pick(s, policy, day, condition="joint", schedule=None):
    schedule = schedule or (MENU[0] if condition == "day-one" else policy.schedule)
    size = min(day_size(schedule, day, s.cash, s.days), int((~s.active).sum()))
    if not size:
        return Pair(())
    if condition == "rank":
        return Pair(tuple(s.planner.ranked(s.active, size).tolist()))
    nodes, plans, values = policy.best(s, size)
    most = room(s, size, day >= schedule[1])
    if condition not in ("joint", "masked", "buy-half") or not policy.trained or not most:
        return Pair(nodes)
    if condition == "buy-half":
        ones = np.where(s.active, 0., 1.)
        return Pair(nodes, list(cover(s, nodes, ones, min(most, (size+1)//2)))[-1])
    # Complete pairs: B(A, cash left) + D(A, M). Unspent fractions of a seed are worthless.
    top, answer = max(values), Pair(nodes)
    for a, b in zip(plans, values):
        worth, seen = policy.worth(s, a, s.cash-size), np.zeros(s.cfg.n, bool)
        for m in cover(s, a, worth, most):
            seen[s.planner.near[m[-1]]] = True
            lost = int(s.cash-size+1e-9)-int(s.cash-size-s.cfg.price*len(m)+1e-9)
            value = b+worth[seen].sum()-policy.charge*lost
            if value > top+1e-9:
                top, answer = value, Pair(a, m)
    return answer


def explore(s, policy, rng, day, schedule, buy):
    """Randomized set of the scheduled size: noisy, clustered or by the current F."""
    size = min(day_size(schedule, day, s.cash, s.days), int((~s.active).sum()))
    if not size:
        return Pair(())
    n, e, kind = s.cfg.n, np.arange(TOP), rng.random()
    if kind < .4:
        # One of the proposals, so that F is trained where it has to choose.
        options = (policy.plans(s, size) if policy.trained else
                   [s.planner.greedy(s.active, size, v) for v in shapes(s)])
        nodes = options[rng.integers(len(options))]
    elif policy.trained and kind < .7:
        value = policy.table(s, policy.plans(s, size)[-1], s.cash-size)
        value = value*np.exp(rng.normal(0, .5, (n, 1)))
        nodes = s.planner.greedy(s.active, size, value)
    elif kind < .85:
        # Generic shapes: the k-th active neighbor matters most.
        shape = np.minimum(1, e/rng.integers(1, 6))**rng.choice([1., 2.])
        nodes = s.planner.greedy(s.active, size, rng.exponential(1, (n, 1))*shape)
    else:
        nodes = s.planner.ranked(s.active, size, np.exp(rng.normal(0, .7, n)))
    nodes = tuple(int(v) for v in nodes)
    most = room(s, size, day >= schedule[1])
    if not buy or not most:
        return Pair(nodes)
    return Pair(nodes, tuple(rng.choice(nodes, rng.integers(1, most+1), replace=False).tolist()))


class Data:
    """Person-level rows and one row per episode for the split."""
    def __init__(self, rng):
        self.rng, self.x, self.y, self.later, self.info, self.runs = rng, [], [], [], [], []

    def add(self, steps, env, seeded, schedule, tag):
        for x, idx, day in steps:
            self.x.append(x)
            self.y.append(env.active[idx])
            self.later.append(seeded[idx] > day)
        if schedule is not None:
            self.runs.append((float(env.active.sum()), schedule, tag))


def run(cfg, seed, act, reveal=lambda t: True, data=None, schedule=None, tag=0, env=None, blind=False):
    """One trajectory. act(state, day) returns a pair."""
    env = env or AimEnv(cfg, seed)
    planner, hist = Planner(env, 0), History(cfg, env.group)
    empty = hist.copy()
    active, seeded = np.zeros(cfg.n, bool), np.full(cfg.n, -1)
    steps, bought, spent, total, pending = [], 0, [], 0., None
    while env.days_left:
        s, t = State(env, planner, active, empty if blind else hist), env.day
        p = act(s, t) if s.cash >= 1 else Pair(())
        if pending and p.nodes:
            s.hist = hist.copy()                       # the live counts keep changing
            data.info.append((*pending, s, len(p.nodes)))
            pending = None
        after = active.copy()
        after[list(p.nodes)] = True
        cash = s.cash-len(p.nodes)-cfg.price*len(p.monitors)
        if data is not None and p.nodes:
            idx = data.rng.choice(np.flatnonzero(~after), min(150, int((~after).sum())), replace=False)
            x = s.x(after, cash)
            steps.append((x[idx], idx, t))
        rec, reward, _ = env.step(p.nodes, p.monitors, reveal=reveal(t))
        seeded[list(p.nodes)] = t
        if data is not None and rec.report:
            old = hist.copy()
            old.update(rec, reports=False)
            pending = x[list(rec.report)], old
        hist.update(rec)
        active = env.active.copy()
        total += reward
        bought += len(p.monitors)
        spent.append(len(p.nodes))
    if data is not None:
        data.add(steps, env, seeded, schedule, tag)
    return total, bought, spent


def fit_f(policy, data, seed, epochs=8, batch=4096):
    x = torch.from_numpy(np.concatenate(data.x))
    y = np.concatenate(data.y)-policy.charge*np.concatenate(data.later)
    y = torch.from_numpy(y.astype(np.float32))
    torch.manual_seed(seed)
    net = Net()
    net.mean, net.sd = x.mean(0), x.std(0).clip(min=.05)
    z = torch.stack([x[:, HEUR], torch.ones(len(x))], 1).double()
    w = torch.linalg.solve(z.T @ z, z.T @ y.double())
    net.scale = w[0].clamp(min=.05).float()
    nn.init.constant_(net.body[4].bias, float(w[1]))
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs*(-(-len(x)//batch)))
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(batch):
            loss = (net(x[i])-y[i]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    policy.net, policy.trained = net.eval(), True


def marginal(policy, data):
    """What one more seed adds, by F, on the states where reports were bought."""
    gains = []
    for _, _, s, size in data.info[-60:]:
        if size > 1:
            # One seed less on the same day, both chosen by the policy.
            a, b = policy.best(s, size), policy.best(s, size-1)
            gains.append(policy.total(s, a[0], 0.)-policy.total(s, b[0], 0.))
    return float(np.clip(np.mean(gains), 1., 20.)) if gains else 1.


def fit_info(policy, data, seed, epochs=150):
    """Label of a report: improvement of the next plan, judged by F that sees the report."""
    xs, owner, ys = [], [], []
    for x, old, s, size in data.info[-200:]:
        hidden = object.__new__(State)
        hidden.__dict__.update(s.__dict__)
        hidden.hist = old
        before, (new, _, values) = policy.best(hidden, size)[0], policy.best(s, size)
        gain = max(0., max(values)-policy.total(s, before, s.cash-size)) if len(values) > 1 else 0.
        owner.append(np.full(len(x), len(ys)))
        xs.append(x)
        ys.append(gain)
    if not ys:
        return 0.
    x, own = torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(owner))
    y = torch.tensor(ys, dtype=torch.float32)
    torch.manual_seed(seed)
    net = Info()
    opt = torch.optim.AdamW(net.parameters(), lr=.01, weight_decay=.05)
    for _ in range(epochs):
        loss = (torch.zeros(len(y)).index_add(0, own, net(x))-y).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    policy.info = net.eval()
    return float(y.mean())


def basis(schedule):
    q, m = 1-schedule[0], max(schedule[1], 1)
    return [q, q*q, q*np.log2(m), q*q*np.log2(m)]


def fit_split(runs, budget):
    """Leave DEFAULT only when the randomized schedules clearly favor another split.

    Runs of the final phase only: earlier policies do not use what they learn from kept money.
    No control for the group response seen at the end of the episode. The schedule decides which
    groups are seen, so that control hides the gain of keeping money. The price is a large
    standard error, because returns vary a lot with the hidden laws.
    """
    runs = [r for r in runs if r[2] == max(q[2] for q in runs)]
    y = np.array([r[0] for r in runs])
    b = np.array([basis(r[1]) for r in runs])
    x = np.column_stack([np.ones(len(y)), b])
    var = y.var()
    for _ in range(3):
        # Weak prior: no split changes the return by much more than half of the budget.
        inv = np.linalg.inv(x.T @ x+np.diag(np.r_[1e-6, np.full(4, var/(budget/2+5)**2)]))
        w = inv @ x.T @ y
        var = float(((y-x @ w)**2).sum()/max(1, len(y)-x.shape[1]))
    menu = np.array([basis(m) for m in MENU])-basis(DEFAULT)
    effect = menu @ w[1:]
    se = np.sqrt(var*np.einsum("ij,jk,ik->i", menu, inv[1:, 1:], menu))
    best = int((effect-2*se).argmax())
    return MENU[best] if effect[best] > 2*se[best] else DEFAULT, effect, se, var**.5


def train(cfg, seed, episodes):
    rng, ids = np.random.default_rng(seed+61211), seeds(seed, "train", episodes)
    policy, data = Policy(), Data(np.random.default_rng(seed+7))
    a, b = int(.4*episodes), int(.7*episodes)
    menu = [m for m in MENU if m[1] < cfg.days]

    def learn():
        fit_f(policy, data, seed)
        policy.charge = marginal(policy, data)
        return fit_info(policy, data, seed)
    for i, s in enumerate(ids):
        if i in (a, b):
            learn()
        plan, buying = menu[rng.integers(len(menu))], i < b and rng.random() < .35
        if i < b:
            act = lambda st, t: explore(st, policy, rng, t, plan, buying)
        else:
            act = lambda st, t: pick(st, policy, t, "no-buy", plan)
        run(cfg, s, act, data=data, schedule=None if buying else plan, tag=(i >= a)+(i >= b))
    moved = learn()
    policy.schedule, effect, se, noise = fit_split(data.runs, cfg.budget)
    return policy, dict(schedule=policy.schedule, charge=policy.charge, report_gain=moved, noise=noise,
                        effect={f"{f:g}/{m}": [round(float(e), 2), round(float(q), 2)]
                                for (f, m), e, q in zip(MENU, effect, se)})


def rollout(cfg, seed, policy, condition="joint", env=None, schedule=None):
    return run(cfg, seed, lambda s, t: pick(s, policy, t, condition, schedule),
               lambda t: condition != "masked", env=env, blind=condition == "blind")


def save(path, policy, meta):
    torch.save(dict(net=policy.net.state_dict(), info=policy.info.state_dict(), charge=policy.charge,
                    schedule=list(policy.schedule), meta=json.dumps(meta)), path)


def load(path):
    state, policy = torch.load(path, weights_only=True, map_location="cpu"), Policy()
    policy.net.load_state_dict(state["net"])
    policy.info.load_state_dict(state["info"])
    policy.charge, policy.schedule, policy.trained = state["charge"], tuple(state["schedule"]), True
    return policy


TEST_SEED, OLD_SEED = 20261226, 20261223


def legacy(root, cell, index, cfg):
    """Instance `index` of the earlier AIM comparison (IM/Env.py), as an AimEnv."""
    if str(root) not in sys.path:
        sys.path.append(str(root))
    import importlib.util
    spec = importlib.util.spec_from_file_location("old_aim", Path(root)/"IM"/"Env.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    instance, noise = map(int, np.random.SeedSequence([OLD_SEED, 1, index]).generate_state(2))
    old = module.Env(dynamics="hidden", n=cfg.n, budget=int(cfg.budget), T=cfg.days, num_groups=cfg.groups, seed=instance)
    old.reset(seed=noise)
    env = AimEnv(cfg, instance)
    env.group, env.adj = old.groups-1, np.asarray(old.A).astype(bool)
    env._links = env.adj.astype(np.float32)
    env._mix = np.array([cfg.thresholds.index(int(v)) for v in old._threshold])
    env._level = env._mix[env.group]
    env._chance = np.array([cfg.chances.index(float(v)) for v in old._adoption])
    env._noise[:, 0] = [old._rng.random(cfg.n) for _ in range(cfg.days)]
    return env


def instances(meta, cfg):
    """(name, index, seed, builder) of every evaluation instance."""
    for i, s in enumerate(seeds(meta["test_seed"], meta["split"], meta["tests"])):
        yield "new", i, s, lambda s=s: AimEnv(cfg, s)
    for i in range(meta["old"]):
        yield "old", i, OLD_SEED, lambda i=i: legacy(meta["legacy"], meta["cell"], i, cfg)


def write(path, rows):
    with Path(path).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def prepare(folder, meta):
    folder.mkdir(parents=True, exist_ok=True)
    note = folder/"config.json"
    if note.exists() and json.loads(note.read_text(encoding="utf8")) != meta:
        raise ValueError(f"{folder} holds another experiment. Use a new --out.")
    note.write_text(json.dumps(meta, indent=1), encoding="utf8")


def run_seed(job):
    meta, seed, folder = job
    torch.set_num_threads(1)
    folder, cfg = Path(folder), make(meta["cell"], meta["price"])
    prepare(folder, meta)
    if not (folder/"policy.pt").exists():
        policy, fitted = train(cfg, seed, meta["episodes"])
        (folder/"fit.json").write_text(json.dumps(fitted, indent=1), encoding="utf8")
        save(folder/"policy.pt", policy, meta)
    policy = load(folder/"policy.pt")
    if not (folder/"test.csv").exists():
        rows = []
        for name, i, s, build in instances(meta, cfg):
            runs = [(c, c, None) for c in CONDITIONS]
            if meta["split"] == "dev":
                runs += [(f"split {f:g}/{m}", "no-buy", (f, m)) for f, m in MENU]
            for label, c, schedule in runs:
                reward, bought, spent = rollout(cfg, s, policy, c, build(), schedule)
                rows.append(dict(set=name, episode=i, method=label, reward=reward, monitors=bought,
                                 spent=" ".join(map(str, spent))))
        write(folder/"test.csv", rows)
    return folder


def references(job):
    """Untrained controls. The two Bayes rows know the true model family."""
    meta, part = job
    cfg, rows = make(meta["cell"], meta["price"]), []
    for name, i, s, build in list(instances(meta, cfg))[part::10]:
        for label, arm, plan in (("heuristic", "h-now", (1.,)), ("bayes-day-one", "now", (1.,)),
                                 ("bayes-split", "keep", (.6, .2, .2))):
            rows.append(dict(set=name, episode=i, method=label, monitors=0, spent="",
                             reward=reference_play(cfg, s, arm, plan, env=build())[0]))
    return meta["cell"], rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--cells", nargs="+", choices=list(CELLS), default=list(CELLS))
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104, 105])
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--price", type=float, default=.5)
    p.add_argument("--tests", type=int, default=200)
    p.add_argument("--test-seed", type=int, default=TEST_SEED)
    p.add_argument("--split", choices=("test", "dev"), default="test")
    p.add_argument("--legacy", default="", help="Repository holding IM/Env.py. Adds its 100 test instances.")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--out", type=Path, default=Path("results/aim_learn"))
    a = p.parse_args(argv)
    if a.episodes < 50 or a.tests < 2 or a.price < 0:
        p.error("Use at least 50 episodes, two tests and a nonnegative price")
    metas = {c: dict(cell=c, episodes=a.episodes, price=a.price, tests=a.tests, test_seed=a.test_seed,
                     split=a.split, old=100 if a.legacy else 0, legacy=a.legacy) for c in a.cells}
    with ProcessPoolExecutor(a.workers) as pool:
        # The slowest cells first, so that workers finish together.
        jobs = [pool.submit(run_seed, (metas[c], s, str(a.out/c/f"s{s}")))
                for c in sorted(a.cells, key=lambda c: -CELLS[c][1]*CELLS[c][0]) for s in a.seeds]
        refs = [pool.submit(references, (metas[c], k)) for c in a.cells if not (a.out/c/"references.csv").exists()
                for k in range(10)]
        for f in jobs:
            print("finished", f.result(), flush=True)
        found = {}
        for f in refs:
            cell, rows = f.result()
            found.setdefault(cell, []).extend(rows)
    for cell, rows in found.items():
        write(a.out/cell/"references.csv", sorted(rows, key=lambda r: (r["set"], r["episode"])))


if __name__ == "__main__":
    main()
