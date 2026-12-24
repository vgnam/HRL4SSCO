"""Hidden AIM with a learned value of the money kept for later (METHOD.md, sections 2 to 5).

    score(A, M) = dF(h, A) + G(h, A, cash left) + D(h, A, M)

F(v)  probability that person v is active at the end if nothing is spent after A.
G     what the cash left adds from tomorrow on, learned from what later spending really added.
D     sum of d(v) over the people covered by M.

There is no spending schedule: every day all sizes, 0 included, compete in one argmax.
F and G are pairs of networks with different random starts, trained on all episodes and averaged.
G has no max in its labels. Its first version was a fitted Q-iteration (commit e116ab9): the max
over noisy scores accumulated from day to day, so waiting looked free, and it was dropped.
All data are single real trajectories. Hidden laws and states are never read.

Baselines that ship with IM/Agent.py: a budget rule (normal, average, static) with a node rule
(score, degree). `normal` spends everything on day one. They never see the group response.

`fixed` rows come from aim_learn.py: a schedule picked from a menu after training.

Test conditions of the same trained networks
reserve    the method
no-buy     M = {}
masked     pays as the method does but never sees a report
day-one    the learned choice of people, everything on day one
same-split the learned choice of people, on the schedule that aim_learn picked with the same seed
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import aim_learn as base
from .aim import AimEnv
from .aim_check import Planner
from .aim_learn import BINS, CELLS, History, KNOWN, Net, Pair, State, TOP, cover, day_size, make, seeds, shapes, write

CONDITIONS = ("reserve", "no-buy", "masked", "day-one", "same-split")
KNOTS = np.array([0, .04, .1, .2, .4, .7, 1.])
ROWS = 120                                  # people sampled per decision


def sizes(k):
    """Seed counts that compete on one day."""
    grid = {0, 1, 2, 3, 5, 8, 12, 18, 27, 40, 60, k}
    return sorted(v for v in grid | {round(f*k) for f in (.2, .4, .6, .8)} if v <= k)


class Reserve(nn.Module):
    """G(z, b) in units of the budget: piecewise linear in b, zero at b=0 and never decreasing."""
    def __init__(self, dim=27, width=32):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(dim, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                  nn.Linear(width, len(KNOTS)-1))
        nn.init.zeros_(self.body[4].weight)
        nn.init.constant_(self.body[4].bias, -3.)
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("sd", torch.ones(dim))
        self.register_buffer("low", torch.tensor(KNOTS[:-1], dtype=torch.float32))
        self.register_buffer("gap", torch.tensor(np.diff(KNOTS), dtype=torch.float32))

    def forward(self, z, share):
        part = ((share[:, None]-self.low)/self.gap).clamp(0, 1)
        return (nn.functional.softplus(self.body((z-self.mean)/self.sd))*part).sum(1)


def correction(left, share):
    return np.column_stack([np.ones(len(left)), left-.5, share-.5])


class Options:
    """Every (size, seed set) that competes in one state, with its scores by both networks."""
    def __init__(self, sets, total, z):
        self.sets, self.total, self.z = sets, total, z
        self.size = np.array([len(a) for a in sets])


class Policy:
    def __init__(self):
        self.f, self.g, self.info = [Net(), Net()], [Reserve(), Reserve()], base.Info()
        self.fix, self.trained, self.informed = np.zeros(3), False, False

    @torch.no_grad()
    def people(self, x):
        x = torch.from_numpy(x)
        return np.array([f(x).numpy().astype(float) for f in self.f])

    @torch.no_grad()
    def reserve(self, z, cash, budget):
        """G by both networks. A fraction of a seed is worth nothing, and so is money after the end."""
        b = np.floor(np.broadcast_to(cash, len(z))+1e-9).clip(0)
        zt, share = torch.from_numpy(z), torch.from_numpy((b/budget).astype(np.float32))
        g = budget*np.array([g(zt, share).numpy().astype(float) for g in self.g])*(z[:, 0] > 0)
        return g*np.maximum(0, 1+correction(z[:, 0], b/budget) @ self.fix)

    def orders(self, s, k):
        """Nested proposals: every prefix is the proposal of a smaller size."""
        out = [s.planner.ranked(s.active, k)]
        if self.trained:
            for _ in range(2):
                value = self.table(s, out[-1][:max(1, k//3)])
                out.append(s.planner.greedy_order(s.active, k, value))
            out.append(s.planner.greedy_order(s.active, k, np.maximum.accumulate(value, 1)))
        return out+[s.planner.greedy_order(s.active, k, v) for v in shapes(s)]

    def table(self, s, near):
        after = s.active.copy()
        after[near] = True
        fixed, _ = s.features(after, 0.)
        n = len(fixed)
        x = np.concatenate([np.column_stack([s.own(np.full(n, e)), fixed]) for e in range(KNOWN)])
        value = self.people(x).mean(0).reshape(KNOWN, n).T
        return np.column_stack([value]+[value[:, -1]]*(TOP-KNOWN))

    def evaluate(self, s, sets):
        """|A| + sum of F for each set, and the public summary read by G."""
        xs, afters = [], []
        for a in sets:
            after = s.active.copy()
            after[list(a)] = True
            afters.append(after)
            xs.append(s.x(after, 0.)[~after])
        cuts = np.cumsum([len(x) for x in xs])[:-1]
        value = self.people(np.concatenate(xs))
        total = np.array([[len(a)+p.sum() for a, p in zip(sets, np.split(v, cuts))] for v in value])
        z = np.array([summary(s, after, t) for after, t in zip(afters, total.mean(0)-[len(a) for a in sets])])
        return Options(sets, total, z.astype(np.float32))

    def options(self, s, k=None, only=None):
        k = min(int(s.cash+1e-9) if k is None else k, int((~s.active).sum()))
        orders = self.orders(s, k) if k else []
        found = {(): None}
        for m in only or sizes(k):
            for o in orders if m else ():
                found[tuple(sorted(o[:m].tolist()))] = None
        return self.evaluate(s, [a for a in found if only is None or len(a) in only])


def summary(s, after, later):
    """Public state after A. Symmetric in the groups. Column 0 is the days left after today."""
    h, n, off = s.hist, len(after), ~after
    rate, risk, e = h.rate()[:, 1:5], np.log1p(h.risk[:, 1:5])/4, s.planner.exposure(after)
    left = s.days-1
    return np.concatenate([[left/s.cfg.days, 1/s.days, after.mean(), later/n],
                           [(off & (e == 1)).mean(), (off & (e == 2)).mean(), (off & (e >= 3)).mean()],
                           rate.mean(0), rate.min(0), rate.max(0), risk.mean(0), risk.min(0)])


def room(s, size):
    """Most monitors that still leave one later seed."""
    left = s.cash-size-1
    if s.days == 1 or left < 0:
        return 0
    return size if not s.cfg.price else min(size, int((left+1e-9)/s.cfg.price))


def decide(s, policy, buy=True):
    """argmax of dF + G + D over complete pairs. dF differs from the total by a constant."""
    o = policy.options(s)
    keep = policy.reserve(o.z, s.cash-o.size, s.cfg.budget)
    score = (o.total+keep).mean(0)
    best = int(score.argmax())
    top, answer = score[best], Pair(o.sets[best])
    if not buy or not policy.informed:
        return answer
    # D is bounded by the value of seeing everyone, so weak sets need no monitor search.
    for i in np.argsort(-score)[:12]:
        a, most = o.sets[i], room(s, o.size[i])
        if not most:
            continue
        after = s.active.copy()
        after[list(a)] = True
        with torch.no_grad():
            d = np.where(after, 0., policy.info(torch.from_numpy(s.x(after, 0.))).numpy())
        if score[i]+d.sum() <= top:
            continue
        plans, seen = list(cover(s, a, d, most)), np.zeros(len(d), bool)
        gain = []
        for m in plans:
            seen[s.planner.near[m[-1]]] = True
            gain.append(d[seen].sum())
        cash = s.cash-len(a)-s.cfg.price*np.arange(1, len(plans)+1)
        value = o.total[:, i].mean()+gain+policy.reserve(np.repeat(o.z[i:i+1], len(plans), 0), cash,
                                                         s.cfg.budget).mean(0)
        j = int(value.argmax())
        if value[j] > top+1e-9:
            top, answer = value[j], Pair(a, plans[j])
    return answer


def noisy(s, policy, rng, size):
    """A randomized set of one size."""
    kind, n = rng.random(), s.cfg.n
    if kind < .6:
        orders = policy.orders(s, size)
        a = orders[rng.integers(len(orders))]
    elif kind < .8:
        shape = np.minimum(1, np.arange(TOP)/rng.integers(1, 6))**rng.choice([1., 2.])
        a = s.planner.greedy_order(s.active, size, rng.exponential(1, (n, 1))*shape)
    else:
        a = s.planner.ranked(s.active, size, np.exp(rng.normal(0, .7, n)))
    return tuple(sorted(int(v) for v in a))


def random_plan(cfg, rng):
    """Seeds per day. A third of the plans leave money unused, which gives passive outcomes at every level."""
    total = cfg.budget if rng.random() < .65 else rng.integers(1, cfg.budget+1)
    days, plan = min(int(rng.integers(1, 7)), cfg.days, int(total)), np.zeros(cfg.days, int)
    # Some plans start late, so that waiting on day one is seen too.
    when = np.minimum(np.cumsum(np.r_[rng.choice([0, 1, 2, 4], p=[.8, .1, .05, .05]), rng.choice([1, 1, 1, 2, 3], days-1)]), cfg.days-1)
    np.add.at(plan, when, rng.multinomial(int(total), rng.dirichlet(np.ones(days))))
    return plan


class Step:
    """One public decision point."""
    def __init__(self, s, pair, day):
        self.s, self.pair, self.day = s, pair, day


def run(cfg, seed, act, reveal=True, env=None):
    env = env or AimEnv(cfg, seed)
    planner, hist, active = Planner(env, 0), History(cfg, env.group), np.zeros(cfg.n, bool)
    steps, reports = [], []
    while env.days_left:
        s = State(env, planner, active, hist.copy())
        p = act(s, env.day) if s.cash >= 1 else Pair(())
        steps.append(Step(s, p, env.day))
        rec, _, _ = env.step(p.nodes, p.monitors, reveal=reveal)
        if rec.report:
            blind = hist.copy()
            blind.update(rec, reports=False)
            reports.append((len(steps)-1, list(rec.report), blind))
        hist.update(rec)
        active = env.active.copy()
    return steps, active, reports


class Data:
    def __init__(self, rng):
        self.rng, self.rows, self.episodes, self.reports = rng, [], [], []

    def add(self, steps, final, reports):
        spend = [t for t, p in enumerate(steps) if p.pair.nodes]
        idle = [t for t in range(len(steps)) if t not in spend]
        extra = self.rng.choice(idle, min(2, len(idle)), replace=False).tolist() if idle else []
        for t in spend+extra:
            s, after = steps[t].s, steps[t].s.active.copy()
            after[list(steps[t].pair.nodes)] = True
            off = np.flatnonzero(~after)
            if not len(off):
                continue
            idx = self.rng.choice(off, min(ROWS, len(off)), replace=False)
            later = next((u for u in spend if u > t), None)
            x = s.x(after, 0.)[idx]
            if later is None:                          # nothing was spent afterwards: the true outcome
                row = x, final[idx], np.zeros_like(x), np.ones(len(idx), bool)
            else:                                      # passive until the next spending day
                w = steps[later].s
                row = x, w.active[idx], w.x(w.active, 0.)[idx], w.active[idx]
            self.rows.append(row)
        self.episodes.append((steps, final))
        for t, ids, blind in reports:
            if t+1 < len(steps) and steps[t+1].s.cash >= 1:
                s = steps[t].s
                after = s.active.copy()
                after[list(steps[t].pair.nodes)] = True
                self.reports.append((s.x(after, 0.)[ids], steps[t+1].s, blind))


def fit_f(rows, seed, plan=(6, 3, 3), batch=4096):
    """Monte Carlo rows first, then bootstrap across later spending days."""
    x, y, x2, known = (torch.from_numpy(np.concatenate(c)) for c in zip(*rows))
    y = y.float()
    torch.manual_seed(seed)
    net = Net()
    net.mean, net.sd = x.mean(0), x.std(0).clip(min=.05)
    z = torch.stack([x[known][:, base.HEUR], torch.ones(int(known.sum()))], 1).double()
    w = torch.linalg.solve(z.T @ z+1e-6*torch.eye(2, dtype=torch.double), z.T @ y[known].double())
    net.scale = w[0].clamp(min=.05).float()
    nn.init.constant_(net.body[4].bias, float(w[1]))
    for k, epochs in enumerate(plan):
        if k:
            with torch.no_grad():
                target = torch.where(known, y, net(x2).clamp(0, 1))
        use = torch.arange(len(x)) if k else known.nonzero()[:, 0]
        goal = target if k else y
        opt = torch.optim.AdamW(net.parameters(), lr=.001 if k else .003, weight_decay=.02)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs*(-(-len(use)//batch)))
        for _ in range(epochs):
            for i in use[torch.randperm(len(use))].split(batch):
                loss = (net(x[i])-goal[i]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
    return net.eval()


def fit_g(policy, data, cfg, seed, weights, epochs=60):
    """What the later spending of an episode added, given the state and the seeds spent later.

    With F exact, return - Q0(h, A) equals the sum of dF over the later spending days plus noise of
    mean zero. The sum is the label, and the real returns then correct the errors left by F."""
    zs, cash, label, real, w, owner = [], [], [], [], [], []
    for e, (steps, final) in enumerate(data.episodes):
        last = max([p.day for p in steps if p.pair.nodes], default=0)
        o = [policy.evaluate(p.s, [p.pair.nodes]+[()]*bool(p.pair.nodes)) for p in steps[:last+1]]
        total = np.array([v.total.mean(0)[0] for v in o])
        gain = np.array([v.total.mean(0)[0]-v.total.mean(0)[-1] for v in o])
        count = np.array([len(p.pair.nodes) for p in steps[:last+1]])
        for t in range(last):
            zs.append(o[t].z[0])
            cash.append(count[t+1:].sum())
            label.append(gain[t+1:].sum())
            real.append(final.sum()-total[t])
            w.append(weights[e]/last)                  # days of one episode share its weight
            owner.append(e)
    z, share = np.array(zs, np.float32), np.array(cash)/cfg.budget
    label, real, w = np.array(label), np.array(real), np.array(w)/np.mean(w)
    zt, st = torch.from_numpy(z), torch.tensor(share, dtype=torch.float32)
    yt, wt = (torch.tensor(v, dtype=torch.float32) for v in (label/cfg.budget, w))
    policy.g = []
    for j in (0, 1):
        torch.manual_seed(1000*seed+j)
        g = Reserve()
        g.mean, g.sd = zt.mean(0), zt.std(0).clip(min=.02)
        opt = torch.optim.AdamW(g.parameters(), lr=.005, weight_decay=.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs*(-(-len(zt)//256)))
        for _ in range(epochs):
            for i in torch.randperm(len(zt)).split(256):
                loss = (wt[i]*(g(zt[i], st[i])-yt[i]).square()).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        policy.g.append(g.eval())
    policy.fix = np.zeros(3)
    guess = policy.reserve(z, share*cfg.budget+1e-6, cfg.budget).mean(0)
    v = w*len(set(owner))/w.sum()                      # total weight: the number of episodes
    x = guess[:, None]*correction(z[:, 0], share)
    noise = (v*(real-guess)**2).sum()/v.sum()
    # Prior: no correction, with standard deviation 0.3 for each coefficient.
    policy.fix = np.linalg.solve((x*v[:, None]).T @ x+noise/.3**2*np.eye(3), (x*v[:, None]).T @ (real-guess))
    mean = lambda a: round(float((v*a).sum()/v.sum()), 2)
    return dict(label=mean(label), guess=mean(guess), real=mean(real), noise=round(float(noise**.5), 1),
                label_noise=round(mean((label-guess)**2)**.5, 1), fix=policy.fix.round(3).tolist())


def fit_info(policy, data, cfg, seed, epochs=150):
    """Label of a report: value of the next plan with it minus the plan chosen without it.

    One network picks both plans, the other judges them, always with the report in view."""
    xs, owner, ys = [], [], []
    for x, s, blind in data.reports[-200:]:
        old = object.__new__(State)
        old.__dict__.update(s.__dict__)
        old.hist = blind
        o, seen = policy.options(old), policy.options(s)
        both = policy.evaluate(s, seen.sets+o.sets)
        q = both.total+policy.reserve(both.z, s.cash-both.size, cfg.budget)
        qo = o.total+policy.reserve(o.z, s.cash-o.size, cfg.budget)
        gain = [q[1-k, int(q[k].argmax())]-q[1-k, len(seen.sets)+int(qo[k].argmax())] for k in (0, 1)]
        owner.append(np.full(len(x), len(ys)))
        xs.append(x)
        ys.append(np.mean(gain))
    if not ys:
        return 0.
    x, own = torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(owner))
    y = torch.tensor(np.array(ys), dtype=torch.float32)
    torch.manual_seed(seed)
    net = base.Info()
    opt = torch.optim.AdamW(net.parameters(), lr=.01, weight_decay=.05)
    for _ in range(epochs):
        loss = (torch.zeros(len(y)).index_add(0, own, net(x))-y).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    policy.info, policy.informed = net.eval(), True
    return float(y.mean())


def train(cfg, seed, episodes):
    rng, ids = np.random.default_rng([seed, 88]), seeds(seed, "train", episodes)
    policy, data, log = Policy(), Data(np.random.default_rng([seed, 89])), []
    a, b = int(.4*episodes), int(.7*episodes)

    def learn():
        policy.f = [fit_f(data.rows, 10*seed+j) for j in (0, 1)]
        policy.trained = True
        # The value of money depends on how it is spent later, so the learned play counts more.
        weights = np.where(np.arange(len(data.episodes)) < a, .3 if len(data.episodes) > a else 1., 1.)
        log.append(dict(reserve=fit_g(policy, data, cfg, seed, weights), report_gain=fit_info(policy, data, cfg, seed)))

    for i, s in enumerate(ids):
        if i in (a, b):
            learn()
        phase = (i >= a)+(i >= b)
        plan = random_plan(cfg, rng) if phase == 0 or rng.random() < (.2, .2, 0)[phase] else None
        buying = phase < 2 and rng.random() < .25
        greedy = phase == 2 and i % 2 == 0
        eps = (.0, .12, .06)[phase]

        def act(st, t):
            if plan is not None:
                size = min(int(plan[t]), int(st.cash+1e-9), int((~st.active).sum()))
                nodes = noisy(st, policy, rng, size) if size else ()
            elif not greedy and rng.random() < eps:
                size = int(rng.choice(sizes(min(int(st.cash), int((~st.active).sum())))))
                nodes = noisy(st, policy, rng, size) if size else ()
            else:
                nodes = decide(st, policy, buy=False).nodes
                if nodes and not greedy and rng.random() < .25:
                    nodes = noisy(st, policy, rng, len(nodes))
            most = room(st, len(nodes)) if buying and nodes else 0
            m = rng.choice(nodes, rng.integers(1, most+1), replace=False).tolist() if most else ()
            return Pair(nodes, tuple(m))
        steps, final, reports = run(cfg, s, act)
        data.add(steps, final, reports)
    learn()
    return policy, dict(rounds=log)


def rollout(cfg, seed, policy, condition="reserve", env=None, schedule=None):
    def act(s, t):
        if condition in ("day-one", "same-split"):
            plan = (1., 0) if condition == "day-one" else schedule
            size = min(day_size(plan, t, s.cash, s.days), int((~s.active).sum()))
            o = policy.options(s, size, [size])
            return Pair(o.sets[int(o.total.mean(0).argmax())])
        return decide(s, policy, condition != "no-buy")
    steps, final, _ = run(cfg, seed, act, condition != "masked", env)
    return float(final.sum()), sum(len(p.pair.monitors) for p in steps), [len(p.pair.nodes) for p in steps]


def rule_size(rule, cfg, day, cash):
    """Seeds of the day under the budget rules of IM/Agent.py."""
    left, total = cfg.days-day, int(cfg.budget)
    if rule == "normal":
        return cash if day == 0 else 0
    if left == 1:
        return cash
    if rule == "average":
        return min(cash, max(total//cfg.days, 1))
    return min(cash, total//(cfg.days//5)) if day % 5 == 0 else 0


def baseline(cfg, seed, rule, node, env=None):
    def act(s, t):
        size = min(rule_size(rule, cfg, t, int(s.cash)), int((~s.active).sum()))
        weight = s.planner.degree if node == "degree" else None
        return Pair(tuple(s.planner.ranked(s.active, size, weight).tolist()))
    steps, final, _ = run(cfg, seed, act, env=env)
    return float(final.sum()), 0, [len(p.pair.nodes) for p in steps]


BASELINES = [(r, n) for r in ("normal", "average", "static") for n in ("score", "degree")]


def save(path, p):
    torch.save(dict(f=[f.state_dict() for f in p.f], g=[g.state_dict() for g in p.g], info=p.info.state_dict(),
                    fix=p.fix.tolist(), informed=p.informed), path)


def load(path):
    state, p = torch.load(path, weights_only=True, map_location="cpu"), Policy()
    for nets, saved in ((p.f, state["f"]), (p.g, state["g"]), ([p.info], [state["info"]])):
        for net, weights in zip(nets, saved):
            net.load_state_dict(weights)
            net.eval()
    p.fix, p.informed, p.trained = np.array(state["fix"]), state["informed"], True
    return p


def run_seed(job):
    """Both methods with the same number of episodes, tested on the same new instances."""
    meta, seed, folder = job
    torch.set_num_threads(1)
    folder, cfg = Path(folder), make(meta["cell"], meta["price"])
    base.prepare(folder, meta)
    if not (folder/"fixed.pt").exists():
        policy, fitted = base.train(cfg, seed, meta["episodes"])
        (folder/"fixed.json").write_text(json.dumps(fitted, indent=1), encoding="utf8")
        base.save(folder/"fixed.pt", policy, meta)
    if not (folder/"reserve.pt").exists():
        policy, fitted = train(cfg, seed, meta["episodes"])
        (folder/"reserve.json").write_text(json.dumps(fitted, indent=1), encoding="utf8")
        save(folder/"reserve.pt", policy)
    if not (folder/"test.csv").exists():
        fixed, policy, rows = base.load(folder/"fixed.pt"), load(folder/"reserve.pt"), []
        for i, s in enumerate(seeds(meta["test_seed"], meta["split"], meta["tests"])):
            found = [(f"{r}-{n}", baseline(cfg, s, r, n)) for r, n in BASELINES]
            found += [(f"fixed {c}", base.rollout(cfg, s, fixed, c)) for c in ("joint", "no-buy")]
            main = rollout(cfg, s, policy)
            for c in CONDITIONS:
                # Without a purchase these two repeat the main row.
                if c == "reserve" or c in ("no-buy", "masked") and not main[1]:
                    found.append((c, main))
                else:
                    found.append((c, rollout(cfg, s, policy, c, schedule=fixed.schedule)))
            rows += [dict(episode=i, method=m, reward=r, monitors=k, spent=" ".join(map(str, d)))
                     for m, (r, k, d) in found]
        write(folder/"test.csv", rows)
    return folder


def report(out, cells, against="normal-score", draws=5000):
    """Paired differences. Instances and training seeds are resampled together."""
    table, rows, rng = {}, [], np.random.default_rng(0)
    for c in cells:
        for f in sorted((out/c).glob("s*/test.csv")):
            for r in csv.DictReader(f.open(encoding="utf8")):
                table.setdefault(r["method"], {}).setdefault(c, {}).setdefault(f.parent.name, []).append(float(r["reward"]))
    value = {m: {c: np.array(list(v.values())) for c, v in t.items()} for m, t in table.items()}
    for m in value:
        boot = []
        for c in value[m]:
            x, d = value[m][c], value[m][c]-value[against][c]                   # training seed, instance
            s, k = (rng.integers(size, size=(draws, size)) for size in d.shape)
            draw = np.array([d[np.ix_(a, b)].mean() for a, b in zip(s, k)])
            boot.append(draw)
            rows.append(dict(cell=c, method=m, reward=x.mean(), difference=d.mean(),
                             low=np.quantile(draw, .025), high=np.quantile(draw, .975)))
        draw = np.mean(boot, 0)
        rows.append(dict(cell="mean", method=m, reward=np.mean([v.mean() for v in value[m].values()]),
                         difference=np.mean([(value[m][c]-value[against][c]).mean() for c in value[m]]),
                         low=np.quantile(draw, .025), high=np.quantile(draw, .975)))
    write(out/"summary.csv", rows)
    for r in rows:
        print(f"{r['cell']:5}{r['method']:14}{r['reward']:8.1f}{r['difference']:+8.1f} [{r['low']:+.1f}, {r['high']:+.1f}]")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--cells", nargs="+", choices=list(CELLS), default=list(CELLS))
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104, 105])
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--price", type=float, default=.5)
    p.add_argument("--tests", type=int, default=200)
    p.add_argument("--test-seed", type=int, default=20261227)
    p.add_argument("--split", choices=("test", "dev"), default="test")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("results/aim_reserve"))
    a = p.parse_args(argv)
    jobs = [(dict(cell=c, episodes=a.episodes, price=a.price, tests=a.tests, test_seed=a.test_seed, split=a.split),
             s, str(a.out/c/f"s{s}")) for c in sorted(a.cells, key=lambda c: -CELLS[c][1]*CELLS[c][0]) for s in a.seeds]
    with ProcessPoolExecutor(a.workers) as pool:
        for f in [pool.submit(run_seed, j) for j in jobs]:
            print("finished", f.result(), flush=True)
    report(a.out, a.cells)


if __name__ == "__main__":
    main()
