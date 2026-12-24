"""The public side of the four problems, for learners that know no hidden law.

A Problem turns records into observations and splits a decision into elements (a seed, the next
city, one crate, one village), so that one learner can run on all of them.
"""
from dataclasses import replace

import numpy as np

from .aim import SHARED, AimConfig, AimEnv
from .aim_learn import CELLS
from .rpp import RppConfig, RppEnv, plan_route, route_fee
from .stock import StockConfig, StockEnv
from .treatment import TreatmentConfig, TreatmentEnv

TASKS = {f"aim-{c}": AimConfig(days=t, budget=k, mixes=SHARED) for c, (t, k) in CELLS.items()}
TASKS |= {"rpp-20": RppConfig(), "rpp-40": RppConfig(budget=40), "stock-40": StockConfig(), "stock-80": StockConfig(budget=80),
          "treatment-36": TreatmentConfig(budget=36), "treatment-72": TreatmentConfig()}


class Problem:
    """One episode as seen by a policy. `day` is the last public observation of every object."""
    maxed = 1                                               # times an element can be picked in one day
    spend_all = True                                        # on the last day leftover cash has no use

    def __init__(self, cfg, env):
        self.cfg, self.env, self.group = cfg, env, env.group
        self.reset_day(None)

    def step(self, picks, monitors=(), reveal=True):
        rec, reward, done = self.env.step(self.action(picks), monitors, reveal=reveal)
        parts = self.split(picks, rec, reward)
        self.reset_day(rec)
        return rec, reward, parts

    def action(self, picks):
        return list(picks)

    def split(self, picks, rec, reward):
        """The part of the reward that each element earned today, from public outcomes."""
        return np.zeros(len(picks))

    def globals(self):
        c = self.cfg
        return [self.env.days_left/c.days, 1/self.env.days_left if self.env.days_left else 0, float(self.env.remaining)/c.budget]

    def observe(self):
        one = np.eye(self.cfg.groups)[self.group]
        g = np.tile(self.globals(), (self.cfg.n, 1))
        return np.column_stack([self.static, self.day, one, g]).astype(np.float32)

    def costs(self, picks):
        """Extra cost of one more element per object. Infinite if not allowed."""
        c = np.ones(self.cfg.n)
        c[self.closed()] = np.inf
        c[picks] = np.inf
        return c

    def closed(self):
        return np.zeros(self.cfg.n, bool)

    def partial(self, picks, left):
        """Columns that change while the decision of the day is built."""
        amount = np.bincount(picks, minlength=self.cfg.n) if len(picks) else np.zeros(self.cfg.n)
        cost = self.costs(picks)
        return np.column_stack([amount/self.maxed, np.where(np.isfinite(cost), cost, 0)/2, np.isfinite(cost),
                                self.reach(picks), np.full(self.cfg.n, left/self.cfg.budget)]).astype(np.float32)

    def reach(self, picks):
        return np.zeros(self.cfg.n)


def flags(n, report, scale):
    have, value = np.zeros(n), np.zeros(n)
    if report:
        ids = list(report)
        have[ids], value[ids] = 1, np.array(list(report.values()))/scale
    return [have, value]


class Aim(Problem):
    Env = AimEnv

    def __init__(self, cfg, env):
        self.links = env.adj.astype(np.float32)
        self.edges = np.array(np.nonzero(env.adj))
        self.static = (self.links.sum(1)/8)[:, None]
        super().__init__(cfg, env)

    def reset_day(self, rec):
        n, on = self.cfg.n, self.env.active
        old = [np.zeros(n)]*4+flags(n, {}, 1) if rec is None else [
            rec.seeds, rec.adopted, rec.exposure*rec.waiting/4, rec.waiting & (rec.exposure >= 2)]+flags(n, rec.report, 1)
        self.day = np.column_stack([on, self.links @ on/4, *old])

    def closed(self):
        return self.env.active

    def reach(self, picks):
        return self.links[picks].sum(0)/4 if len(picks) else np.zeros(self.cfg.n)

    def split(self, picks, rec, reward):
        """A seed counts for itself. An adopter is shared by the seeds of today next to it."""
        near = self.links[picks][:, rec.adopted]
        return 1+(near/np.maximum(near.sum(0), 1)).sum(1) if len(picks) else np.zeros(0)

    def rule(self, size, kind):
        # The two node rules of IM/Agent.py, as in aim_check.Planner.ranked.
        on, degree = self.env.active, np.maximum(self.links.sum(1), 1)
        score = np.round(self.links @ np.where(on, 0, 1. if kind == "degree" else 1/degree), 9)
        return np.argsort(-np.where(on, -np.inf, score), kind="stable")[:size].tolist()


class Rpp(Problem):
    Env = RppEnv
    spend_all = False                                       # another stop can cost more than it pays

    def __init__(self, cfg, env):
        self.last = env.start_prices.copy()
        self.age = np.zeros(cfg.n)
        near = np.argsort(env.dist, 1)[:, 1:9]
        self.edges = np.array([np.repeat(np.arange(cfg.n), 8), near.ravel()])
        self.static = np.column_stack([env.xy, env.dist[0], env.start_prices])
        super().__init__(cfg, env)

    def reset_day(self, rec):
        new, move = np.zeros(self.cfg.n), np.zeros(self.cfg.n)
        if rec is not None:
            self.age += 1
            for i, p in {**rec.seen, **rec.report}.items():
                new[i], move[i] = 1, (p-self.last[i])/self.age[i]*10
                self.last[i], self.age[i] = p, 0
        self.day = np.column_stack([self.env.open, self.last*self.env.open, self.age/self.cfg.days, new, move,
                                    self.env.dist[self.env.at]])

    def closed(self):
        return ~self.env.open

    def reach(self, picks):
        return self.env.dist[picks[-1] if len(picks) else self.env.at]

    def split(self, picks, rec, reward):
        fee = [0.]+[route_fee(self.cfg, self.env.dist, self.before, picks[:j+1], self.env.days_left == 0) for j in range(len(picks))]
        return rec.gains[picks]-np.diff(fee) if len(picks) else np.zeros(0)

    def step(self, picks, monitors=(), reveal=True):
        self.before = self.env.at
        return super().step(picks, monitors, reveal)

    def rule(self, size, kind):
        value = np.where(self.env.open, self.last, -np.inf)
        if kind == "insert":
            return plan_route(self.cfg, self.env.dist, self.env.at, value, size, self.env.days_left == 1)
        # RPP/Baselines.py Greedy: the best price that keeps the day within the distance limit.
        route, at, length = [], self.env.at, 0.
        while len(route) < size:
            ok = np.where(length+self.env.dist[at] <= self.cfg.limit, value, -np.inf)
            v = int(ok.argmax())
            if not np.isfinite(ok[v]):
                break
            length, at, value[v] = length+self.env.dist[at, v], v, -np.inf
            route.append(v)
        return route


class Stock(Problem):
    Env = StockEnv
    maxed = 4

    def __init__(self, cfg, env):
        self.edges = np.array(np.nonzero(env.zone[:, None] == env.zone[None]))
        self.static = np.zeros((cfg.n, 0))
        self.total, self.count = np.zeros(cfg.n), np.zeros(cfg.n)
        super().__init__(cfg, env)

    def reset_day(self, rec):
        n = self.cfg.n
        if rec is None:
            self.day = np.zeros((n, 6))
            return
        out, full = np.maximum(rec.sales, 0), rec.crates*self.cfg.crate
        sold = (rec.crates > 0) & (rec.sales == full)
        est = out*np.where(sold, 1.25, 1.)                  # a store that sold out wanted more
        got = rec.crates > 0
        for i, d in rec.report.items():
            est[i], got[i] = d, True
        self.total += est*got
        self.count += got
        self.day = np.column_stack([rec.crates/4, out/10, sold, rec.crates > 0, *flags(n, rec.report, 10)])

    def action(self, picks):
        ids, count = np.unique(np.asarray(picks, int), return_counts=True)
        return {int(i): int(c) for i, c in zip(ids, count)}

    def costs(self, picks):
        c, have = self.cfg, np.bincount(np.asarray(picks, int), minlength=self.cfg.n)
        opened = np.isin(self.env.zone, self.env.zone[np.flatnonzero(have)])
        cost = c.crate_fee+(have == 0)*(c.stop_fee+~opened*c.zone_fee)
        return np.where(have >= c.max_crates, np.inf, cost)

    def split(self, picks, rec, reward):
        seen, out = {}, []
        for i in picks:
            seen[i] = seen.get(i, 0)+1
            out.append(np.clip(rec.sales[i]-self.cfg.crate*(seen[i]-1), 0, self.cfg.crate))
        return np.array(out, float)

    def rule(self, size, kind):
        """Fill up the demand seen so far, best sales per cost first. An unseen store counts as average."""
        mean = (self.total.sum()+7)/(self.count.sum()+1)
        want, picks, left = (self.total+mean*.5)/(self.count+.5), [], float(size)
        while True:
            have, cost = np.bincount(np.asarray(picks, int), minlength=self.cfg.n), self.costs(picks)
            gain = np.clip(want-have*self.cfg.crate, 0, self.cfg.crate)/cost
            gain[cost > left+1e-9] = 0
            i = int(gain.argmax())
            if gain[i] <= 0:
                return picks
            left -= cost[i]
            picks.append(i)


class Treatment(Problem):
    Env = TreatmentEnv

    def __init__(self, cfg, env):
        self.edges = np.array(np.nonzero(env.adj))
        self.static = (env.adj.sum(1)/5)[:, None]
        self.smooth = np.zeros(cfg.n)
        super().__init__(cfg, env)

    def reset_day(self, rec):
        n = self.cfg.n
        if rec is None:
            self.day = np.zeros((n, 4))
            return
        self.smooth = np.where(rec.treated, 0, .7*self.smooth)+rec.cases
        self.day = np.column_stack([rec.treated, rec.cases, *flags(n, rec.report, self.cfg.survey)])

    def rule(self, size, kind):
        """Most recent cases first, counting cases next door as well."""
        near = self.env.adj @ self.smooth/self.env.adj.sum(1)
        return np.argsort(-(self.smooth+.3*near), kind="stable")[:size].tolist()


KINDS = {"aim": Aim, "rpp": Rpp, "stock": Stock, "treatment": Treatment}
RULES = {"aim": ("score", "degree"), "rpp": ("greedy", "insert"), "stock": ("sales",), "treatment": ("cases",)}


def start(task, seed):
    """The public view of a new episode."""
    kind = KINDS[task.split("-")[0]]
    return kind(TASKS[task], kind.Env(TASKS[task], seed))


def pace(rule, cfg, day, cash):
    """The three budget rules of IM/Agent.py, in whole units of cost."""
    cash = int(cash+1e-9)
    if day == cfg.days-1:
        return cash if rule != "normal" or day == 0 else 0
    if rule == "normal":
        return cash if day == 0 else 0
    if rule == "average":
        return min(cash, max(int(cfg.budget/cfg.days), 1))
    period = 5
    return min(cash, int(cfg.budget/max(1, cfg.days//period))) if day % period == 0 else 0


def rule_episode(task, seed, rule, kind):
    p, total, spent = start(task, seed), 0., []
    while p.env.days_left:
        size = pace(rule, p.cfg, p.env.day, float(p.env.remaining))
        picks = p.rule(size, kind) if size else []
        cash = p.env.remaining
        total += p.step(picks)[1]
        spent.append(float(cash-p.env.remaining))
    return total, spent
