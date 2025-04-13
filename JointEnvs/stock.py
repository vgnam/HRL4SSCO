"""Perishable stock delivery with censored demand.

A maps stores to crates. Sales are public, lost demand is not: when a store sells
out, only monitoring reports its true demand of the day. With scope="zone" a team
also reports the demand of unvisited stores in the zone of its delivery site.
"""
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral

import numpy as np

from .base import JointEnv, poisson_table, quantile


@dataclass(frozen=True)
class StockConfig:
    n: int = 40
    days: int = 10
    budget: float = 40
    groups: int = 4
    zones: int = 8
    crate: int = 4                       # units per crate
    max_crates: int = 4
    zone_fee: float = 1.                 # once per zone visited in a day
    stop_fee: float = .5                 # per store
    crate_fee: float = .5
    price: float = .25                   # extra cost of monitoring one store
    scope: str = "zone"                  # or "store"
    rates: tuple = (2., 6., 14.)         # daily demand of a store by hidden level
    # Hidden group law: distribution of store levels.
    mixes: tuple = ((.8, .15, .05), (.34, .33, .33), (.05, .15, .8))

    def __post_init__(self):
        if self.scope not in ("store", "zone"):
            raise ValueError("Unknown monitoring scope")

    @property
    def min_cost(self):
        return self.zone_fee + self.stop_fee + self.crate_fee


@dataclass(frozen=True)
class StockRecord:
    """Everything public about one finished day."""
    crates: np.ndarray
    sales: np.ndarray                    # -1 where nothing was delivered
    report: dict                         # store -> true demand, only covered stores


class StockEnv(JointEnv):
    def __init__(self, cfg, seed):
        super().__init__(cfg, seed)
        self.zone = self._rng.permutation(np.arange(cfg.n) % cfg.zones)
        self._law = self._law_rng.integers(len(cfg.mixes), size=cfg.groups)
        mix = np.asarray(cfg.mixes)[self._law[self.group]]
        u = self._law_rng.random(cfg.n)
        self._level = np.minimum((u[:, None] >= mix.cumsum(1)).sum(1), len(cfg.rates)-1)
        self._pmf = poisson_table(cfg.rates)

    def cost(self, action):
        c = self.cfg
        zones = {int(self.zone[i]) for i in action}
        return (len(zones)*Fraction(str(c.zone_fee)) + len(action)*Fraction(str(c.stop_fee))
                + sum(action.values())*Fraction(str(c.crate_fee)))

    def step(self, action, monitors=(), *, reveal=True):
        action = dict(action)
        sites = self._nodes(action, "A")
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral)
               or not 1 <= v <= self.cfg.max_crates for v in action.values()):
            raise ValueError("Crates must be integers in 1..max_crates")
        monitors = self._pay(sites, monitors, self.cost(action))
        demand = quantile(self._pmf, self._level, self._noise[self.day, 0])
        crates = np.zeros(self.cfg.n, int)
        crates[sites] = [action[i] for i in sites]
        sales = np.where(crates > 0, np.minimum(demand, crates*self.cfg.crate), -1)
        covered = monitors
        if self.cfg.scope == "zone":
            covered = np.flatnonzero(np.isin(self.zone, self.zone[monitors]))
        report = {int(i): int(demand[i]) for i in covered} if reveal else {}
        self.day += 1
        return (StockRecord(crates, sales, report), float(sales[crates > 0].sum()),
                self.day == self.cfg.days)


class StockFilter:
    """Exact posterior given the finite family. A diagnostic, not a policy input."""

    def __init__(self, cfg, group):
        self.cfg, self.group = cfg, np.asarray(group)
        self.pmf = poisson_table(cfg.rates)
        self.tail = self.pmf[:, ::-1].cumsum(1)[:, ::-1]          # P(D >= k)
        self.log_mix = np.log(np.asarray(cfg.mixes))
        self.loglik = np.zeros((cfg.n, len(cfg.rates)))

    def update(self, rec):
        for i in sorted(set(np.flatnonzero(rec.crates)) | set(rec.report)):
            if i in rec.report:
                like = self.pmf[:, rec.report[i]]
            elif rec.sales[i] < rec.crates[i]*self.cfg.crate:
                like = self.pmf[:, rec.sales[i]]
            else:
                like = self.tail[:, rec.sales[i]]
            self.loglik[i] += np.log(like.clip(1e-300))

    def posterior(self):
        """P(law | history) per group and P(level | history) per store."""
        joint = self.log_mix[None] + self.loglik[:, None]            # store, law, level
        top = joint.max(2, keepdims=True)
        mass = np.exp(joint-top)
        evidence = top[..., 0] + np.log(mass.sum(2))
        logp = np.zeros((self.cfg.groups, len(self.log_mix)))
        np.add.at(logp, self.group, evidence)
        law = np.exp(logp-logp.max(1, keepdims=True))
        law /= law.sum(1, keepdims=True)
        level = (law[self.group][..., None] * mass/mass.sum(2, keepdims=True)).sum(1)
        return law, level


def plan_stock(cfg, zone, level, limit):
    """Greedy expected sales per unit of cost, with zone bundles to share the fee."""
    pmf = poisson_table(cfg.rates)
    k = np.arange(pmf.shape[1])
    loads = np.arange(1, cfg.max_crates+1)
    sales = np.stack([(pmf*np.minimum(k, c*cfg.crate)).sum(1) for c in loads], 1)
    value = level @ sales                                            # store, load
    cost = cfg.stop_fee + cfg.crate_fee*loads
    best = (value/cost).argmax(1)
    v0, c0 = value[np.arange(len(level)), best], cost[best]
    action, left, opened = {}, float(limit), set()
    while True:
        pick, density = None, 0.
        for z in range(cfg.zones):
            free = [i for i in np.flatnonzero(zone == z) if i not in action]
            free.sort(key=lambda i: -v0[i]/c0[i])
            fee = 0. if z in opened else cfg.zone_fee
            v = c = 0.
            for m, i in enumerate(free):
                v, c = v+v0[i], c+c0[i]
                if c+fee > left+1e-9:
                    break
                if v/(c+fee) > density:
                    pick, density = ([(i, best[i]+1) for i in free[:m+1]], c+fee, z), v/(c+fee)
            # Affordable smaller loads when the preferred one does not fit.
            for i in free:
                for j, load in enumerate(loads):
                    if cost[j]+fee <= left+1e-9 and value[i, j]/(cost[j]+fee) > density:
                        pick, density = ([(i, load)], cost[j]+fee, z), value[i, j]/(cost[j]+fee)
        for i, c in action.items():
            for load in range(c+1, cfg.max_crates+1):
                extra = (load-c)*cfg.crate_fee
                gain = (value[i, load-1]-value[i, c-1])/extra
                if extra <= left+1e-9 and gain > density:
                    pick, density = ([(i, load)], extra, zone[i]), gain
        if pick is None:
            return {int(i): int(c) for i, c in action.items()}
        action.update(pick[0])
        left -= pick[1]
        opened.add(pick[2])
