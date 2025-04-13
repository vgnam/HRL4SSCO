"""Repeated community treatment with under-reported infections.

A is a set of villages treated today. Noisy clinical case counts are public for
every village. A monitored team also surveys its closed neighborhood, which
reveals untreated neighbors that the next rounds can target.
"""
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .base import JointEnv, binomial_table, poisson_table, quantile


@dataclass(frozen=True)
class TreatmentConfig:
    n: int = 40
    days: int = 12
    budget: float = 72
    groups: int = 4
    neighbors: int = 4                   # nearest villages, then symmetrized
    price: float = .5                    # extra cost of one survey team
    burden: tuple = (0., 1., 3., 6.)     # infection burden by hidden level
    start: tuple = (.4, .3, .2, .1)
    reporting: float = .1                # expected reported cases per unit of burden
    cure: float = .9                     # a treated village returns to level 0
    protection: float = .6               # reduction of rise when all neighbors are treated
    rises: tuple = (.05, .2, .5)         # hidden group law: daily chance to go up a level
    survey: int = 20
    prevalence: tuple = (.01, .1, .25, .5)

    @property
    def min_cost(self):
        return 1.


@dataclass(frozen=True)
class TreatmentRecord:
    treated: np.ndarray
    cases: np.ndarray                    # public for every village
    report: dict                         # village -> positives in the survey


def village_graph(cfg, rng):
    xy = rng.random((cfg.n, 2))
    dist = np.linalg.norm(xy[:, None]-xy[None], axis=2)
    np.fill_diagonal(dist, np.inf)
    adj = np.zeros((cfg.n, cfg.n), bool)
    adj[np.arange(cfg.n)[:, None], np.argsort(dist, 1)[:, :cfg.neighbors]] = True
    return adj | adj.T


def coverage(adj, treated):
    return adj @ treated.astype(float) / adj.sum(1)


class TreatmentEnv(JointEnv):
    def __init__(self, cfg, seed):
        super().__init__(cfg, seed)
        self.adj = village_graph(cfg, self._rng)
        self._law = self._law_rng.integers(len(cfg.rises), size=cfg.groups)
        cut = np.cumsum(cfg.start)
        self._level = np.minimum((self._law_rng.random(cfg.n)[:, None] >= cut).sum(1),
                                 len(cut)-1)
        self._cases = poisson_table(np.asarray(cfg.burden)*cfg.reporting)
        self._positives = binomial_table(cfg.survey, cfg.prevalence)

    def cost(self, action):
        return Fraction(len(action))

    def step(self, action, monitors=(), *, reveal=True):
        cfg, sites = self.cfg, self._nodes(action, "A")
        monitors = self._pay(sites, monitors, self.cost(sites))
        treated = np.zeros(cfg.n, bool)
        treated[sites] = True
        cured, rises, reported = self._noise[self.day]
        level = np.where(treated & (cured < cfg.cure), 0, self._level)
        p = np.asarray(cfg.rises)[self._law[self.group]]
        p = p*(1-cfg.protection*coverage(self.adj, treated))
        self._level = np.minimum(level+(rises < p), len(cfg.burden)-1)
        cases = quantile(self._cases, self._level, reported)
        # One shared record per village and day, however many teams cover it.
        positives = quantile(self._positives, self._level, self._measure[self.day])
        seen = np.zeros(cfg.n, bool)
        if monitors and reveal:
            seen = self.adj[monitors].any(0)
            seen[monitors] = True
        self.day += 1
        record = TreatmentRecord(treated, cases,
                                 {int(i): int(positives[i]) for i in np.flatnonzero(seen)})
        return record, -float(cases.sum()), self.day == cfg.days


class TreatmentFilter:
    """Exact: villages are independent given the group laws and the public actions."""

    def __init__(self, cfg, group, adj):
        self.cfg, self.group, self.adj = cfg, np.asarray(group), adj
        self.belief = np.tile(np.asarray(cfg.start), (cfg.n, len(cfg.rises), 1))
        self.logev = np.zeros((cfg.n, len(cfg.rises)))
        self.cases = poisson_table(np.asarray(cfg.burden)*cfg.reporting)
        self.positives = binomial_table(cfg.survey, cfg.prevalence)

    def update(self, rec):
        cfg = self.cfg
        b = self.belief.copy()
        b[rec.treated] *= 1-cfg.cure
        b[rec.treated, :, 0] += cfg.cure
        p = np.asarray(cfg.rises)*(1-cfg.protection*coverage(self.adj, rec.treated))[:, None]
        up = b[:, :, :-1]*p[..., None]
        b[:, :, :-1] -= up
        b[:, :, 1:] += up
        like = self.cases[:, rec.cases].T.copy()
        for i, y in rec.report.items():
            like[i] *= self.positives[:, y]
        b *= like[:, None]
        total = b.sum(2)
        self.logev += np.log(total.clip(1e-300))
        self.belief = b/total.clip(1e-300)[..., None]

    def posterior(self):
        """P(law | history) per group, and P(level | law, history) per village."""
        logp = np.zeros((self.cfg.groups, len(self.cfg.rises)))
        np.add.at(logp, self.group, self.logev)
        law = np.exp(logp-logp.max(1, keepdims=True))
        return law/law.sum(1, keepdims=True), self.belief


def plan_treatment(cfg, group, adj, law, belief, days_left, limit):
    """Greedy reduction of expected future cases if no later treatment follows."""
    rises = np.asarray(cfg.rises)
    daily = np.asarray(cfg.burden)*cfg.reporting
    future = np.zeros((len(rises), len(daily)))
    def shift(x):
        return np.concatenate((x[:, 1:], x[:, -1:]), 1)
    for _ in range(days_left-1):
        g = daily+future
        future = g+rises[:, None]*(shift(g)-g)
    g = daily+future
    step = shift(g)-g
    treated_belief = belief*(1-cfg.cure)
    treated_belief[..., 0] += cfg.cure
    w = law[group]
    # Expected cost is stay + rise*(1-protection*coverage)*jump for each village.
    stay = [(w*(b*g).sum(2)).sum(1) for b in (belief, treated_belief)]
    jump = [(w*rises*(b*step).sum(2)).sum(1) for b in (belief, treated_belief)]
    degree, chosen = adj.sum(1), np.zeros(cfg.n, bool)
    for _ in range(min(int(limit), cfg.n)):
        keep = 1-cfg.protection*coverage(adj, chosen)
        own = stay[0]-stay[1]+keep*(jump[0]-jump[1])
        spill = adj @ (cfg.protection/degree*np.where(chosen, jump[1], jump[0]))
        gain = np.where(chosen, -np.inf, own+spill)
        i = int(gain.argmax())
        if gain[i] <= 1e-12:
            break
        chosen[i] = True
    return [int(i) for i in np.flatnonzero(chosen)]
