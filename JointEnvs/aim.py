"""Adaptive influence maximization with a hidden threshold for every person.

A is a set of seeds. A person adopts, with the hidden daily chance of the group, once
enough neighbors are active. `mixes` is the hidden group law: how the thresholds of its
members are distributed. With mixes=SHARED all members of a group have one threshold,
which is the original hidden AIM. Adoptions are public. A monitored seed also reports
on its neighbors that are inactive just after seeding, before the diffusion of the day.
"""
from dataclasses import dataclass
from fractions import Fraction

import networkx as nx
import numpy as np

from .base import JointEnv

SHARED = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
PERSONAL = ((.8, .15, .05), (.34, .33, .33), (.05, .15, .8))      # as in the stock task


@dataclass(frozen=True)
class AimConfig:
    n: int = 500
    days: int = 20
    budget: float = 25
    groups: int = 4
    degree: int = 8
    rewire: float = .1
    price: float = .5
    thresholds: tuple = (2, 3, 4)
    mixes: tuple = PERSONAL
    chances: tuple = (.1, .3, .6)        # hidden daily adoption chance of the group
    report: str = "bit"                  # "bit": threshold met today? "level": which threshold
    error: float = .1                    # wrong bit, or each wrong level

    def __post_init__(self):
        if self.report not in ("bit", "level"):
            raise ValueError("Unknown report")

    @property
    def min_cost(self):
        return 1.


@dataclass(frozen=True)
class AimRecord:
    """Everything public about one finished day."""
    seeds: np.ndarray
    adopted: np.ndarray                  # natural adoptions of the day
    exposure: np.ndarray                 # active neighbors just after seeding
    waiting: np.ndarray                  # inactive just after seeding
    report: dict                         # person -> bit or threshold index


class AimEnv(JointEnv):
    def __init__(self, cfg, seed):
        super().__init__(cfg, seed)
        graph = nx.watts_strogatz_graph(cfg.n, cfg.degree, cfg.rewire,
                                        seed=int(self._rng.integers(2**31)))
        self.adj = nx.to_numpy_array(graph, nodelist=range(cfg.n), weight=None).astype(bool)
        self._links = self.adj.astype(np.float32)
        self._mix = self._law_rng.integers(len(cfg.mixes), size=cfg.groups)
        self._chance = self._law_rng.integers(len(cfg.chances), size=cfg.groups)
        cut = np.asarray(cfg.mixes).cumsum(1)[self._mix[self.group]]
        self._level = np.minimum((self._law_rng.random(cfg.n)[:, None] >= cut).sum(1),
                                 len(cfg.thresholds)-1)
        self.active = np.zeros(cfg.n, bool)

    def cost(self, action):
        return Fraction(len(action))

    def step(self, action, monitors=(), *, reveal=True):
        cfg, sites = self.cfg, self._nodes(action, "A")
        if self.active[sites].any():
            raise ValueError("Cannot seed an active person")
        monitors = self._pay(sites, monitors, self.cost(sites))
        seeds = np.zeros(cfg.n, bool)
        seeds[sites] = True
        after = self.active | seeds
        exposure = (self._links @ after.astype(np.float32)).round().astype(int)
        ready = exposure >= np.asarray(cfg.thresholds)[self._level]
        chance = np.asarray(cfg.chances)[self._chance[self.group]]
        adopted = ~after & ready & (self._noise[self.day, 0] < chance)
        seen = self.adj[monitors].any(0) & ~after if monitors and reveal else np.zeros(cfg.n, bool)
        # One shared draw per person and day, however many monitors reach the person.
        u = self._measure[self.day]
        if cfg.report == "bit":
            value = ready ^ (u < cfg.error)
        else:
            value = np.where(u < cfg.error, self._level+1,
                             np.where(u < 2*cfg.error, self._level+2, self._level)) % 3
        self.active = after | adopted
        self.day += 1
        record = AimRecord(seeds, adopted, exposure, ~after,
                           {int(i): int(value[i]) for i in np.flatnonzero(seen)})
        return record, float(seeds.sum()+adopted.sum()), self.day == cfg.days


class AimFilter:
    """Exact: people are independent given the group laws and the public exposures."""
    def __init__(self, cfg, group):
        self.cfg, self.group = cfg, np.asarray(group)
        self.log_mix = np.log(np.asarray(cfg.mixes)+1e-300)
        self.loglik = np.zeros((cfg.n, len(cfg.chances), len(cfg.thresholds)))

    def update(self, rec):
        cfg = self.cfg
        ready = rec.exposure[:, None] >= np.asarray(cfg.thresholds)
        p = np.asarray(cfg.chances)[None, :, None]*ready[:, None]
        like = np.where(rec.adopted[:, None, None], p, 1-p)
        for i, z in rec.report.items():
            if cfg.report == "bit":
                like[i] *= np.where(ready[i] == bool(z), 1-cfg.error, cfg.error)
            else:
                like[i] *= np.where(np.arange(3) == z, 1-2*cfg.error, cfg.error)
        self.loglik[rec.waiting] += np.log(like[rec.waiting].clip(1e-300))

    def posterior(self):
        """P(mix, chance | history) per group, P(level | mix, chance, history) per person."""
        joint = self.log_mix[None, :, None]+self.loglik[:, None]        # person, mix, chance, level
        top = joint.max(3, keepdims=True)
        mass = np.exp(joint-top)
        logp = np.zeros((self.cfg.groups, *joint.shape[1:3]))
        np.add.at(logp, self.group, top[..., 0]+np.log(mass.sum(3)))
        law = np.exp(logp-logp.max((1, 2), keepdims=True))
        return law/law.sum((1, 2), keepdims=True), mass/mass.sum(3, keepdims=True)
