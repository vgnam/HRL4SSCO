"""Budget, validation and random streams shared by the joint environments.

Contract, as in the general formulation:
* (A, M) is committed before any outcome of the day, with M a subset of U(A).
* cost(A) + price*|M| never exceeds the cash left. The reward is not charged again.
* M changes neither the physical state nor the reward. reveal=False charges the
  same cash and withholds the report.
"""
from fractions import Fraction
from numbers import Integral

import numpy as np


def poisson_table(rates, size=80):
    """pmf[rate, k]. The last column holds the (negligible) remaining tail."""
    k = np.arange(size)
    logfact = np.concatenate(([0.], np.cumsum(np.log(np.arange(1, size)))))
    rates = np.asarray(rates, float)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(k == 0, 0., k*np.log(rates)) - rates - logfact
    pmf = np.exp(logp)
    pmf[:, -1] += np.clip(1 - pmf.sum(1), 0, None)
    return pmf


def binomial_table(size, probs):
    k = np.arange(size+1)
    lf = np.concatenate(([0.], np.cumsum(np.log(np.arange(1, size+1)))))
    p = np.asarray(probs, float)[:, None]
    return np.exp(lf[size]-lf[k]-lf[size-k]) * p**k * (1-p)**(size-k)


def quantile(pmf, rows, u):
    """Inverse CDF draws, so that paired policies share the same uniforms."""
    cdf = pmf.cumsum(1)[rows]
    return np.minimum((u[..., None] >= cdf).sum(-1), pmf.shape[1]-1)


class JointEnv:
    def __init__(self, cfg, seed):
        self.cfg = cfg
        # instance, law and state, physical noise, measurement noise
        streams = np.random.SeedSequence(seed).spawn(4)
        self._rng, self._law_rng, noise, measure = map(np.random.default_rng, streams)
        self._noise = noise.random((cfg.days, 3, cfg.n))
        self._measure = measure.random((cfg.days, cfg.n))
        self.group = self._rng.integers(cfg.groups, size=cfg.n)
        self._cash = Fraction(str(cfg.budget))
        self.day = 0

    @property
    def remaining(self):
        return self._cash

    @property
    def days_left(self):
        return self.cfg.days - self.day

    def _nodes(self, ids, name):
        ids = list(ids)
        if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral)
               or not 0 <= i < self.cfg.n for i in ids) or len(set(ids)) != len(ids):
            raise ValueError(f"{name} needs distinct valid node IDs")
        return [int(i) for i in ids]

    def _pay(self, sites, monitors, cost):
        """Validate everything before changing any state."""
        if self.day >= self.cfg.days:
            raise RuntimeError("Episode over")
        monitors = self._nodes(monitors, "M")
        if not set(monitors) <= set(sites):
            raise ValueError("M must be a subset of the intervention sites")
        total = cost + len(monitors)*Fraction(str(self.cfg.price))
        if total > self._cash:
            raise ValueError("Combined cost exceeds the remaining budget")
        self._cash -= total
        return monitors
