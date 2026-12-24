"""Route planning with hidden price laws, on the rules of RPP/Env.py.

A is an ordered route. A visited city pays its price once and is then gone. The other prices
drift by the hidden law of their public region: a daily trend and a noise width. All start
prices are public. Later prices are seen for free only around the end of the route
(scope="local") or everywhere (scope="full"). A monitored stop reports the new prices around it.

As in RPP/Env.py: eta*(k-1)^2 for k stops, a penalty for distance above a daily limit, distances
over the largest one, and on the last day the route returns to the start. Unlike RPP/Env.py an
empty day passes like any other, since waiting is a legal decision.
"""
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .base import JointEnv


@dataclass(frozen=True)
class RppConfig:
    n: int = 100
    days: int = 10
    budget: float = 20
    groups: int = 4                      # regions: nearest of four random centers
    price: float = .5                    # extra cost of one monitored stop
    scope: str = "local"
    radius: float = .15                  # view around a stop, over the largest distance
    eta: float = .1
    limit: float = 1.5
    penalty: float = 5.
    floor: float = .3
    laws: tuple = ((-.03, .02), (-.03, .08), (0., .02), (0., .08), (.03, .02), (.03, .08))  # trend, width

    def __post_init__(self):
        if self.scope not in ("local", "full"):
            raise ValueError("Unknown scope")

    @property
    def min_cost(self):
        return 1.


@dataclass(frozen=True)
class RppRecord:
    route: tuple
    gains: np.ndarray                    # price collected per city today
    fee: float                           # kappa: length and distance penalties
    seen: dict                           # city -> new price, free
    report: dict                         # city -> new price, paid


class RppEnv(JointEnv):
    def __init__(self, cfg, seed):
        super().__init__(cfg, seed)
        self.xy = self._rng.random((cfg.n, 2))
        dist = np.linalg.norm(self.xy[:, None]-self.xy[None], axis=2)
        self.dist = dist/dist.max()
        self.group = np.linalg.norm(self.xy[:, None]-self._rng.random((cfg.groups, 2))[None], axis=2).argmin(1)
        self.start_prices = self._rng.uniform(.5, 1., cfg.n)
        self.near = self.dist <= cfg.radius
        self._law = self._law_rng.integers(len(cfg.laws), size=cfg.groups)
        self._price = self.start_prices.copy()
        self.open = np.ones(cfg.n, bool)
        self.open[0] = False
        self.at = 0

    def cost(self, action):
        return Fraction(len(action))

    def fee(self, route):
        return route_fee(self.cfg, self.dist, self.at, route, self.days_left == 1)

    def step(self, action, monitors=(), *, reveal=True):
        cfg, route = self.cfg, self._nodes(action, "A")
        if not self.open[route].all():
            raise ValueError("City already visited")
        monitors = self._pay(route, monitors, self.cost(route))
        gains, fee = np.zeros(cfg.n), self.fee(route)
        gains[route] = self._price[route]
        self.open[route] = False
        trend, width = np.asarray(cfg.laws)[self._law[self.group]].T
        move = trend+width*(2*self._noise[self.day, 0]-1)
        self._price = np.maximum(self._price+move, cfg.floor)
        if route:
            self.at = route[-1]
        view = self.open & (self.near[self.at] if cfg.scope == "local" else True)
        paid = self.open & self.near[monitors].any(0) if monitors and reveal else np.zeros(cfg.n, bool)
        self.day += 1
        tell = lambda mask: {int(i): float(self._price[i]) for i in np.flatnonzero(mask)}
        return RppRecord(tuple(route), gains, fee, tell(view), tell(paid)), float(gains.sum()-fee), self.day == cfg.days


def route_fee(cfg, dist, at, route, last):
    if not len(route):
        return 0.
    stops = [at, *route, *([0] if last else [])]
    length = sum(dist[a, b] for a, b in zip(stops, stops[1:]))
    return cfg.eta*(len(route)-1)**2+cfg.penalty*max(0., length-cfg.limit)


def plan_route(cfg, dist, at, value, size, last):
    """Greedy: insert the city with the best value minus extra distance penalty, `size` times."""
    route, value = [], value.astype(float).copy()
    home = [0] if last else []
    for _ in range(size):
        stops = np.array([at, *route, *home])
        length = dist[stops[:-1], stops[1:]].sum()
        # Extra length of putting v at each place. The end of an open route is one more place.
        extra = [dist[a]+dist[b]-dist[a, b] for a, b in zip(stops, stops[1:])]
        if not last:
            extra.append(dist[stops[-1]])
        extra = np.array(extra)
        place, best = extra.argmin(0), extra.min(0)
        over = np.maximum(length+best-cfg.limit, 0)-max(length-cfg.limit, 0)
        gain = value-cfg.penalty*over-1e-3*best
        v = int(gain.argmax())
        if not np.isfinite(gain[v]):
            break
        route.insert(int(place[v]), v)
        value[v] = -np.inf
    return route
