"""Online order-up-to simulator for native DSIRP data. See dsirp_native.jl for independent scoring."""
from functools import lru_cache
import json

import numpy as np
from agent import Decision, ROOT

DATA = ROOT / "tmp/ws_dsirp_data"
FILES = sorted(DATA.glob("*.json"))
FEATURES = 19


@lru_cache(None)
def instance(path):
    d = json.loads(path.read_text(encoding='utf-8'))
    return {k: np.asarray(v, dtype=float) if isinstance(v, list) else v for k,v in d.items()}


@lru_cache(None)
def tsp(path):
    """Held-Karp on a single depot and the exact subset selected by WS."""
    dist = instance(path)["dist"]

    @lru_cache(None)
    def reach(nodes, last):
        if not nodes:
            return float(dist[0,last]), (last,)
        return min((cost + dist[prev,last], route + (last,))
                   for prev in nodes
                   for cost, route in [reach(nodes - {prev}, prev)])

    @lru_cache(None)
    def tour(nodes):
        if not nodes:
            return 0., ()
        return min((cost + dist[last,0], route)
                   for last in nodes
                   for cost, route in [reach(nodes - {last}, last)])

    return tour


class DSIRP:
    horizon, scale = 10, 3000.

    def __init__(self, path, rng=None):
        d = instance(path)
        self.d, self.t, self.tour = d, 0, tsp(path)
        self.inv = d["initial"].copy()
        self.n = len(self.inv)
        hist = d["hist"]
        test = rng is None
        start = hist.shape[1] if test else int(rng.integers(20, hist.shape[1]-self.horizon+1))
        self.hist = hist[:, :start]
        self.real = d["test"] if test else hist[:, start:start+self.horizon]
        self.ctx = np.zeros((self.n, self.horizon, 8))
        if "context_hist" in d:
            self.ctx = (d["context_test"] if test else
                        d["context_hist"][:, start:start+self.horizon]) / 5.
        assert self.real.shape == (self.n, self.horizon)

    def observe(self):
        d = self.d
        top, dist = d["maximum"], d["dist"]
        q = top - self.inv
        # Only previous realizations and currently revealed covariates are used.
        features = np.column_stack([d["xy"][1:]/dist.max(), dist[0,1:]/dist.max(),
                       self.inv/top, q/d["cap"], d["hold"]*10, top/d["cap"],
                       self.hist.mean(1)/top, self.hist.std(1)/top, self.ctx[:,self.t]])
        return Decision(features, dist[1:,1:], (10-self.t)/10, loads=q, cap=d["cap"])

    def step(self, selected):
        d = self.d
        delivery = (d["maximum"] - self.inv) * selected
        load = float(delivery.sum())
        assert np.all(delivery >= -1e-9) and load <= d["cap"] + 1e-9
        travel, route = self.tour(frozenset((np.flatnonzero(selected)+1).tolist()))
        demand = self.real[:, self.t]
        after = self.inv + delivery - demand
        self.inv = np.maximum(after, 0.)
        lost = np.maximum(-after, 0.)
        holding, shortage = float(self.inv @ d["hold"]), float(lost @ d["penalty"])
        self.hist = np.column_stack([self.hist, demand])
        self.t += 1
        return dict(cost=holding+shortage+travel, travel=float(travel), holding=holding,
                    shortage=shortage, load=load, route=list(route),
                    demand=float(demand.sum()), lost=float(lost.sum()))

    def report(self, days):
        totals = {k:sum(day[k] for day in days) for k in ("cost","holding","shortage","travel","demand","lost")}
        return dict(instance=self.d["name"], family=self.d["name"].split("-")[0],
                    **totals, fill_rate=1-totals["lost"]/totals["demand"], days=days)


def training(rng, total):
    assert len(FILES) == 30
    for i in range(total):
        if i % len(FILES) == 0:
            order = rng.permutation(len(FILES))
        yield DSIRP(FILES[order[i % len(FILES)]], rng)


def testing():
    for path in FILES:
        yield DSIRP(path)
