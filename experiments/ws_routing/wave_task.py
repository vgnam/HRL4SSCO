"""DDWP paper environment. The routing step is part of the WS policy."""
import sys
from functools import lru_cache
from time import perf_counter

import numpy as np
from numba import njit
from agent import Decision, ROOT

BASE = ROOT / "dynamic-dispatch-waves"
sys.path[:0] = [str(ROOT / "tmp/ws_deps"), str(BASE)]
from experiments.paper import configure_environment
from ddwp.read import read
from ddwp.sampling import SAMPLING_METHODS

MAPS = sorted((BASE / "instances/hg").glob("*.txt"))
FEATURES = 12


@njit
def insert(order, mat, tw, demand, capacity, service, release):
    """Cheapest feasible insertion in deadline order, including opening a route."""
    n = len(order)
    routes = np.zeros((n, n+2), np.int64)
    sizes = np.zeros(n, np.int64)
    loads = np.zeros(n, np.int64)
    count = 0
    for u in order:
        best, rbest, pos = mat[0,u] + mat[u,0], count, 1
        for r in range(count):
            if loads[r] + demand[u] > capacity:
                continue
            size = sizes[r]
            for j in range(1, size+2):
                a, b = routes[r,j-1], routes[r,j]
                delta = mat[a,u] + mat[u,b] - mat[a,b]
                if delta > best:
                    continue
                start = max(tw[0,0], release[u])
                for i in range(1, size+1):
                    start = max(start, release[routes[r,i]])
                clock, prev, ok = start + service[0], 0, True
                for i in range(1, size+3):
                    v = u if i == j else routes[r,i-int(i>j)]
                    clock = max(clock + mat[prev,v], tw[v,0])
                    if clock > tw[v,1]:
                        ok = False
                        break
                    clock += service[v]
                    prev = v
                if ok:
                    best, rbest, pos = delta, r, j
        if rbest == count:
            count += 1
        for j in range(sizes[rbest], pos-1, -1):
            routes[rbest,j+1] = routes[rbest,j]
        routes[rbest,pos] = u
        sizes[rbest] += 1
        loads[rbest] += demand[u]
    return routes[:count], sizes[:count]


def route(inst, selected):
    ids = np.flatnonzero(selected) + 1
    order = ids[np.argsort(inst.time_windows[ids,1], kind="stable")]
    route_mat, sizes = insert(order, inst.duration_matrix, inst.time_windows,
                              inst.demands, inst.capacity, inst.service_times, inst.release_times)
    action = [inst.request_idx[r[1:n+1]].tolist() for r, n in zip(route_mat, sizes)]
    assert sorted(u for r in action for u in r) == sorted(inst.request_idx[ids].tolist())
    return action


@lru_cache(None)
def base_map(path):
    return read(path, "solomon")


class DDWP:
    horizon, scale = 8, 10000.

    def __init__(self, path, seed):
        self.name, self.seed = path.stem, seed
        self.env = configure_environment(seed, base_map(path), 5., SAMPLING_METHODS["TW2"], [75]*8)
        self.state, self.info = self.env.reset()

    def observe(self):
        s = self.state
        a = s.epoch_instance
        d = a.duration_matrix
        t = s.departure_time
        xy = (a.coords[1:] - a.coords[0]) / max(1., np.abs(self.info.static_instance.coords).max())
        x = np.column_stack([xy, a.demands[1:]/a.capacity, a.service_times[1:]/600.,
                             (a.time_windows[1:] - t)/4800., (t-a.release_times[1:])/4800.,
                             d[0,1:]/600., a.must_dispatch[1:], np.full(a.num_requests, a.num_requests/600.)])
        return Decision(x, d[1:,1:], (8-s.current_epoch)/8, must=a.must_dispatch[1:])

    def step(self, selected):
        inst = self.state.epoch_instance
        assert np.all(selected[inst.must_dispatch[1:]])
        action = route(inst, selected)
        elapsed = perf_counter() - self.env.start_time_epoch
        self.state, reward, done = self.env.step(action)
        return dict(cost=int(-reward), active=inst.num_requests, served=int(selected.sum()),
                    required=int(inst.must_dispatch.sum()), routes=action, seconds=round(elapsed,6))

    def report(self, days):
        delivered = [u for d in days for r in d["routes"] for u in r]
        assert self.env.is_done and sorted(delivered) == self.env.req_idx[1:].tolist()
        assert sum(d["cost"] for d in days) == sum(self.env.final_costs.values())
        return dict(instance=self.name, seed=self.seed, cost=int(sum(self.env.final_costs.values())),
                    served=len(delivered), routes=sum(len(d["routes"]) for d in days), days=days)


def training(rng, total):
    for i in range(total):
        if i % len(MAPS) == 0:
            order = rng.permutation(len(MAPS))
        yield DDWP(MAPS[order[i % len(MAPS)]], 10001+i)


def testing():
    for path in MAPS:
        for seed in range(1, 11):
            yield DDWP(path, seed)


def replay(rows):
    for env, row in zip(testing(), rows, strict=True):
        assert (env.name, env.seed) == (row["instance"], row["seed"])
        for d in row["days"]:
            env.state, reward, done = env.env.step(d["routes"])
            assert -reward == d["cost"]
        assert env.report(row["days"])["cost"] == row["cost"]
