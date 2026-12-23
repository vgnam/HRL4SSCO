"""INTACT adapter for multi-day route planning / stochastic orienteering (the authors' RPP/Env.py).

Element          a city that may be visited today (the day's route is the chosen set in nearest-
                 neighbour order improved by 2-opt)
Future           the daily profit noise of every city for the days that are left
Hindsight        a plan for all remaining days with those profits known: repeatedly append the
                 (day, city) pair with the largest gain in total reward, until nothing gains or the
                 budget is gone.  Its first day is the Prophet decision; one fewer, one and two more
                 cities, and none, are tried as well.
Effect           against visiting nobody today: profit collected, minus the length of the day's route,
                 and the change in profit mass near where the day ends (what tomorrow starts next to).
Base policy      the authors' greedy, or a paced greedy that stops when a visit no longer pays; the
                 better one on simulated training instances.

The environment keeps one quirk that the simulator mirrors: a day without visits does not advance
its clock, so profits do not drift and the return leg of the last day is charged only when every
day had a visit.
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE.parent / 'flat_dqn',):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

ELL = 0.15                                                 # length scale of "near", in units of the largest distance


class Inst:
    """What does not change during an episode."""

    def __init__(self, env, knn=8):
        self.n, self.T, self.K = env.n, env.T, env.budget
        self.start = env.start_node
        self.dn = env.dist / np.max(env.dist)              # Env.cal_total_distance divides by the largest distance
        self.eta, self.cap, self.pen = env.eta, env.max_daily_distance, env.distance_penalty
        self.factor, self.floor = env.profit_factor, env.profit_min
        self.loc = (env.loc / np.max(env.loc)).astype(np.float32)
        self.near = np.exp(-self.dn / ELL)
        nb = np.argsort(self.dn, axis=1)[:, 1:knn + 1]
        self.edges = (np.repeat(np.arange(self.n), nb.shape[1]), nb.reshape(-1))


def route_length(inst, cur, route, last_day):
    if not route:
        return 0.0
    r = np.asarray(route)
    length = inst.dn[cur, r[0]] + inst.dn[r[:-1], r[1:]].sum()
    return float(length + (inst.dn[r[-1], inst.start] if last_day else 0.0))


def day_reward(inst, profit, cur, route, last_day):
    if not route:
        return 0.0
    m = len(route)
    reward = float(profit[route].sum()) - inst.eta * (m - 1) ** 2
    length = route_length(inst, cur, route, last_day)
    return reward - inst.pen * max(length - inst.cap, 0.0)


def arrange(inst, cur, nodes, last_day):
    """Order a set of cities: nearest neighbour from the current city, then 2-opt on the open path."""
    left, route, at = list(nodes), [], cur
    while left:
        j = int(np.argmin(inst.dn[at, left]))
        at = left.pop(j)
        route.append(at)
    best = route_length(inst, cur, route, last_day)
    improved = len(route) > 2
    while improved:
        improved = False
        for i in range(len(route) - 1):
            for j in range(i + 1, len(route)):
                cand = route[:i] + route[i:j + 1][::-1] + route[j + 1:]
                length = route_length(inst, cur, cand, last_day)
                if length < best - 1e-12:
                    route, best, improved = cand, length, True
    return route


def greedy_day(inst, profit, cur, budget, kind, days_left):
    """One day of a base policy.  'greedy' is RPP/Baselines.py; 'paced' stops when a visit stops paying."""
    route, at, total = [], cur, 0.0
    avail = profit > 0
    quota = budget if kind == 'greedy' else min(budget, math.ceil(budget / max(days_left, 1)) + 1)
    while len(route) < quota and avail.any():
        if kind == 'greedy':
            ok = avail & (total + inst.dn[at] <= inst.cap)
            if not ok.any():
                break
            v = int(np.argmax(np.where(ok, profit, -np.inf)))
        else:
            m = len(route)
            over = np.maximum(total + inst.dn[at] - inst.cap, 0.0) - max(total - inst.cap, 0.0)
            gain = np.where(avail, profit - inst.eta * (2 * m - 1 if m else 0) - inst.pen * over, -np.inf)
            v = int(np.argmax(gain))
            if gain[v] <= 0:
                break
        route.append(v)
        total += inst.dn[at, v]
        at = v
        avail[v] = False
    return route


def simulate(inst, profit, cur, env_t, budget, day, noise, base, first=None):
    """Days day..T-1 as Env.step plays them: `first` today (None = base policy), the base policy afterwards."""
    profit, total, used = profit.copy(), 0.0, 0
    for d in range(day, inst.T):
        last = env_t == inst.T
        if d == day and first is not None:
            route = first
        else:
            route = greedy_day(inst, profit, cur, budget, base, inst.T - d)
        if not route:
            continue
        total += day_reward(inst, profit, cur, route, last)
        budget -= len(route)
        profit[route] = 0.0
        left = profit > 0
        profit[left] = np.maximum(profit[left] + inst.factor * noise[used][left], inst.floor)
        used += 1
        cur, env_t = route[-1], env_t + 1
    return total


class RPPState:
    def __init__(self, inst, profit, cur, env_t, budget, day, base):
        self.inst, self.profit, self.cur, self.env_t, self.budget, self.day, self.base = \
            inst, profit, cur, env_t, budget, day, base
        self.n = inst.n
        self.open = profit > 0
        self.hi, self.lo = int(min(budget, self.open.sum())), 0
        self.last = env_t == inst.T
        self.mass = inst.near @ profit                      # profit within reach of each city

    def arrange(self, action):
        return arrange(self.inst, self.cur, [int(v) for v in action], self.last)

    def _end_mass(self, route):
        if not route:
            return float(self.mass[self.cur])
        end = route[-1]
        return float(self.mass[end] - (self.inst.near[end, route] * self.profit[route]).sum())

    def effect(self, action):
        if not len(action):
            return np.zeros(3)
        route = self.arrange(action)
        return np.array([self.profit[route].sum(), -route_length(self.inst, self.cur, route, self.last),
                         self._end_mass(route) - self._end_mass([])])

    def marginals(self, chosen):
        inst = self.inst
        route = self.arrange(chosen) if len(chosen) else []
        path = [self.cur] + route
        a = np.asarray(path)
        detour = inst.dn[a[-1]].copy()                      # append at the end ...
        if len(a) > 1:                                      # ... or insert between two consecutive stops
            ins = inst.dn[a[:-1]] + inst.dn[a[1:]] - inst.dn[a[:-1], a[1:]][:, None]
            detour = np.minimum(detour, ins.min(axis=0))
        end = a[-1]
        return np.column_stack([self.profit, -detour, self.mass - self.profit - self.mass[end]])

    def features(self):
        inst = self.inst
        x = np.column_stack([inst.loc, self.profit, self.open, inst.dn[self.cur], inst.dn[inst.start],
                             self.mass / max(float(self.mass.max()), 1e-9)])
        glob = np.array([(inst.T - self.day) / inst.T, self.budget / inst.K, self.env_t / inst.T], np.float32)
        return x.astype(np.float32), inst.edges, glob

    def valid(self, chosen):
        ok = self.open.copy()
        ok[list(chosen)] = False
        return ok if len(chosen) < self.hi else np.zeros(self.n, bool)

    def random_action(self, b, rng):
        idx = np.flatnonzero(self.open)
        return rng.choice(idx, size=min(b, len(idx)), replace=False).tolist()

    # ---- teacher
    def sample_future(self, rng):
        return rng.uniform(-1.0, 1.0, size=(self.inst.T - self.day, self.n))

    def hindsight(self, noise):
        inst, days = self.inst, self.inst.T - self.day
        prof = [self.profit.copy()]
        for k in range(days - 1):                          # profits if the city is still unvisited on day k
            prof.append(np.where(self.open, np.maximum(prof[-1] + inst.factor * noise[k], inst.floor), 0.0))
        routes, length = [[] for _ in range(days)], [0.0] * days
        free, left = self.open.copy(), self.hi

        def start_of(k):                                    # where day k starts: the end of the last day with a visit
            for j in range(k - 1, -1, -1):
                if routes[j]:
                    return routes[j][-1]
            return self.cur

        def next_day(k):
            for j in range(k + 1, days):
                if routes[j]:
                    return j
            return None

        def excess(x):
            return np.maximum(x - inst.cap, 0.0)

        while left > 0 and free.any():
            best = (1e-9, None, None)
            for k in range(days):
                m, at = len(routes[k]), (routes[k][-1] if routes[k] else start_of(k))
                gain = prof[k] - inst.eta * (2 * m - 1 if m else 0)
                gain = gain - inst.pen * (excess(length[k] + inst.dn[at]) - excess(length[k]))
                j = next_day(k)
                if j is not None:                           # the next day would start from the appended city
                    first = routes[j][0]
                    moved = length[j] - inst.dn[at, first] + inst.dn[:, first]
                    gain = gain - inst.pen * (excess(moved) - excess(length[j]))
                gain = np.where(free, gain, -np.inf)
                v = int(np.argmax(gain))
                if gain[v] > best[0]:
                    best = (float(gain[v]), k, v)
            _, k, v = best
            if k is None:
                break
            at = routes[k][-1] if routes[k] else start_of(k)
            j = next_day(k)
            if j is not None:
                length[j] += inst.dn[v, routes[j][0]] - inst.dn[at, routes[j][0]]
            length[k] += inst.dn[at, v]
            routes[k].append(v)
            free[v] = False
            left -= 1
        order = [v for r in routes for v in r]
        return order, len(routes[0])

    def levels(self, b_star, m):
        return sorted(b for b in {0, b_star - 1, b_star, b_star + 1, b_star + 2} if 0 <= b <= min(self.hi, m))

    def base_action(self):
        return greedy_day(self.inst, self.profit.copy(), self.cur, self.budget, self.base, self.inst.T - self.day)

    def rollout(self, action, noise):
        return simulate(self.inst, self.profit, self.cur, self.env_t, self.budget, self.day, noise, self.base,
                        self.arrange(action))


class RPPWorld:
    def __init__(self, env, problem, seed=None):
        self.env, self.problem, self.seed, self.inst = env, problem, seed, None

    def reset(self):
        if self.seed is not None:                          # test: the same noise stream for every policy
            from tasks import seed_all
            seed_all(self.seed)
        self.env.reset()
        if self.inst is None:
            self.inst = Inst(self.env)
        self.t, self.days, self.total = 0, [], 0.0

    def state(self):
        env = self.env
        return RPPState(self.inst, env.profit.copy(), int(env.current_node), int(env.t), int(env.remaining_budget),
                        self.t, self.problem.base)

    def play(self, action):
        route = self.state().arrange(action) if len(action) else []
        _, reward, _ = self.env.step(route)
        self.total += reward
        self.days.append(route)
        self.t += 1

    def done(self):
        return self.t >= self.env.T

    def report(self):
        return dict(score=float(self.total), discounted=float(self.total), unspent=int(self.env.remaining_budget),
                    budgets=[len(d) for d in self.days], actions=self.days)


class RPP:
    name, d, n_feat, n_glob, higher_is_better = 'rpp', 3, 7, 3, True

    def __init__(self, root, T=10, K=20, n=100, n_test=100, **_):
        from tasks import RPP as Bank                     # the same environments and test bank as the flat DQN
        self.bank = Bank(root, T=T, K=K, n=n, n_test=n_test)
        self.T, self.K, self.n, self.scale, self.base = T, K, n, float(K), 'greedy'

    def choose_base(self, rng, instances=10, draws=2):
        scores = {}
        for _ in range(instances):
            env = self.bank.Env(loc=rng.random((self.n, 2)) * 100, initial_profit=rng.uniform(0.5, 1.0, self.n),
                                budget=self.K, T=self.T)
            inst = Inst(env)
            for _ in range(draws):
                noise = rng.uniform(-1.0, 1.0, size=(self.T, self.n))
                for base in ('greedy', 'paced'):
                    scores.setdefault(base, []).append(
                        simulate(inst, env.profit, env.current_node, env.t, env.remaining_budget, 0, noise, base))
        self.base = max(scores, key=lambda b: np.mean(scores[b]))
        return {b: float(np.mean(v)) for b, v in scores.items()}

    def train_worlds(self, rng, episodes):
        for task in self.bank.train_stream(rng, episodes):
            if getattr(task, '_world', None) is None:
                task._world = RPPWorld(task.env, self)
            yield task._world

    def test_worlds(self):
        for meta, task in self.bank.test_set():
            yield meta, RPPWorld(task.env, self, seed=task.seed)
