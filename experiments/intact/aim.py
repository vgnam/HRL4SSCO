"""INTACT adapter for adaptive influence maximisation (the WS-option authors' IM/Env.py).

Element          a node that may be seeded today
Future           one coin for every edge that can still fire (the exact live-edge posterior)
Hindsight        greedy maximum coverage on the live graph within the days that are left.  With the
                 future known, seeding earlier is never worse, so the Prophet always spends everything
                 now; the sizes 0, 1, 2, budget/days, 2 x budget/days, half and all are therefore tried
                 explicitly and valued on fresh futures.
Effect           expected extra spread after one and after two days against seeding nothing, plain and
                 weighted (weight 2 for nodes with at least two successors).  This is the effect vector
                 of experiments/direct_ar.py (day two under its independence approximation).
Base policy      the best of six schedule x ranking heuristics on simulated training graphs (see budget_rule).
Constraint kept  on the last day the whole remaining budget is spent, as for the other baselines.
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / 'flat_dqn'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from prophet_unlearned import budget_today, greedy_cover, reach_sets  # noqa: E402

SCHEDULES, MODES = ('even', 'average', 'static'), ('score', 'degree')


def budget_rule(name, days, budget, T, K):
    """Seeds a base policy plays with `days` days left.  'even' spreads what is left over the days that are
    left; 'average' and 'static' are the paper's schedules.  The paper's 'normal' (everything on day one) is
    not a base policy: as a continuation it never spends again, and "everything now" is always a candidate."""
    if days == 1 or budget == 0:
        return budget
    if name == 'even':
        return math.ceil(budget / days)
    return budget_today(name, days, budget, T, K)


class Graph:
    def __init__(self, n, edges):
        self.n = n
        e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
        self.src, self.dst = e[:, 0], e[:, 1]
        self.indeg = np.bincount(self.dst, minlength=n)
        self.outdeg = np.bincount(self.src, minlength=n)
        self.p_node = 1.0 / np.maximum(self.indeg, 1)
        self.prob = self.p_node[self.dst]
        self.w = np.stack([np.ones(n), 1.0 + (self.outdeg >= 2)], axis=1)
        self.dmax = float(max(1, self.indeg.max(initial=1), self.outdeg.max(initial=1)))
        self.noloop = self.src != self.dst

    def back(self, x):
        return np.stack([np.bincount(self.src, weights=col[self.dst], minlength=self.n) for col in x.T], axis=1)


def heuristic(g, status, b, mode):
    """Top-b inactive nodes by the paper's score / degree value (ties by index, as the authors' sort)."""
    idx = np.flatnonzero(status == 0)
    if b <= 0 or not len(idx):
        return []
    if len(idx) <= b:
        return idx.tolist()
    e = (status[g.dst] == 0) & g.noloop
    val = np.bincount(g.src[e], weights=g.prob[e] if mode == 'score' else None, minlength=g.n)
    return idx[np.argsort(-val[idx], kind='stable')[:b]].tolist()


def simulate(g, status, budget, t, T, K, live, base, first=None):
    """Play days t..T-1 on the live edges: `first` today (None = base policy), the base policy afterwards."""
    st, total = status.copy(), 0
    for day in range(t, T):
        if day == t and first is not None:
            seeds = first
        else:
            seeds = heuristic(g, st, budget_rule(base[0], T - day, budget, T, K), base[1])
        act = st == 1
        act[seeds] = True
        hit = np.zeros(g.n, bool)
        hit[g.dst[live & act[g.src]]] = True
        hit &= (st == 0) & ~act
        total += len(seeds) + int(hit.sum())
        budget -= len(seeds)
        st[act] = 2
        st[hit] = 1
    return total


class AIMState:
    def __init__(self, g, status, budget, t, T, K, base):
        self.g, self.status, self.budget, self.t, self.T, self.K, self.base = g, status, budget, t, T, K, base
        self.n = g.n
        self.free = status == 0
        self.active = status == 1
        self.hi = int(min(budget, self.free.sum()))
        self.lo = self.hi if T - t == 1 else 0
        self._base = None

    # ---- effects (experiments/direct_ar.py, State._spread and State.context)
    def _spread(self, prefix):
        g = self.g
        active, free = self.active.copy(), self.free.copy()
        if len(prefix):
            active[prefix] = True
            free[prefix] = False
        count = np.bincount(g.dst[active[g.src]], minlength=g.n)
        m1 = (1.0 - g.p_node) ** count
        q1 = free * (1.0 - m1)
        m2 = m1.copy()
        np.multiply.at(m2, g.dst, 1.0 - g.prob * q1[g.src])
        one = (self.free - free * m1) @ g.w
        two = (self.free - free * m2) @ g.w
        return np.stack((one, two), axis=1).reshape(-1), free, m1, m2, q1

    def effect(self, action):
        if self._base is None:
            self._base = self._spread([])[0]
        return self._spread(list(action))[0] - self._base

    def marginals(self, chosen):
        g = self.g
        _, free, m1, m2, q1 = self._spread(list(chosen))
        z1, z2 = m1 * free, m2 * free
        b1 = g.back((g.p_node * z1)[:, None] * g.w)
        b2 = g.back((g.p_node * z2)[:, None] * g.w)
        one = z1[:, None] * g.w + b1
        two = z2[:, None] * g.w + (1 - q1)[:, None] * b2 + g.back((g.p_node * z1)[:, None] * b2)
        return np.stack((one, two), axis=2).reshape(g.n, 4)

    # ---- what the networks see
    def features(self):
        g, st = self.g, self.status
        spreading = np.bincount(g.dst[self.active[g.src]], minlength=g.n) * g.p_node
        e = self.free[g.dst] & g.noloop
        deg = np.bincount(g.src[e], minlength=g.n) / g.dmax
        score = np.bincount(g.src[e], weights=g.prob[e], minlength=g.n) / g.dmax
        x = np.column_stack([st == 0, st == 1, st == 2, g.indeg / g.dmax, g.outdeg / g.dmax, spreading, deg, score])
        days = self.T - self.t
        glob = np.array([days / self.T, self.budget / self.K, self.free.mean()], np.float32)
        return x.astype(np.float32), (g.src, g.dst), glob

    def valid(self, chosen):
        ok = self.free.copy()
        ok[list(chosen)] = False
        return ok if len(chosen) < self.hi else np.zeros(self.n, bool)

    def random_action(self, b, rng):
        idx = np.flatnonzero(self.free)
        return rng.choice(idx, size=min(b, len(idx)), replace=False).tolist()

    # ---- teacher
    def sample_future(self, rng):
        g = self.g
        can_fire = (self.status[g.src] != 2) & self.free[g.dst]
        return can_fire & (rng.random(len(g.src)) < g.prob)

    def hindsight(self, live):
        g, n = self.g, self.n
        out = {}
        for e in np.flatnonzero(live).tolist():
            out.setdefault(int(g.src[e]), []).append(int(g.dst[e]))
        selfbit = [(1 << v) if self.free[v] else 0 for v in range(n)]
        reach = reach_sets(n, selfbit, out, self.T - self.t)
        covered = 0
        for u in np.flatnonzero(self.active).tolist():
            covered |= reach[u]
        cands = np.flatnonzero(self.free).tolist()
        order, _ = greedy_cover(cands, reach, covered, self.hi)
        if len(order) < self.hi:                           # nothing more to gain in this future: fill by the base rule
            seen = set(order)
            order += [v for v in heuristic(g, self.status, n, self.base[1]) if v not in seen][:self.hi - len(order)]
        return order, len(order)

    def levels(self, b_star, m):
        if self.lo == self.hi:
            return [self.hi]
        q = max(1, round(self.budget / (self.T - self.t)))
        want = {0, 1, 2, q, 2 * q, math.ceil(self.budget / 2), self.budget}
        return sorted(b for b in want if self.lo <= b <= min(self.hi, m))

    def base_action(self):
        b = budget_rule(self.base[0], self.T - self.t, self.budget, self.T, self.K)
        return heuristic(self.g, self.status, b, self.base[1])

    def rollout(self, action, live):
        return simulate(self.g, self.status, self.budget, self.t, self.T, self.K, live, self.base, list(action))


class AIMWorld:
    def __init__(self, env, problem, discount=0.99):
        self.env, self.problem, self.discount = env, problem, discount
        self.g = Graph(env.n, list(env.graph.edges()))

    def reset(self):
        self.env.reset()
        self.t, self.days, self.total, self.disc = 0, [], 0.0, 0.0

    def state(self):
        env = self.env
        status = (env.state[:, 1] + 2 * env.state[:, 2]).astype(np.int8)
        return AIMState(self.g, status, int(env.budget_r), self.t, env.T, env.budget, self.problem.base)

    def play(self, action):
        env, action = self.env, [int(v) for v in action]
        next_state, reward, _, _ = env.step(env.state, action)
        env.state = next_state.copy()
        env.budget_r -= len(action)
        self.total += reward
        self.disc += reward * self.discount ** self.t
        self.days.append(action)
        self.t += 1

    def done(self):
        return self.t >= self.env.T

    def report(self):
        return dict(score=float(self.total), discounted=float(self.disc), unspent=int(self.env.budget_r),
                    violations=int(getattr(self.env, 'violations', 0)), budgets=[len(d) for d in self.days],
                    actions=self.days)


class AIM:
    name, d, n_feat, n_glob, higher_is_better = 'aim', 4, 8, 3, True

    def __init__(self, root, T=10, K=20, n=200, n_test=100, **_):
        from tasks import AIM as Bank                     # the same environments and test bank as the flat DQN
        self.bank = Bank(root, T=T, K=K, n=n, n_test=n_test)
        self.T, self.K, self.n, self.scale, self.base = T, K, n, float(K), ('average', 'score')

    def choose_base(self, rng, graphs=8, draws=4):
        """The heuristic with the best simulated spread on fresh training graphs becomes the base policy."""
        nx, scores = self.bank.nx, {}
        for _ in range(graphs):
            g = Graph(self.n, list(nx.erdos_renyi_graph(self.n, 0.01, directed=True, seed=int(rng.integers(1 << 31))).edges()))
            status = np.zeros(self.n, np.int8)
            for _ in range(draws):
                live = rng.random(len(g.src)) < g.prob
                for base in [(s, m) for s in SCHEDULES for m in MODES]:
                    scores.setdefault(base, []).append(simulate(g, status, self.K, 0, self.T, self.K, live, base))
        self.base = max(scores, key=lambda b: np.mean(scores[b]))
        return {'-'.join(b): float(np.mean(v)) for b, v in scores.items()}

    def train_worlds(self, rng, episodes):
        for task in self.bank.train_stream(rng, episodes):
            if getattr(task, '_world', None) is None:
                task._world = AIMWorld(task.env, self)
            yield task._world

    def test_worlds(self):
        for meta, task in self.bank.test_set():
            yield meta, AIMWorld(task.env, self)
