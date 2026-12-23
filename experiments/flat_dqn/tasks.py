"""Task adapters for the flat DQN: one episode of each problem behind the same small interface.

    reset()            start the episode
    observe() -> Obs   features, graph, which nodes may be added today, whether the day may be closed
    add(u) -> float    put node u in today's set; returns the reward paid at once (already scaled)
    end_day() -> float play the day with the set built so far; returns the (scaled) reward
    done() -> bool
    report() -> dict   'score' in the problem's own units plus what was decided

The environments themselves are not changed: AIM and RPP are the WS-option authors' IM/Env.py and
RPP/Env.py, DSR is experiments/ws_source/DSR/Env.py, DSIRP and DDWP are the two tasks of
experiments/ws_routing.  `root` is the checkout that holds them.
"""
import random
import sys

import numpy as np

from flat_dqn import Obs, to_sparse


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def row_normalise(a):
    return (a / np.maximum(a.sum(axis=1, keepdims=True), 1e-9)).astype(np.float32)


# ============================================================================ AIM
class AIMTask:
    """Adaptive influence maximisation on the authors' IM/Env.py.

    Nothing is paid inside a day; the day's reward (nodes that left the inactive state, seeds
    included) is paid when the day is closed.  On the last day the remaining budget must be spent,
    as WS-option's own budget rule does.
    """
    scale = 10.0

    def __init__(self, env, discount=0.99):
        self.env, self.discount = env, discount
        n = env.n
        a = np.zeros((n, n), np.float32)
        for u, v in env.graph.edges():
            a[u, v] = 1.0
        self.a = a
        self.in_deg, self.out_deg = a.sum(axis=0), a.sum(axis=1)
        self.dmax = float(max(1.0, self.in_deg.max(), self.out_deg.max()))
        self.inv_in = 1.0 / np.maximum(self.in_deg, 1.0)
        self.adj = (to_sparse(row_normalise(a)), to_sparse(row_normalise(a.T)))

    def reset(self):
        self.env.reset()
        self.t, self.chosen, self.days, self.total, self.disc = 0, [], [], 0.0, 0.0

    def observe(self):
        env, st = self.env, self.env.state
        ch = np.zeros(env.n, np.float32)
        ch[self.chosen] = 1.0
        free = st[:, 0] * (1.0 - ch)                      # inactive and not chosen today
        spreading = np.minimum(st[:, 1] + ch, 1.0)        # will try to activate its neighbours today
        x = np.column_stack([
            st[:, 0], st[:, 1], st[:, 2], ch, self.in_deg / self.dmax, self.out_deg / self.dmax,
            (spreading @ self.a) * self.inv_in,           # share of in-neighbours that spread today
            (self.a @ free) / self.dmax,                  # the "degree" rule's value
            (self.a @ (free * self.inv_in)) / self.dmax,  # the "score" rule's value
        ]).astype(np.float32)
        left, days_left = env.budget_r - len(self.chosen), env.T - self.t
        valid = (free > 0) & (left > 0)
        can_stop = not (days_left == 1 and left > 0 and valid.any())
        glob = np.array([days_left / env.T, left / env.budget, len(self.chosen) / env.budget], np.float32)
        return Obs(x, self.adj, glob, valid, can_stop, 1.0 / (1.0 + left / days_left))

    def add(self, u):
        self.chosen.append(int(u))
        return 0.0

    def end_day(self):
        env = self.env
        next_state, reward, _, _ = env.step(env.state, self.chosen)
        env.state = next_state.copy()
        env.budget_r -= len(self.chosen)
        self.total += reward
        self.disc += reward * self.discount ** self.t
        self.days.append(self.chosen)
        self.chosen, self.t = [], self.t + 1
        return reward / self.scale

    def done(self):
        return self.t >= self.env.T

    def report(self):
        return dict(score=float(self.total), discounted=float(self.disc), unspent=int(self.env.budget_r),
                    violations=int(getattr(self.env, 'violations', 0)),
                    budgets=[len(d) for d in self.days], actions=self.days)


class AIM:
    n_feat, n_glob, n_adj, higher_is_better = 9, 3, 2, True

    def __init__(self, root, T=10, K=20, n=200, n_train=None, test_sizes=None, n_test=100, per_instance=10, **_):
        import networkx as nx
        sys.path.insert(0, str(root / 'IM'))
        if not hasattr(nx, 'to_numpy_matrix'):            # removed in networkx 3
            nx.to_numpy_matrix = nx.to_numpy_array
        from Env import Env

        class FixedEdges(Env):
            """Each directed edge's coin is drawn once, so every policy meets the same world."""

            def step(self, state, action):
                self.violations += len(action) - len(set(action)) + sum(1 for v in action if not state[v, 0])
                active = self.get_nodes_type(state, 'active') + list(action)
                self.hits = {v for u in active for v in self.live[u]}
                return super().step(state, action)

            def activate_nodes(self, nodes):
                return sorted(set(nodes) & self.hits)

        self.nx, self.Env, self.FixedEdges = nx, Env, FixedEdges
        self.T, self.K, self.n, self.n_test, self.per_instance = T, K, n, n_test, per_instance
        self.n_train = n_train or [n, n]                  # training graphs have between lo and hi nodes
        self.test_sizes = test_sizes or [n]

    def train_stream(self, rng, episodes):
        for episode in range(episodes):
            if episode % self.per_instance == 0:          # a new graph every 10 episodes, as WS-option does per epoch
                n = int(rng.integers(self.n_train[0], self.n_train[1] + 1))
                g = self.nx.erdos_renyi_graph(n, 0.01, directed=True, seed=int(rng.integers(1 << 31)))
                task = AIMTask(self.Env(g, budget=self.K, T=self.T))
            yield task

    def test_set(self):
        for n in self.test_sizes:
            for i in range(self.n_test):
                g = self.nx.erdos_renyi_graph(n, 0.01, directed=True, seed=700000 + i)
                env = self.FixedEdges(g, budget=self.K, T=self.T)
                coin = random.Random(800000 + i)
                env.live = [[v for v in g[u] if coin.random() < 1 / g.in_degree(v)] for u in range(n)]
                env.violations = 0
                yield dict(n=n, graph_seed=700000 + i, edge_seed=800000 + i), AIMTask(env)


# ============================================================================ RPP / stochastic orienteering
class RPPTask:
    """Multi-day route planning on the authors' RPP/Env.py.

    A day's reward is fixed once its route is fixed (profits drift only afterwards), so the exact
    marginal value of each visit is paid when the city is added and closing the day pays the rest
    (zero).  The remaining budget does not have to be spent: Env.step does not require it.
    """
    scale = 1.0

    def __init__(self, env, seed=None, knn=8):
        self.env, self.seed, self.knn, self._dist = env, seed, knn, None

    def reset(self):
        if self.seed is not None:                         # test: the same noise stream for every policy
            seed_all(self.seed)
        env = self.env
        env.reset()
        if self._dist is not env.dist:
            d, n = env.dist, env.n
            near = np.argsort(d, axis=1)[:, 1:self.knn + 1]
            a = np.zeros((n, n), np.float32)
            a[np.arange(n)[:, None], near] = 1.0
            self.adj, self._dist = (to_sparse(row_normalise(a)), to_sparse(row_normalise(a.T))), d
            self.loc, self.dmax = (env.loc / np.max(env.loc)).astype(np.float32), float(d.max())
        self.t, self.chosen, self.days, self.total = 0, [], [], 0.0

    def value(self, route):
        """Reward of playing `route` today, as Env.step computes it."""
        if not route:
            return 0.0
        env = self.env
        reward, length = env.cal_reward(route), env.cal_total_distance(route)
        if length > env.max_daily_distance:
            reward -= env.distance_penalty * (length - env.max_daily_distance)
        return float(reward)

    def observe(self):
        env = self.env
        ch = np.zeros(env.n, np.float32)
        ch[self.chosen] = 1.0
        tail = self.chosen[-1] if self.chosen else env.current_node
        x = np.column_stack([self.loc, env.profit, env.profit > 0, ch, env.dist[tail] / self.dmax,
                             env.dist[env.start_node] / self.dmax]).astype(np.float32)
        left, days_left = env.remaining_budget - len(self.chosen), env.T - self.t
        valid = (env.profit > 0) & (ch == 0) & (left > 0)
        length = env.cal_total_distance(self.chosen) if self.chosen else 0.0
        glob = np.array([days_left / env.T, left / env.budget, len(self.chosen) / env.budget,
                         length / env.max_daily_distance], np.float32)
        return Obs(x, self.adj, glob, valid, True, 1.0 / (1.0 + left / days_left))

    def add(self, u):
        before = self.value(self.chosen)
        self.chosen.append(int(u))
        return (self.value(self.chosen) - before) / self.scale

    def end_day(self):
        paid = self.value(self.chosen)
        _, reward, _ = self.env.step(self.chosen)
        self.total += reward
        self.days.append(self.chosen)
        self.chosen, self.t = [], self.t + 1
        return (reward - paid) / self.scale

    def done(self):
        return self.t >= self.env.T

    def report(self):
        return dict(score=float(self.total), discounted=float(self.total), unspent=int(self.env.remaining_budget),
                    budgets=[len(d) for d in self.days], actions=self.days)


class RPP:
    n_feat, n_glob, n_adj, higher_is_better = 7, 4, 2, True

    def __init__(self, root, T=10, K=20, n=100, n_train=None, test_sizes=None, n_test=100, per_instance=10, **_):
        sys.path.insert(0, str(root / 'RPP'))
        from Env import Env
        self.Env, self.T, self.K, self.n, self.n_test, self.per_instance = Env, T, K, n, n_test, per_instance
        self.n_train = n_train or [n, n]
        self.test_sizes = test_sizes or [n]

    def train_stream(self, rng, episodes):
        for episode in range(episodes):
            if episode % self.per_instance == 0:
                n = int(rng.integers(self.n_train[0], self.n_train[1] + 1))
                env = self.Env(loc=rng.random((n, 2)) * 100, initial_profit=rng.uniform(0.5, 1.0, n),
                               budget=self.K, T=self.T)
                task = RPPTask(env)
            yield task

    def test_set(self):
        for n in self.test_sizes:
            for i in range(self.n_test):
                bank = np.random.RandomState(700000 + i)
                loc, profit = bank.rand(n, 2) * 100, bank.uniform(0.5, 1.0, n)
                env = self.Env(loc=loc, initial_profit=profit, budget=self.K, T=self.T)
                yield dict(n=n, inst_seed=700000 + i), RPPTask(env, seed=900000 + i)


# ============================================================================ DSR (supply-chain recovery)
class DSRTask:
    """Dependency-constrained supply-chain recovery, experiments/ws_source/DSR/Env.py.

    At most `cap` repairs a day and `budget` in total; budget may be left unspent.  Rewards are in
    units of the total customer weight, as in the WS-option agent written for this problem.
    """

    def __init__(self, env, index, seed):
        self.env, self.index, self.seed = env, index, seed

    def reset(self):
        env = self.env
        if env.net.index != self.index:
            env.set_network(self.index)
        env.reset(self.seed)
        self.adj = (to_sparse(np.asarray(env.A, np.float32)),)
        self.t, self.chosen, self.days = 0, [], []

    def observe(self):
        env = self.env
        s = env.state()
        s[self.chosen, 2] = 1
        room = min(env.cap, env.budget_r) - len(self.chosen)
        valid = np.zeros(env.n, bool)
        if room > 0:
            valid[env.repairable(s)] = True
        left, days_left = env.budget_r - len(self.chosen), env.T - self.t
        glob = np.array([days_left / env.T, left / env.budget, len(self.chosen) / env.cap], np.float32)
        return Obs(s.astype(np.float32), self.adj, glob, valid, True, 1.0 / (1.0 + left / days_left))

    def add(self, u):
        self.chosen.append(int(u))
        return 0.0

    def end_day(self):
        reward, _ = self.env.step(self.chosen)
        self.days.append(self.chosen)
        self.chosen, self.t = [], self.t + 1
        return reward / self.env.net.w.sum()

    def done(self):
        return self.t >= self.env.T

    def report(self):
        return dict(score=float(self.env.ep.total), discounted=float(self.env.ep.total),
                    unspent=int(self.env.budget_r), budgets=[len(d) for d in self.days], actions=self.days)


class DSR:
    n_feat, n_glob, n_adj, higher_is_better = 10, 3, 1, True

    def __init__(self, root, variant='C', T=15, K=20, cap=4, per_instance=10, test_networks=None, runs=8, **_):
        sys.path.insert(0, str(root / 'experiments' / 'ws_source' / 'DSR'))
        from Env import Env
        self.env = Env(30, variant, budget=K, cap=cap, T=T, aftershock=(7, .15) if variant == 'A' else None)
        self.per_instance, self.runs = per_instance, runs
        self.test_networks = list(range(12)) if test_networks is None else test_networks

    def train_stream(self, rng, episodes):
        for episode in range(episodes):
            if episode % self.per_instance == 0:
                index = int(rng.integers(30, 100))        # training networks 30-99
            yield DSRTask(self.env, index, int(rng.integers(1 << 30)))

    def test_set(self):
        for g in self.test_networks:
            for j in range(self.runs):
                seed = 7919 * g + 13 * j
                yield dict(network=g, seed=seed), DSRTask(self.env, g, seed)


# ============================================================================ DSIRP and DDWP
class RoutingTask:
    """One episode of experiments/ws_routing (inventory routing or dispatch waves).

    Each period the mandatory requests are already selected; the agent adds optional ones, one at a
    time, and closes the period.  The reward is minus the period's cost over the task's scale.
    """

    def __init__(self, env):
        self.env, self.days, self.dec = env, [], None

    def reset(self):
        assert not self.days, 'a routing episode cannot be replayed; build a new environment'

    def observe(self):
        if self.dec is None:
            self.dec, self.picked = self.env.observe(), 0
            adj, n = self.dec.adj, self.dec.n
            if n > 16:                                    # keep each request's 8 nearest neighbours and itself
                keep, rows = np.argsort(-adj, axis=1)[:, :9], np.arange(n)[:, None]
                near = np.zeros_like(adj)
                near[rows, keep] = adj[rows, keep]
                adj = row_normalise(near)
            self.adj = (to_sparse(adj),)
        dec = self.dec
        x = dec.x.copy()
        x[:, -1] = dec.selected
        valid = ~dec.selected
        if dec.loads is not None:                         # the vehicle must still be able to carry it
            valid &= dec.loads <= dec.cap - dec.loads[dec.selected].sum() + 1e-9
        glob = np.array([dec.time, dec.limit / dec.n, self.picked / dec.n], np.float32)
        return Obs(x, self.adj, glob, valid, True, 1.0 / (1.0 + dec.limit / 2.0))

    def add(self, u):
        self.dec.selected[u] = True
        self.picked += 1
        return 0.0

    def end_day(self):
        row = self.env.step(self.dec.selected)
        row.update(k=self.picked, feasible_k=self.dec.limit)
        self.days.append(row)
        self.dec = None
        return -row['cost'] / self.env.scale

    def done(self):
        return len(self.days) >= self.env.horizon

    def report(self):
        self.full = self.env.report(self.days)            # with every period's routes, as experiments/ws_routing writes it
        out = {k: v for k, v in self.full.items() if k != 'days'}
        return dict(out, score=float(out['cost']), budgets=[d['k'] for d in self.days],
                    feasible=[d['feasible_k'] for d in self.days])


class Routing:
    n_glob, n_adj, higher_is_better = 3, 1, False

    def __init__(self, root, name, config='', **_):
        from routing_configs import load
        task = load(root, name, config)                   # '' is the setting of experiments/ws_routing
        self.task, self.n_feat, self.name = task, task.FEATURES, name

    def train_stream(self, rng, episodes):
        for env in self.task.training(rng, episodes):
            yield RoutingTask(env)

    def test_set(self):
        for env in self.task.testing():
            yield {}, RoutingTask(env)

    def finish(self, out, tasks, say=print):
        """Write test.json in the format of experiments/ws_routing and, for DDWP, replay every route
        through a fresh copy of the original environment."""
        import json
        rows = [t.full for t in tasks]
        complete = len(rows) == (60 if self.name == 'ddwp' else 30)
        if self.name == 'ddwp' and complete:
            self.task.replay(rows)
            say('all DDWP routes replayed through the original Environment.step: costs identical')
        (out / 'test.json').write_text(json.dumps(rows, indent=1, default=float), encoding='utf-8')


def make_problem(name, root, **cfg):
    if name == 'aim':
        return AIM(root, **cfg)
    if name == 'rpp':
        return RPP(root, **cfg)
    if name == 'dsr':
        return DSR(root, **cfg)
    if name in ('dsirp', 'ddwp'):
        return Routing(root, name, **cfg)
    raise ValueError(name)
