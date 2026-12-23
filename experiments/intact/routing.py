"""INTACT adapters for the two routing problems of experiments/ws_routing (inventory routing, dispatch waves).

DSIRP   Element      a customer that may be replenished to its maximum level this period
        Future       demands of the remaining periods, drawn for each customer from its own past demands
        Hindsight    start from "deliver exactly when a stock-out would occur", then flip single
                     deliveries of the next three periods while the total cost of the plan falls
        Effect       against delivering to nobody: expected shortage cost avoided this period and
                     within two periods (from the past demands), minus the holding cost added, minus
                     the tour length
        Base policy  the rules need / need_sd / all of experiments/flat_dqn/rules.py; the cheapest on
                     training episodes
DDWP    Element      a revealed request that need not be dispatched yet (those that must go are always sent)
        Future       the requests of every later wave, drawn by the environment's own sampling method
        Hindsight    one cheapest-insertion solution of everything, current and future, with release
                     times; current requests on routes without a future request are dispatched now
        Effect       against sending only what must go: requests sent that would have to go next wave,
                     load sent (in vehicles), minus the extra driving time   (the three of the design note)
        Base policy  send only what must go, or send everything; the cheaper on sampled training episodes

Simulated continuations use the task's own routing (exact tours up to 12 customers and nearest-
neighbour tours above for DSIRP, the insertion heuristic of wave_task.py for DDWP).
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent / 'flat_dqn') not in sys.path:
    sys.path.insert(0, str(HERE.parent / 'flat_dqn'))


def knn_edges(dist, k=8):
    n = len(dist)
    k = min(k, n - 1)
    if k <= 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    nb = np.argsort(dist + np.eye(n) * 1e18, axis=1)[:, :k]
    return np.repeat(np.arange(n), k), nb.reshape(-1)


class World:
    """One episode of a ws_routing environment (it cannot be replayed)."""

    def __init__(self, env, problem):
        self.env, self.problem, self.days, self.dec, self._state = env, problem, [], None, None

    def reset(self):
        assert not self.days, 'a routing episode cannot be replayed; build a new environment'

    def state(self):
        if self._state is None:
            self.dec = self.env.observe()
            self._state = self.problem.State(self.problem, self.env, self.dec)
        return self._state

    def play(self, action):
        self.state()
        selected = self.dec.selected.copy()
        selected[[int(v) for v in action]] = True
        row = self.env.step(selected)
        row.update(k=len(action), feasible_k=int(self.dec.limit))
        self.days.append(row)
        self.dec = self._state = None

    def done(self):
        return len(self.days) >= self.env.horizon

    def report(self):
        self.full = self.env.report(self.days)
        out = {k: v for k, v in self.full.items() if k != 'days'}
        return dict(out, score=float(out['cost']), budgets=[d['k'] for d in self.days],
                    feasible=[d['feasible_k'] for d in self.days])


class Problem:
    higher_is_better, n_glob = False, 3

    def __init__(self, root, name, config=''):
        from routing_configs import load
        self.task, self.name, self.config, self.root = load(root, name, config), name, config, root

    def train_worlds(self, rng, episodes):
        for env in self.task.training(rng, episodes):
            yield World(env, self)

    def test_worlds(self):
        for env in self.task.testing():
            yield {}, World(env, self)

    def finish(self, out, worlds, say=print):
        rows = [w.full for w in worlds]
        if self.name == 'ddwp' and len(rows) == 60:
            self.task.replay(rows)
            say('all DDWP routes replayed through the original Environment.step: costs identical')
        (out / 'test.json').write_text(json.dumps(rows, indent=1, default=float), encoding='utf-8')


# ================================================================================== DSIRP
class Tours:
    """Tour length of a set of customers (numbered from 0): the task's exact tour up to 12, nearest neighbour above."""

    def __init__(self, env):
        self.dist, self.exact, self.cache = env.d['dist'], env.tour if env.n <= 12 else None, {}

    def __call__(self, ids):
        key = frozenset(int(i) + 1 for i in ids)
        if not key:
            return 0.0
        if self.exact is not None:
            return float(self.exact(key)[0])
        if key not in self.cache:
            left, here, total = set(key), 0, 0.0
            while left:
                nxt = min(left, key=lambda v: self.dist[here, v])
                total += self.dist[here, nxt]
                left.remove(nxt)
                here = nxt
            self.cache[key] = total + self.dist[here, 0]
        return self.cache[key]


def dsirp_rule(rule, inv, mean, sd, loads, cap):
    """rules.py: who the rule replenishes, most urgent first, while the vehicle can carry it."""
    idx = np.arange(len(inv))
    if rule == 'need':
        idx = idx[inv < mean]
    elif rule == 'need_sd':
        idx = idx[inv < mean + sd]
    idx = idx[np.argsort(inv[idx] / np.maximum(mean[idx], 1e-9), kind='stable')]
    out, room = [], cap + 1e-9
    for i in idx.tolist():
        if loads[i] <= room:
            out.append(i)
            room -= loads[i]
    return out


def dsirp_plan_cost(p, inv, plan, demand, tours):
    """Cost of a delivery plan [n, H] on known demands; inf if a period overloads the vehicle."""
    inv, total = inv.copy(), 0.0
    for k in range(plan.shape[1]):
        deliver = (p['maximum'] - inv) * plan[:, k]
        if deliver.sum() > p['cap'] + 1e-9:
            return np.inf
        after = inv + deliver - demand[:, k]
        inv = np.maximum(after, 0.0)
        total += float(inv @ p['hold'] - np.minimum(after, 0.0) @ p['penalty']) + tours(np.flatnonzero(plan[:, k]))
    return total


def dsirp_simulate(p, inv, mean, sd, demand, tours, rule, first=None):
    inv, total = inv.copy(), 0.0
    for k in range(demand.shape[1]):
        loads = p['maximum'] - inv
        chosen = first if (k == 0 and first is not None) else dsirp_rule(rule, inv, mean, sd, loads, p['cap'])
        sel = np.zeros(len(inv), bool)
        sel[chosen] = True
        after = inv + loads * sel - demand[:, k]
        inv = np.maximum(after, 0.0)
        total += float(inv @ p['hold'] - np.minimum(after, 0.0) @ p['penalty']) + tours(chosen)
    return total


class DSIRPState:
    def __init__(self, problem, env, dec):
        self.problem, self.p, self.tours = problem, env.d, problem.tours(env)
        self.inv, self.hist = env.inv.copy(), env.hist
        self.left = env.horizon - env.t
        self.n, self.x, self.time = env.n, dec.x, dec.time
        self.loads, self.cap = self.p['maximum'] - self.inv, float(self.p['cap'])
        self.hi, self.lo = int(dec.limit), 0
        self.mean, self.sd = self.hist.mean(axis=1), self.hist.std(axis=1)
        pen = self.p['penalty']
        self.short1 = np.maximum(self.hist - self.inv[:, None], 0.0).mean(axis=1) * pen
        two = self.hist[:, :-1] + self.hist[:, 1:]
        self.short2 = np.maximum(two - self.inv[:, None], 0.0).mean(axis=1) * pen
        self.hold = self.loads * self.p['hold']
        self.edges = problem.edges(env)

    def effect(self, action):
        a = [int(v) for v in action]
        if not a:
            return np.zeros(4)
        return np.array([self.short1[a].sum(), self.short2[a].sum(), -self.hold[a].sum(), -self.tours(a)])

    def marginals(self, chosen):
        dist = self.p['dist']
        stops = [0] + [int(v) + 1 for v in chosen]
        detour = np.min(dist[stops][:, 1:] + dist[0, 1:][None, :] - dist[stops, 0][:, None], axis=0)
        return np.column_stack([self.short1, self.short2, -self.hold, -detour])

    def features(self):
        glob = np.array([self.time, self.hi / self.n, self.loads.sum() / self.cap], np.float32)
        return self.x, self.edges, glob

    def valid(self, chosen):
        ok = np.ones(self.n, bool)
        ok[list(chosen)] = False
        ok &= self.loads <= self.cap - self.loads[list(chosen)].sum() + 1e-9
        return ok if len(chosen) < self.hi else np.zeros(self.n, bool)

    def fits(self, order):
        out, room = [], self.cap + 1e-9
        for i in order:
            if self.loads[i] <= room:
                out.append(int(i))
                room -= self.loads[i]
        return out

    def random_action(self, b, rng):
        return self.fits(rng.permutation(self.n).tolist())[:b]

    def sample_future(self, rng):
        cols = rng.integers(0, self.hist.shape[1], size=(self.n, self.left))
        return np.take_along_axis(self.hist, cols, axis=1)

    def hindsight(self, demand):
        p, n, H = self.p, self.n, self.left
        plan, inv = np.zeros((n, H), bool), self.inv.copy()
        for k in range(H):                                 # deliver exactly when a stock-out would occur
            need = np.flatnonzero(inv < demand[:, k])
            need = need[np.argsort(-(demand[need, k] - inv[need]) * p['penalty'][need], kind='stable')]
            room = p['cap'] + 1e-9
            for i in need.tolist():
                if p['maximum'][i] - inv[i] <= room:
                    plan[i, k] = True
                    room -= p['maximum'][i] - inv[i]
            inv = np.maximum(inv + (p['maximum'] - inv) * plan[:, k] - demand[:, k], 0.0)
        best = dsirp_plan_cost(p, self.inv, plan, demand, self.tours)
        for _ in range(2):                                 # single flips in the next three periods
            improved = False
            for k in range(min(H, 3)):
                for i in range(n):
                    plan[i, k] ^= True
                    cost = dsirp_plan_cost(p, self.inv, plan, demand, self.tours)
                    if cost < best - 1e-9:
                        best, improved = cost, True
                    else:
                        plan[i, k] ^= True
            if not improved:
                break
        urgency = -(demand[:, 0] - self.inv) * p['penalty']
        now = [int(i) for i in np.argsort(urgency, kind='stable') if plan[i, 0]]
        later = [int(i) for k in range(1, H) for i in np.flatnonzero(plan[:, k])]
        seen, order = set(), []
        for i in now + later:
            if i not in seen:
                seen.add(i)
                order.append(i)
        order = self.fits(order)
        return order, len([i for i in order if plan[i, 0]])

    def levels(self, b_star, m):
        return sorted(b for b in {0, b_star - 1, b_star, b_star + 1, b_star + 2} if 0 <= b <= min(self.hi, m))

    def base_action(self):
        return dsirp_rule(self.problem.base, self.inv, self.mean, self.sd, self.loads, self.cap)

    def rollout(self, action, demand):
        return -dsirp_simulate(self.p, self.inv, self.mean, self.sd, demand, self.tours, self.problem.base,
                               [int(v) for v in action])


class DSIRP(Problem):
    # One customer per decoder pass: `valid` checks the vehicle's room for one more customer at a time, so several drawn
    # in the same pass can overload it together.  Up to 64 customers a period this was the default already.
    d, State, max_steps = 4, DSIRPState, 1 << 30

    def __init__(self, root, config=''):
        super().__init__(root, 'dsirp', config)
        self.n_feat, self.base, self._tours, self._edges = self.task.FEATURES, 'need', {}, {}
        self.scale = 10.0

    def tours(self, env):
        key = env.d['name']
        if key not in self._tours:
            self._tours[key] = Tours(env)
        return self._tours[key]

    def edges(self, env):
        key = env.d['name']
        if key not in self._edges:
            self._edges[key] = knn_edges(env.d['dist'][1:, 1:])
        return self._edges[key]

    def choose_base(self, rng, episodes=30):
        scores = {}
        for env in self.task.training(rng, episodes):      # rules on the training demand windows
            mean, sd = env.hist.mean(axis=1), env.hist.std(axis=1)
            self.scale = float(env.n)
            for rule in ('need', 'need_sd', 'all'):
                scores.setdefault(rule, []).append(
                    dsirp_simulate(env.d, env.inv, mean, sd, env.real, self.tours(env), rule))
        self.base = min(scores, key=lambda r: np.mean(scores[r]))
        return {r: float(np.mean(v)) for r, v in scores.items()}


# ================================================================================== DDWP
def routes_cost(insert, order, mat, tw, demand, capacity, service, release):
    """Driving time of the insertion-heuristic routes over the requests in `order`, and the routes."""
    if not len(order):
        return 0, None, None
    routes, sizes = insert(np.ascontiguousarray(order, np.int64), mat, tw, demand, capacity, service, release)
    total = 0
    for r, m in zip(routes, sizes):
        stops = r[1:m + 1]
        total += mat[0, stops[0]] + mat[stops[:-1], stops[1:]].sum() + mat[stops[-1], 0]
    return int(total), routes, sizes


class Waves:
    """What is fixed during a DDWP episode and known to the dispatcher."""

    def __init__(self, env):
        info, inner = env.info, env.env
        st = info.static_instance
        self.mat = np.ascontiguousarray(st.duration_matrix, np.int64)
        self.static, self.capacity, self.horizon = st, int(st.capacity), int(st.horizon)
        self.dur, self.margin, self.end = int(info.epoch_duration), int(info.dispatch_margin), int(info.end_epoch)
        self.requests, self.sampler = list(info.num_requests_per_epoch), inner.sampling_method

    def departure(self, epoch):
        return epoch * self.dur + self.margin

    def must_epoch(self, cust, tw, service, first):
        """Last wave a request can still be served from (Environment._sample_complete_dynamic_instance)."""
        out = np.full(len(cust), first, np.int64)
        for epoch in range(first, self.end + 1):
            arrive = np.maximum(self.departure(epoch) + self.mat[0, cust], tw[:, 0])
            ok = (arrive <= tw[:, 1]) & (arrive + service + self.mat[cust, 0] <= self.horizon)
            out[ok] = epoch
        return out

    def sample(self, rng, epoch):
        """The requests of waves epoch+1 .. end, one dict of arrays per wave."""
        out = []
        for e in range(epoch + 1, self.end + 1):
            r = self.sampler(rng, self.static, e * self.dur, self.departure(e), self.dur, self.requests[e])
            cust = np.asarray(r['customer_idx'], np.int64)
            tw, service = np.asarray(r['time_windows'], np.int64), np.asarray(r['service_times'], np.int64)
            out.append(dict(cust=cust, tw=tw, service=service, demand=np.asarray(r['demands'], np.int64),
                            release=np.asarray(r['release_times'], np.int64),
                            must=self.must_epoch(cust, tw, service, e)))
        return out


def ddwp_simulate(w, insert, epoch, pend, future, rule, first=None):
    """Driving time of waves epoch..end.  `pend`: arrays of the waiting requests; `first`: who goes now."""
    total = 0
    for e in range(epoch, w.end + 1):
        if e > epoch:
            new = future[e - epoch - 1]
            pend = {k: np.concatenate([pend[k], new[k]]) for k in pend}
        n = len(pend['cust'])
        if n == 0:
            continue
        must = pend['must'] <= e
        if e == epoch and first is not None:
            go = must.copy()
            go[first] = True
        else:
            go = np.ones(n, bool) if rule == 'all' else must
        idx = np.flatnonzero(go)
        if len(idx):
            cust = np.concatenate([[0], pend['cust'][idx]])
            tw = np.vstack([[w.departure(e), w.horizon], pend['tw'][idx]]).astype(np.int64)
            order = 1 + np.argsort(tw[1:, 1], kind='stable')
            cost, _, _ = routes_cost(insert, order, np.ascontiguousarray(w.mat[np.ix_(cust, cust)]), tw,
                                     np.concatenate([[0], pend['demand'][idx]]).astype(np.int64), w.capacity,
                                     np.concatenate([[0], pend['service'][idx]]).astype(np.int64),
                                     np.concatenate([[0], pend['release'][idx]]).astype(np.int64))
            total += cost
        pend = {k: v[~go] for k, v in pend.items()}
    return total


class DDWPState:
    def __init__(self, problem, env, dec):
        self.problem, self.w, self.insert = problem, problem.waves(env), problem.insert
        s = env.state
        a = s.epoch_instance
        self.epoch, self.n, self.x, self.time = int(s.current_epoch), dec.n, dec.x, dec.time
        self.mat = np.ascontiguousarray(a.duration_matrix, np.int64)
        self.tw = np.ascontiguousarray(a.time_windows, np.int64)
        self.demand = np.ascontiguousarray(a.demands, np.int64)
        self.service = np.ascontiguousarray(a.service_times, np.int64)
        self.release = np.ascontiguousarray(a.release_times, np.int64)
        self.cust = np.asarray(a.customer_idx, np.int64)
        self.must = np.asarray(a.must_dispatch[1:], bool)
        self.optional = ~self.must
        self.hi, self.lo = int(self.optional.sum()), 0
        self.must_at = self.w.must_epoch(self.cust[1:], self.tw[1:], self.service[1:], self.epoch)
        self.next = (self.must_at == self.epoch + 1).astype(float)
        self.load = self.demand[1:] / self.w.capacity
        self.by_deadline = np.argsort(self.tw[1:, 1], kind='stable')
        self._cost, self.edges = {}, knn_edges(self.mat[1:, 1:].astype(float))

    def cost(self, action):
        """Driving time when the requests that must go and `action` are dispatched."""
        key = tuple(sorted(int(v) for v in action))
        if key not in self._cost:
            go = self.must.copy()
            go[list(key)] = True
            order = 1 + self.by_deadline[go[self.by_deadline]]
            self._cost[key] = routes_cost(self.insert, order, self.mat, self.tw, self.demand, self.w.capacity,
                                          self.service, self.release)[0]
        return self._cost[key]

    def effect(self, action):
        a = [int(v) for v in action]
        if not a:
            return np.zeros(3)
        return np.array([self.next[a].sum(), self.load[a].sum(), -(self.cost(a) - self.cost([]))], float)

    def marginals(self, chosen):
        go = self.must.copy()
        go[list(chosen)] = True
        stops = np.concatenate([[0], 1 + np.flatnonzero(go)])
        m = self.mat
        detour = np.min(m[stops][:, 1:] + m[0, 1:][None, :] - m[stops, 0][:, None], axis=0)
        return np.column_stack([self.next, self.load, -detour.astype(float)])

    def features(self):
        glob = np.array([self.time, self.hi / max(self.n, 1), self.n / 600.0], np.float32)
        return self.x, self.edges, glob

    def valid(self, chosen):
        ok = self.optional.copy()
        ok[list(chosen)] = False
        return ok if len(chosen) < self.hi else np.zeros(self.n, bool)

    def random_action(self, b, rng):
        idx = np.flatnonzero(self.optional)
        return rng.choice(idx, size=min(b, len(idx)), replace=False).tolist()

    def pending(self):
        return dict(cust=self.cust[1:], tw=self.tw[1:], service=self.service[1:], demand=self.demand[1:],
                    release=self.release[1:], must=self.must_at)

    def sample_future(self, rng):
        return self.w.sample(rng, self.epoch)

    def hindsight(self, future):
        w, n = self.w, self.n
        parts = [self.pending()] + future
        cust = np.concatenate([[0]] + [p['cust'] for p in parts])
        tw = np.vstack([[w.departure(self.epoch), w.horizon]] + [p['tw'] for p in parts]).astype(np.int64)
        cat = {k: np.concatenate([[0]] + [p[k] for p in parts]).astype(np.int64) for k in ('demand', 'service', 'release')}
        order = 1 + np.argsort(tw[1:, 1], kind='stable')
        _, routes, sizes = routes_cost(self.insert, order, np.ascontiguousarray(w.mat[np.ix_(cust, cust)]), tw,
                                       cat['demand'], w.capacity, cat['service'], cat['release'])
        now = np.zeros(n, bool)
        if routes is not None:
            for r, m in zip(routes, sizes):
                stops = r[1:m + 1]
                if stops.max() <= n:                        # no future request on the route: it leaves now
                    now[stops - 1] = True
        now &= self.optional
        rest = self.optional & ~now
        first = [int(i) for i in self.by_deadline if now[i]]
        later = sorted(np.flatnonzero(rest).tolist(), key=lambda i: (self.must_at[i], self.tw[i + 1, 1]))
        return first + later, len(first)

    def levels(self, b_star, m):
        top = min(self.hi, m)
        return sorted(b for b in {0, b_star // 2, b_star, (b_star + top) // 2, top} if 0 <= b <= top)

    def base_action(self):
        return np.flatnonzero(self.optional).tolist() if self.problem.base == 'all' else []

    def rollout(self, action, future):
        return -ddwp_simulate(self.w, self.insert, self.epoch, self.pending(), future, self.problem.base,
                              [int(v) for v in action])


class DDWP(Problem):
    d, State, max_steps, swaps = 3, DDWPState, 16, 4

    def __init__(self, root, config=''):
        super().__init__(root, 'ddwp', config)
        import wave_task
        self.insert, self.n_feat, self.base, self.scale, self._waves = wave_task.insert, self.task.FEATURES, 'none', 100.0, {}

    def waves(self, env):
        key = id(env)
        if key not in self._waves:
            self._waves = {key: Waves(env)}                # one episode at a time
        return self._waves[key]

    def choose_base(self, rng, episodes=6, draws=2):
        scores = {}
        for env in self.task.training(np.random.default_rng(int(rng.integers(1 << 31))), episodes):
            state = DDWPState(self, env, env.observe())
            for _ in range(draws):
                future = state.sample_future(rng)
                for rule in ('none', 'all'):
                    scores.setdefault(rule, []).append(
                        ddwp_simulate(state.w, self.insert, state.epoch, state.pending(), future, rule))
        self.base = min(scores, key=lambda r: np.mean(scores[r]))
        return {r: float(np.mean(v)) for r, v in scores.items()}


def make(name, root, config='', **_):
    return DSIRP(root, config) if name == 'dsirp' else DDWP(root, config)
