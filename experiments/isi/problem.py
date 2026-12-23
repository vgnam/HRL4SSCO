"""ISI for the three learning methods.  All of them see the same numbers per person:

  belief, recovered in the last round, degree, mean belief of the contacts, risk of being infected next round,
  Fast-REMEDY's factor (upper bound of the infections one case causes until the end), already chosen today,
  and the three effects of screening the person today (EFFECTS)

EFFECTS of screening a set today, from the belief only:
  1 expected cases cured now   2 expected cases avoided next round (exact under the belief model)
  3 Fast-REMEDY's upper bound of the cases avoided until the end

Every method must spend what is left in the last round (it cannot hurt).  Reward of a round: minus the number
of people infected after the screening.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE.parent / 'flat_dqn'), str(HERE.parent / 'intact')) if p not in sys.path]
from env import outbreak  # noqa: E402
from isi_rules import Rules  # noqa: E402

TEST, VALID = 700000, 600000


def find_root():
    for c in (HERE.parents[1], Path(*HERE.parts[:HERE.parts.index('.claude')]) if '.claude' in HERE.parts else HERE):
        if (c / 'experiments/ws_routing/agent.py').exists():
            return c
    raise SystemExit('experiments/ws_routing not found')


class Model:
    """What can be computed from the belief of one network: effects and features."""

    def __init__(self, env):
        self.g, self.n, self.alpha, self.c, self.eps = env.g, env.n, env.alpha, env.c, env.imports
        self.reach = Rules(env.g, env.alpha, env.c, env.T).reach
        self.top = max(float(self.reach[-1].max()), 1.0)
        self.deg = np.maximum(self.g.deg, 1)

    def escape(self, b):
        return (1 - self.eps) * np.exp(self.g.spread(np.log1p(-self.alpha * b)))

    def next_cases(self, b):
        return float(((1 - self.c) * b + (1 - b) * (1 - self.escape(b))).sum())

    def marginals(self, b, rounds):
        esc = self.escape(b)
        own = b * ((1 - self.c) - (1 - esc))
        odds = self.alpha * b / (1 - self.alpha * b)
        return np.column_stack([b, own + odds * self.g.spread((1 - b) * esc), b * self.reach[rounds]])

    def features(self, b, recovered, chosen, rounds):
        esc = self.escape(b)
        m = self.marginals(b, rounds)
        return np.column_stack([b, recovered, self.g.deg / self.g.dmax, self.g.spread(b) / self.deg, 1 - esc,
                                self.reach[rounds] / self.top, chosen, m[:, 0], m[:, 1], m[:, 2] / self.top]).astype(np.float32)


N_FEAT = 10


def globals_of(env, b, left):
    return np.array([(env.T - env.t) / env.T, left / env.K, b.mean(), min(b.sum() / max(left, 1), 5.0) / 5], np.float32)


# ------------------------------------------------------------------------------------------ the problem
class Problem:
    def __init__(self, net, T, K):
        self.net, self.T, self.K = net, T, K
        self.env = outbreak(net, T, K)
        self.model = Model(self.env)

    def seeds(self, rng, episodes):
        """Training episodes: the network of the test, a new outbreak every time."""
        for _ in range(episodes):
            yield int(rng.integers(1_000_000, 1 << 31))


class Episode:
    """Bookkeeping shared by the three adapters."""

    def __init__(self, problem, seed):
        self.p, self.env, self.model, self.seed = problem, problem.env, problem.model, seed

    def start(self):
        self.env.reset(self.seed)
        self.cases, self.sizes, self.found, self.wasted = [], [], 0, 0

    def play(self, action):
        cases = self.env.n - self.env.step(action)
        self.cases.append(cases)
        self.sizes.append(len(action))
        self.found += self.env.found
        return cases

    def report(self):
        return dict(seed=self.seed, cases=int(sum(self.cases)), found=self.found, unspent=int(self.env.left),
                    budgets=[int(k) for k in self.sizes], per_round=self.cases)


# ------------------------------------------------------------------------------------------ flat DQN
class FlatTask(Episode):
    """One person per step or close the day; the expected cases cured are paid at once, the rest at the end of the day."""
    n_feat, n_glob, n_adj, scale = N_FEAT, 5, 1, 10.0

    def reset(self):
        from flat_dqn import to_sparse
        self.start()
        if not hasattr(self.p, 'adj'):
            a = self.model.g.dense()
            self.p.adj = (to_sparse((a / np.maximum(a.sum(1, keepdims=True), 1)).astype(np.float32)),)
        self._day()

    def _day(self):
        self.b, self.chosen, self.paid = self.env.belief.copy(), [], 0.0

    def observe(self):
        from flat_dqn import Obs
        env, mark = self.env, np.zeros(self.env.n)
        mark[self.chosen] = 1
        left, rounds = env.left - len(self.chosen), env.T - env.t
        x = self.model.features(self.b, env.last_recovered, mark, rounds)
        valid = (mark == 0) & (left > 0)
        glob = np.append(globals_of(env, self.b, left), np.float32(len(self.chosen) / env.K))
        return Obs(x, self.p.adj, glob, valid, not (rounds == 1 and valid.any()), 1.0 / (1.0 + left / rounds))

    def add(self, u):
        gain = float(self.b[u])
        self.chosen.append(int(u))
        self.b[u] = 0.0
        self.paid += gain
        return gain / self.scale

    def end_day(self):
        cases = self.play(self.chosen)
        r = (-cases - self.paid) / self.scale
        if not self.env.done():
            self._day()
        return r

    def done(self):
        return self.env.done()

    def report(self):
        out = super().report()
        return dict(out, score=-float(out['cases']))


# ------------------------------------------------------------------------------------------ INTACT-RL
class State:
    def __init__(self, env, model):
        self.model, self.env, self.n = model, env, env.n
        self.b, self.rounds, self.recovered = env.belief.copy(), env.T - env.t, env.last_recovered.copy()
        self.hi = int(min(env.left, env.n))
        self.lo = self.hi if self.rounds == 1 else 0
        self.edges = (env.g.src, env.g.dst)
        self.glob, self._now = globals_of(env, self.b, env.left), model.next_cases(self.b)

    def without(self, chosen):
        b = self.b.copy()
        b[list(chosen)] = 0.0
        return b

    def effect(self, action):
        a = list(action)
        return np.array([self.b[a].sum(), self._now - self.model.next_cases(self.without(a)),
                         (self.b[a] * self.model.reach[self.rounds][a]).sum()])

    def marginals(self, chosen):
        return self.model.marginals(self.without(chosen), self.rounds)

    def features(self):
        return self.model.features(self.b, self.recovered, np.zeros(self.n), self.rounds), self.edges, self.glob

    def valid(self, chosen):
        ok = np.ones(self.n, bool)
        ok[list(chosen)] = False
        return ok if len(chosen) < self.hi else np.zeros(self.n, bool)


class World(Episode):
    def reset(self):
        self.start()
        self.total = 0.0

    def state(self):
        return State(self.env, self.model)

    def play(self, action):
        self.total -= super().play([int(v) for v in action])

    def done(self):
        return self.env.done()


class IntactProblem(Problem):
    name, d, n_feat, n_glob, higher_is_better = 'isi', 3, N_FEAT, 4, True

    def __init__(self, *a):
        super().__init__(*a)
        self.scale = float(self.K)

    def train_worlds(self, rng, episodes):
        for s in self.seeds(rng, episodes):
            yield World(self, s)

    def calibrate(self, rng, episodes=2):
        """Scale of the effects: random and highest-belief sets of several sizes, on episodes with an even split."""
        import core
        gs = []
        for w in self.train_worlds(rng, episodes):
            w.reset()
            while not w.done():
                s = w.state()
                order = np.argsort(-s.b, kind='stable')
                for _ in range(8 if s.hi else 0):
                    b = int(rng.integers(1, min(s.hi, 3 * self.K // self.T) + 1))
                    gs += [s.effect(order[:b]), s.effect(rng.choice(s.n, b, replace=False))]
                w.play(order[:int(np.ceil(s.hi / s.rounds))])
        g = np.array(gs)
        return core.Norm(g.mean(0), g.std(0) + 1e-6)


# ------------------------------------------------------------------------------------------ WS-option
def ws_classes(root, fast=True):
    """The wake-sleep option agent of experiments/ws_routing with a budget as the option."""
    sys.path.insert(0, str(Path(root) / 'experiments' / 'ws_routing'))
    import torch
    import agent as ws

    def pack(states):
        """ws.pack for states of one network: the adjacency is shared, not copied per state (same numbers, faster)."""
        mask = np.stack([np.append(~s.allowed, s.allowed.any()) for s in states])
        x = np.stack([s.x for s in states])
        return torch.from_numpy(x), torch.from_numpy(states[0].adj), torch.ones(len(states), x.shape[1], 1), torch.from_numpy(mask)

    if fast:
        ws.pack = pack

    class Decision:
        def __init__(self, ep):
            env = ep.env
            self.ep, self.n, self.rounds = ep, env.n, env.T - env.t
            self.left, self.T, self.K = env.left, env.T, env.K
            self.limit = int(min(env.left, env.n))
            self.b, self.selected = env.belief.copy(), np.zeros(env.n, bool)
            if not hasattr(ep.p, 'dense'):
                a = ep.model.g.dense()
                ep.p.dense = (a / np.maximum(a.sum(1, keepdims=True), 1)).astype('f')

        def options(self):
            a = np.arange(self.limit + 1, dtype='f')
            return np.stack([np.full_like(a, self.rounds / self.T), np.full_like(a, self.left / self.K), a / self.K], axis=1)

        def state(self, left):
            b = np.where(self.selected, 0.0, self.b)
            x = self.ep.model.features(b, self.ep.env.last_recovered, self.selected, self.rounds)
            x = np.column_stack([x, np.full(self.n, self.rounds / self.T, 'f'), np.full(self.n, self.left / self.K, 'f')])
            return ws.State(x, self.ep.p.dense, ~self.selected if left else np.zeros(self.n, bool))

    class WS(ws.WS):
        """choose() and run() follow the parent; only the budget rules of the AIM release replace its option rules:
        the asleep upper layer plays K/T a round and the last round spends what is left."""

        @torch.no_grad()
        def choose(self, dec, phase):
            options = dec.options()
            if not dec.limit or dec.rounds == 1:
                k = dec.limit
            elif phase == 'sleep':
                k = min(dec.limit, max(dec.K // dec.T, 1))
            elif phase == 'wake' and self.rng.random() < self.eps_high:
                k = self.rng.randrange(dec.limit + 1)
            else:
                k = int(ws.high_values(self.high, ws.pack([dec.state(0)]), options).argmax())
            seq = []
            for left in range(k, 0, -1):
                s = dec.state(left)
                if phase != 'test' and self.rng.random() < self.eps_low:
                    u = self.rng.choice(np.flatnonzero(s.allowed).tolist())
                else:
                    q = self.low(torch.from_numpy(s.x)[None], torch.from_numpy(s.adj))
                    u = int(q[0, :-1].masked_fill(torch.from_numpy(~s.allowed), -1e9).argmax())
                seq.append((s, u))
                dec.selected[u] = True
            seq.append((dec.state(0), -1))
            return seq, options[k]

        def run(self, ep, phase):
            ep.start()
            trajectory = []
            while not ep.env.done():
                dec = Decision(ep)
                seq, option = self.choose(dec, phase)
                trajectory.append((seq, option, -ep.play(np.flatnonzero(dec.selected)) / 10.0, dec.b))
            if phase == 'test':
                return ep.report()
            gain, gains = 0.0, []
            for _, _, reward, _ in reversed(trajectory):
                gain = reward + self.gamma * gain
                gains.append(gain)
            losses = []
            for t, (seq, option, reward, b) in enumerate(trajectory):
                self.mc.append((seq[0][0], option, gains.pop()))
                paid = 0.0                                 # expected cases cured are paid per person, as for the flat DQN
                for (s, u), (ns, _) in zip(seq, seq[1:]):
                    self.td.append((s, u, float(b[u]) / 10.0, ns, 1.0))
                    paid += float(b[u]) / 10.0
                done = t + 1 == len(trajectory)
                nxt = seq[-1][0] if done else trajectory[t + 1][0][0][0]
                self.td.append((seq[-1][0], -1, reward - paid, nxt, 0.0 if done else self.gamma))
                losses.append(self.learn())
            if phase == 'wake':
                self.eps_high = max(.1, self.eps_high * .98)
            return [sum(ep.cases), *np.mean(losses, axis=0), float(np.mean(ep.sizes))]

    return WS, N_FEAT + 2
