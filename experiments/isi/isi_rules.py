"""Policies without learning: a schedule (how many people today) times a ranking (whom).

Rankings   random, degree, eigenvalue (greedy drop of the largest eigenvalue), belief (REMEDY's MaxBelief),
           remedy (Fast-REMEDY: upper bound of the infections caused until the end, exact powers instead of
           Lanczos), as in the two active screening papers
Schedules  even       what is left / rounds left (the papers' fixed budget per round when nothing is saved)
           front      as much as possible as early as possible
           frac:f     a share f of what is left every round, the rest in the last round
           wait:d     nothing for d rounds, then everything
           belief:p   everybody whose belief is above p, as far as the budget goes
           All of them spend what is left in the last round.
"""
import math

import numpy as np

RANKINGS = ('random', 'degree', 'eigenvalue', 'belief', 'remedy')


def eigen_order(g):
    a, alive, order = g.dense(), np.arange(g.n), []
    while len(alive) > 1:
        sub = a[np.ix_(alive, alive)]
        if not sub.any():
            break
        u = np.abs(np.linalg.eigh(sub)[1][:, -1])
        i = int(u.argmax())                                # first-order drop of the eigenvalue is 2 lambda u_i^2
        order.append(int(alive[i]))
        alive = np.delete(alive, i)
    return np.array(order + alive.tolist())


class Rules:
    def __init__(self, g, alpha, c, T):
        self.g, n = g, g.n
        self._eigen = None
        a = g.dense()
        future = alpha * a + (1 - c) * np.eye(n)
        self.first = alpha * a + np.eye(n)                 # this round: who recovered is known
        self.reach = [np.zeros(n)]                         # 1' (I + M + ... + M^(h-1))
        term = np.ones(n)
        for _ in range(T):
            self.reach.append(self.reach[-1] + term)
            term = term @ future

    @property
    def eigen(self):
        if self._eigen is None:                            # slow, so only when it is asked for
            self._eigen = np.empty(self.g.n)
            self._eigen[eigen_order(self.g)] = np.arange(self.g.n, 0, -1)
        return self._eigen

    def score(self, ranking, env, rng):
        if ranking == 'random':
            return rng.random(self.g.n)
        if ranking == 'degree':
            return self.g.deg.astype(float)
        if ranking == 'eigenvalue':
            return self.eigen
        if ranking == 'belief':
            return env.belief
        left = env.T - env.t                               # rounds whose reward today's screening can change
        return self.reach[left] * (self.first @ env.belief)

    def act(self, ranking, schedule, env, rng):
        b = min(size(schedule, env.left, env.T - env.t, env.t, env.belief), env.n)
        s = self.score(ranking, env, rng)
        return np.lexsort((-env.belief, -s))[:b] if b else np.zeros(0, int)


def size(schedule, left, rounds, t=0, belief=None):
    if rounds == 1 or schedule == 'front':
        return left
    if schedule == 'even':
        return math.ceil(left / rounds)
    kind, value = schedule.split(':')
    if kind == 'wait':
        return left if t >= int(value) else 0
    if kind == 'belief':
        return min(left, int((belief > float(value)).sum()))
    return min(left, int(round(float(value) * left)))
