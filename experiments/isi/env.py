"""Infectious disease intervention (ISI): multi-round active screening on a contact network.

Dynamics and belief follow REMEDY (Ou et al., AAMAS 2020, arXiv 1903.06113) and the environment of its RL
successor (AAMAS 2021, arXiv 2101.02766, github.com/chinandy1991/RL_Active_Screening):

  state       every person is susceptible or infected (SIS); who is infected is hidden
  one round   1. the people in A are screened: the infected among them are cured at once
              2. reward = number of people who are not infected now
              3. every infected person infects each susceptible contact with probability alpha, and recovers
                 with probability c.  Only these natural recoveries are observed (the person visits a clinic)
  belief      marginal probability of infection per person: condition on "did not recover", then one step of
              the infection model with independent neighbours (REMEDY, Algorithm 1)
  start       papers: 25% infected, `survey` = 10 rounds without screening, the belief starts at 0.5

Changed for sequential stochastic combinatorial optimisation:
  * the papers screen at most k people in every round; here a total of K screenings may be split freely over
    the T rounds, as in WS-option;
  * with the papers' endemic start (25% infected plus 10 rounds) spending everything in the first round is the
    best or nearly the best split at every budget tried (sweep.py), so there is nothing to decide.  The
    benchmark (OUTBREAK) is therefore an outbreak: 2% infected at unknown places, a known prior of 2%, and an
    infection from outside with probability `imports` per person and round.  Waiting reveals where the
    disease is, and lets it grow.  alpha = 3 c / lambda: three times the epidemic threshold.

All coins of an episode come from one seed and are drawn per person / contact and round, so every policy
meets the same world on the same seed.
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUTBREAK = dict(c=0.3, start=0.02, survey=0, prior=None, imports=0.005)
GRAPHS = dict(hospital='Hospital', india='India', face='Exhibition')


class Graph:
    def __init__(self, n, pairs):
        self.n = n
        pairs = sorted({(min(u, v), max(u, v)) for u, v in pairs if u != v})
        e = np.array(pairs, dtype=np.int64).reshape(-1, 2)
        self.src, self.dst = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])
        self.deg = np.bincount(self.src, minlength=n)
        self.dmax = float(max(1, self.deg.max(initial=1)))

    def spread(self, x):
        """Sum of x over the contacts of every person."""
        return np.bincount(self.dst, weights=x[self.src], minlength=self.n)

    def dense(self):
        a = np.zeros((self.n, self.n))
        a[self.src, self.dst] = 1.0
        return a


def load(name):
    """A contact network of the papers; repeated contacts count once, as nx.read_edgelist does."""
    index, pairs = {}, []
    for line in open(HERE / 'graphs' / f'{GRAPHS[name]}.txt'):
        part = line.split('#')[0].split()
        if len(part) >= 2:
            pairs.append(tuple(index.setdefault(int(v), len(index)) for v in part[:2]))
    return Graph(len(index), pairs)


def step_belief(g, b, screened, recovered, alpha, c, imports=0.0):
    """Belief at the next round.  screened, recovered: boolean masks."""
    x = (1 - c) * b / ((1 - b) + (1 - c) * b)             # still infected given no visit to the clinic
    x = np.where(recovered, 1.0, x)                        # was infected, so it could infect others
    x = np.where(screened, 0.0, x)
    escape = (1 - imports) * np.exp(g.spread(np.log1p(-np.minimum(alpha * x, 1 - 1e-12))))
    out = x + (1 - x) * (1 - escape)
    out[recovered] = 0.0
    return out


class Env:
    def __init__(self, graph, T=10, K=20, alpha=0.1, c=0.1, start=0.25, survey=10, prior=0.5, imports=0.0):
        self.g, self.n, self.T, self.K = graph, graph.n, T, K
        self.alpha, self.c, self.imports, self.survey = alpha, c, imports, survey
        self.sick0 = max(1, int(round(start * graph.n)))
        self.prior = self.sick0 / graph.n if prior is None else prior

    def reset(self, seed):
        g, rng = self.g, np.random.default_rng(seed)
        self.infected = np.zeros(g.n, bool)
        self.infected[rng.permutation(g.n)[:self.sick0]] = True
        rounds = self.survey + self.T
        self._catch = rng.random((rounds, len(g.src))) < self.alpha
        self._heal = rng.random((rounds, g.n)) < self.c
        self._import = rng.random((rounds, g.n)) < self.imports
        self.belief, self._round, self.t, self.left = np.full(g.n, float(self.prior)), 0, 0, self.K
        self.last_recovered = np.zeros(g.n, bool)
        for _ in range(self.survey):
            self._advance(np.zeros(g.n, bool))
        return self.belief

    def _advance(self, screened):
        g, sick, r = self.g, self.infected, self._round
        hit = self._import[r].copy()
        hit[g.dst[self._catch[r] & sick[g.src]]] = True
        recovered = sick & self._heal[r]
        self.belief = step_belief(g, self.belief, screened, recovered, self.alpha, self.c, self.imports)
        self.infected = (sick & ~recovered) | (hit & ~sick)
        self.last_recovered, self._round = recovered, r + 1

    def step(self, action):
        """Screen the people in `action`; returns the number of people not infected right after the screening."""
        action = np.asarray(action, dtype=np.int64)
        assert len(set(action.tolist())) == len(action) <= self.left, 'more screenings than left, or one person twice'
        screened = np.zeros(self.n, bool)
        screened[action] = True
        self.found = int((self.infected & screened).sum())
        self.infected = self.infected & ~screened
        reward = self.n - int(self.infected.sum())
        self.left -= len(action)
        self._advance(screened)
        self.t += 1
        return reward

    def done(self):
        return self.t >= self.T


def outbreak(name, T, K):
    g = load(name)
    alpha = 3 * OUTBREAK['c'] / float(np.linalg.eigvalsh(g.dense())[-1])
    return Env(g, T, K, alpha=alpha, **OUTBREAK)
