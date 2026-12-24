"""World models for routing, stock and treatment: learned parameters inside the known structure.

As in aim_world.py the model is told the structure (which quantity depends on which hidden
variable) and none of the numbers. It has KINDS hidden laws, more than there are. The numbers are
fitted by gradient ascent on the likelihood of the public records of played episodes. An imagined
episode is the same rules run with the learned numbers on the public graph of a training instance.
"""
from dataclasses import replace

import numpy as np
import torch
from torch.nn.functional import logsigmoid, softplus

from .base import binomial_table, poisson_table, quantile
from .rpp import RppEnv, plan_route
from .stock import StockEnv, StockFilter, plan_stock
from .treatment import TreatmentEnv, TreatmentFilter, coverage, plan_treatment

KINDS, LEVELS = 6, 5                        # hidden laws, hidden store levels of the model


def climb(make_params, loss, starts=3, steps=250, lr=.05):
    """Adam from several starts. Returns the parameters with the best likelihood."""
    best = None
    for s in range(starts):
        params = make_params(s)
        opt = torch.optim.Adam(params, lr=lr)
        for i in range(steps):
            for g in opt.param_groups:
                g["lr"] = lr*min(1., 2*(1-i/steps))
            value = loss(*params)
            opt.zero_grad()
            value.backward()
            opt.step()
        with torch.no_grad():
            value = float(loss(*params))
        if best is None or value < best[0]:
            best = value, [q.detach() for q in params]
    return best[1]


def leaf(x):
    return torch.tensor(np.asarray(x), dtype=torch.float64, requires_grad=True)


def group_sum(per_object, group, groups):
    return per_object.new_zeros(groups, *per_object.shape[1:]).index_add(0, group, per_object)


class World:
    """One imagined or real episode with the learned model `cfg`."""
    @classmethod
    def dream(cls, learned, base, rng):
        """Imagined episode on the public instance `base`, with a law, a state and noise from the model."""
        env = object.__new__(cls.Env)
        env.__dict__.update(base.__dict__)
        env.cfg, env.day, env._cash = learned, 0, type(base._cash)(str(learned.budget))
        env._noise = rng.random((learned.days, 3, learned.n))
        env._measure = rng.random((learned.days, learned.n))
        cls.draw(env, rng)
        return env


class StockWorld(World):
    Env = StockEnv
    intents = ("mean", "hope", "hope+", "caution")

    @staticmethod
    def draw(env, rng):
        c = env.cfg
        env._law = rng.integers(len(c.mixes), size=c.groups)
        cut = np.asarray(c.mixes)[env._law[env.group]].cumsum(1)
        env._level = np.minimum((rng.random(c.n)[:, None] >= cut).sum(1), len(c.rates)-1)
        env._pmf = poisson_table(c.rates)

    @staticmethod
    def fit(cfg, data, seed):
        """data: list of (group, records)."""
        n, size = cfg.n, 80
        exact, least = np.zeros((2, len(data)*n, size))
        for e, (_, recs) in enumerate(data):
            for r in recs:
                for i in set(np.flatnonzero(r.crates)) | set(r.report):
                    if i in r.report:
                        exact[e*n+i, min(r.report[i], size-1)] += 1
                    elif r.sales[i] < r.crates[i]*cfg.crate:
                        exact[e*n+i, r.sales[i]] += 1
                    else:
                        least[e*n+i, r.sales[i]] += 1
        exact, least = torch.tensor(exact), torch.tensor(least)
        group = torch.tensor(np.concatenate([g+e*cfg.groups for e, (g, _) in enumerate(data)]))
        k = torch.arange(size, dtype=torch.float64)
        fact = torch.lgamma(k+1)

        def loss(rate, mix):
            rate = softplus(rate).cumsum(0)[:, None]+.05
            logp = k*rate.log()-rate-fact
            tail = logp.exp().flip(1).cumsum(1).flip(1).clamp(1e-12, 1).log()
            like = exact @ logp.T+least @ tail.T                              # store, level
            law = torch.logsumexp(like[:, None]+mix.log_softmax(1)[None], 2)
            total = group_sum(law, group, len(data)*cfg.groups)
            # A weak pull to equal mixes keeps laws that no group uses sane.
            return -(torch.logsumexp(total, 1)-np.log(KINDS)).mean()-.002*mix.log_softmax(1).mean()

        def first(s):
            rng = np.random.default_rng([seed, s])
            return leaf(rng.uniform(1, 4, LEVELS)), leaf(rng.normal(0, 1.5, (KINDS, LEVELS)))
        rate, mix = climb(first, loss)
        mix = mix.softmax(1).numpy()
        return replace(cfg, rates=tuple((softplus(rate).cumsum(0)+.05).tolist()), mixes=tuple(map(tuple, (mix/mix.sum(1, keepdims=True)).tolist())))

    def __init__(self, learned, env):
        self.cfg, self.env, self.filter = learned, env, StockFilter(learned, env.group)
        self.tried = np.zeros(learned.n)
        self.cover = env.zone[:, None] == env.zone[None]
        if learned.scope != "zone":
            self.cover = np.eye(learned.n, dtype=bool)
        self.refresh()

    def update(self, rec):
        self.filter.update(rec)
        self.tried += rec.crates > 0
        self.refresh()

    def refresh(self):
        self.law, self.level = self.filter.posterior()
        r = np.asarray(self.cfg.rates)
        self.mean = self.level @ r
        self.sd = np.sqrt((self.level @ r**2-self.mean**2).clip(0))
        self.doubt = self.sd**2

    def summary(self):
        top = np.sort(self.mean)[::-1]
        return [*(np.array([top[:5].mean(), top[:10].mean(), top[:20].mean(), top.mean()])/10), self.sd.mean()/5,
                self.sd.max()/5, (self.tried > 0).mean(), np.sort(self.mean+self.sd)[-10:].mean()/10]

    @staticmethod
    def secret(env):
        r = np.sort(np.asarray(env.cfg.rates)[env._level])[::-1]
        return [r[:5].mean()/10, r[:10].mean()/10, r[:20].mean()/10, r.mean()/10]

    def decode(self, money, z):
        tilt = (0., .5, 1.5, -.5)[z]
        w = self.level*np.exp(tilt*np.arange(self.level.shape[1]))
        return plan_stock(self.cfg, self.env.zone, w/w.sum(1, keepdims=True), money)

    @staticmethod
    def sites(action):
        return list(action)


class TreatmentWorld(World):
    Env = TreatmentEnv
    intents = ("horizon", "short", "worst", "best")

    @staticmethod
    def draw(env, rng):
        c = env.cfg
        env._law = rng.integers(len(c.rises), size=c.groups)
        env._level = np.minimum((rng.random(c.n)[:, None] >= np.cumsum(c.start)).sum(1), len(c.start)-1)
        env._cases = poisson_table(np.asarray(c.burden)*c.reporting)
        env._positives = binomial_table(c.survey, c.prevalence)

    @staticmethod
    def fit(cfg, data, seed):
        """data: list of (group, adjacency, records). Exact likelihood of the hidden levels."""
        T, L = cfg.days, len(cfg.start)
        stack = lambda f: torch.tensor(np.array([np.concatenate([f(a, r[t]) for _, a, r in data]) for t in range(T)]))
        treated = stack(lambda a, r: r.treated.astype(float))
        cover = stack(lambda a, r: coverage(a, r.treated))
        cases = stack(lambda a, r: r.cases.astype(float))

        def survey(a, r):
            out = np.full(cfg.n, -1.)
            out[list(r.report)] = list(r.report.values())
            return out
        found = stack(survey)
        group = torch.tensor(np.concatenate([g+e*cfg.groups for e, (g, _, _) in enumerate(data)]))

        def loss(start, rate, test, cure, guard, rise):
            rate = softplus(rate).cumsum(0)[None]+1e-3
            cure, guard, rise = cure.sigmoid(), guard.sigmoid(), rise.sigmoid()
            b = start.softmax(0).expand(len(group), KINDS, L)
            total = 0.
            for t in range(T):
                heal = (treated[t]*cure)[:, None, None]
                b = b*(1-heal)
                b = torch.cat([b[..., :1]+heal, b[..., 1:]], 2)
                up = b[..., :-1]*(rise*(1-guard*cover[t][:, None]))[..., None]
                zero = up.new_zeros(*up.shape[:2], 1)
                b = b-torch.cat([up, zero], 2)+torch.cat([zero, up], 2)
                like = cases[t][:, None]*rate.log()-rate-torch.lgamma(cases[t][:, None]+1)
                y = found[t][:, None]
                like = like+(y >= 0)*(y.clamp(min=0)*logsigmoid(test)+(cfg.survey-y.clamp(min=0))*logsigmoid(-test))
                b = b*like.exp()[:, None]
                size = b.sum(2, keepdim=True).clamp(min=1e-30)
                total = total+size[..., 0].log()
                b = b/size
            return -(torch.logsumexp(group_sum(total, group, len(data)*cfg.groups), 1)-np.log(KINDS)).mean()

        def first(s):
            rng = np.random.default_rng([seed, s])
            return (leaf(np.zeros(L)), leaf(rng.uniform(-3, -1, L)), leaf(np.linspace(-3, 1, L)), leaf(rng.normal(0, 1)),
                    leaf(rng.normal(0, 1)), leaf(np.linspace(-3, 1, KINDS)+rng.normal(0, .3, KINDS)))
        start, rate, test, cure, guard, rise = climb(first, loss, starts=2, steps=150, lr=.08)
        start = start.softmax(0).numpy()
        return replace(cfg, start=tuple(start/start.sum()), burden=tuple(((softplus(rate).cumsum(0)+1e-3)/cfg.reporting).tolist()),
                       prevalence=tuple(test.sigmoid().tolist()), cure=float(cure.sigmoid()), protection=float(guard.sigmoid()),
                       rises=tuple(rise.sigmoid().tolist()))

    def __init__(self, learned, env):
        self.cfg, self.env, self.filter = learned, env, TreatmentFilter(learned, env.group, env.adj)
        self.cover = env.adj | np.eye(learned.n, dtype=bool)
        self.cases = np.zeros(learned.n)
        self.refresh()

    def update(self, rec):
        self.filter.update(rec)
        self.cases = rec.cases
        self.refresh()

    def refresh(self):
        self.law, self.level = self.filter.posterior()
        daily, w = np.asarray(self.cfg.burden)*self.cfg.reporting, self.law[self.env.group]
        self.mean = (w*(self.level @ daily)).sum(1)
        self.doubt = (w*(self.level @ daily**2)).sum(1)-self.mean**2

    def summary(self):
        rise, top = self.law @ np.asarray(self.cfg.rises), np.sort(self.mean)[::-1]
        return [top[:3].mean(), top[:8].mean(), top.mean(), top[-10:].mean(), self.doubt.mean(), rise.mean(), rise.max(), self.cases.mean()]

    @staticmethod
    def secret(env):
        daily = np.sort((np.asarray(env.cfg.burden)*env.cfg.reporting)[env._level])[::-1]
        return [daily[:3].mean(), daily[:8].mean(), daily.mean(), np.asarray(env.cfg.rises)[env._law[env.group]].mean()]

    def decode(self, money, z):
        law, days = self.law, self.env.days_left
        if z == 1:
            days = min(days, 3)
        elif z > 1:
            law = law*np.exp((3. if z == 2 else -3.)*np.asarray(self.cfg.rises))
            law = law/law.sum(1, keepdims=True)
        return plan_treatment(self.cfg, self.env.group, self.env.adj, law, self.level, days, int(money+1e-9))

    @staticmethod
    def sites(action):
        return list(action)


class RppWorld(World):
    Env = RppEnv
    intents = ("now", "regret", "regret+", "cluster", "near")

    @staticmethod
    def draw(env, rng):
        env._law = rng.integers(len(env.cfg.laws), size=env.cfg.groups)
        env._price, env.open, env.at = env.start_prices.copy(), np.ones(env.cfg.n, bool), 0
        env.open[0] = False

    @staticmethod
    def moves(last, age, prices):
        """Price changes since the last look: (city, days, change)."""
        return [(i, age[i], p-last[i], p) for i, p in prices.items()]

    @staticmethod
    def fit(cfg, data, seed):
        """data: list of (group, moves). A change over a days is taken as Gaussian; the floor is censored."""
        rows = np.array([(g[i]+e*cfg.groups, a, d, p <= cfg.floor+1e-9) for e, (g, moves) in enumerate(data) for i, a, d, p in moves])
        group = torch.tensor(rows[:, 0].astype(int))
        a, d, low = (torch.tensor(rows[:, j]) for j in (1, 2, 3))

        def loss(trend, width):
            mean, sd = trend*a[:, None]/20, (softplus(width)/20+.002)*a[:, None].sqrt()
            z = (d[:, None]-mean)/sd
            like = torch.where(low[:, None] > 0, torch.special.log_ndtr(z), -.5*z**2-sd.log())
            total = group_sum(like, group, len(data)*cfg.groups)
            return -(torch.logsumexp(total, 1)-np.log(KINDS)).mean()

        def first(s):
            rng = np.random.default_rng([seed, s])
            return leaf(rng.normal(0, .7, KINDS)), leaf(rng.normal(0, 1, KINDS))
        trend, width = climb(first, loss, starts=6)
        # The rules draw a uniform change of half-width sqrt(3) standard deviations.
        return replace(cfg, laws=tuple(zip((trend/20).tolist(), ((softplus(width)/20+.002)*3**.5).tolist())))

    def __init__(self, learned, env):
        self.cfg, self.env = learned, env
        self.last, self.age, self.logp = env.start_prices.copy(), np.zeros(learned.n), np.zeros((learned.groups, len(learned.laws)))
        self.trend, width = np.asarray(learned.laws).T
        self.sd = width/3**.5
        self.cover = env.near
        self.log = []
        self.refresh()

    def update(self, rec):
        # A visited city shows its price before the change of the day.
        look = lambda prices: self.learn([(i, self.age[i], p-self.last[i], p) for i, p in prices.items() if self.age[i] > 0])
        look({i: float(rec.gains[i]) for i in rec.route})
        self.age += 1
        new = {**rec.seen, **rec.report}
        look(new)
        for i, p in new.items():
            self.last[i], self.age[i] = p, 0
        self.refresh()

    def learn(self, moves):
        self.log += moves
        if not moves:
            return
        i, a, d, p = (np.array(x) for x in zip(*moves))
        mean, sd = self.trend*a[:, None], self.sd*np.sqrt(a)[:, None]
        z = (d[:, None]-mean)/sd
        low = torch.special.log_ndtr(torch.tensor(z)).numpy()
        like = np.where((p <= self.cfg.floor+1e-9)[:, None], low, -.5*z**2-np.log(sd))
        np.add.at(self.logp, self.env.group[i.astype(int)], like)

    def refresh(self):
        law = np.exp(self.logp-self.logp.max(1, keepdims=True))
        self.law = law/law.sum(1, keepdims=True)
        w = self.law[self.env.group]
        self.drift = w @ self.trend
        self.mean = np.maximum(self.last+self.age*self.drift, self.cfg.floor)
        spread = (w @ self.trend**2-self.drift**2).clip(0)
        self.doubt = (self.age+1)*(w @ self.sd**2)+spread*max(1, self.env.days_left-1)**2

    def summary(self):
        on = self.env.open
        p, f = np.sort(self.mean[on])[::-1], np.sort((self.mean+self.drift*(self.env.days_left-1))[on])[::-1]
        g = self.law @ self.trend
        return [p[:5].mean(), p[:20].mean(), f[:5].mean(), f[:20].mean(), g.min()*20, g.max()*20, self.doubt.mean()*20, self.env.dist[0, self.env.at]]

    @staticmethod
    def secret(env):
        trend = np.asarray(env.cfg.laws)[env._law[env.group], 0]
        p, f = (np.sort(x[env.open])[::-1] for x in (env._price, env._price+trend*(env.days_left-1)))
        return [p[:20].mean(), f[:20].mean(), trend.min()*20, trend.max()*20]

    def decode(self, money, z):
        """A city that gains value is worth keeping; one that loses value is worth taking now."""
        value, left = self.mean.copy(), self.env.days_left-1
        if z in (1, 2, 3):
            value -= (.5 if z == 1 else 1.)*self.drift*left
        if z in (3, 4):
            # Prefer the middle of what is still valuable, so that later days start close to it.
            near = np.exp(-self.env.dist/.15)*self.env.open
            value += .3*(near @ value/np.maximum(near.sum(1), 1e-9)-value.mean())
        value = np.where(self.env.open, value, -np.inf)
        size = min(int(money+1e-9), int(self.env.open.sum()))
        return plan_route(self.cfg, self.env.dist, self.env.at, value, size, left == 0)

    @staticmethod
    def sites(action):
        return list(action)


WORLDS = {"rpp": RppWorld, "stock": StockWorld, "treatment": TreatmentWorld}
