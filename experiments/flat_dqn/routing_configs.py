"""Other settings of the two routing problems, built on experiments/ws_routing without changing it.

DSIRP   p200_h10   shortage penalty 200 x holding cost, 10 periods    (the setting of experiments/ws_routing)
        p400_h10   shortage penalty 400 x holding cost ("high" in the DSIRP paper)
        p200_h6    the first 6 periods only (the paper's shorter evaluation horizon)
        p400_h6
        n20, n50, n100   20, 50 and 100 customers, penalty 200, 10 periods.  The released data set has 10 customers
                   in every instance; these are drawn by dsirp_gen.py from the recipe of the paper and
                   their tours are heuristic, not exact (see that file).
DDWP    TW2        time windows up to 2 h, 75 requests expected in each of 8 waves   (experiments/ws_routing)
        TW8        time windows up to 8 h
        DL2        deadlines up to 2 h after release
        TW2u       TW2 with single-peaked arrivals 20, 50, 80, 150, 150, 80, 50, 20 (600 in total, as TW2)

load() returns an object with the interface of inventory_task / wave_task (FEATURES, training,
testing, and replay for DDWP).  For the first setting of each problem it is the original module.
"""
import sys
import types

import numpy as np

DSIRP = dict(p200_h10=(200, 10), p400_h10=(400, 10), p200_h6=(200, 6), p400_h6=(400, 6))
DSIRP_SIZES = dict(n20=20, n50=50, n100=100)
# Cost scale of a generated size, so that a period's reward has the size it has on the released
# instances: 3000 (the scale of experiments/ws_routing) x the cost of the best rule at that size
# (16,545, 25,343 and 36,531) over its cost on the released instances (11,170), rounded.
DSIRP_SCALE = {20: 4500., 50: 7000., 100: 10000.}
DDWP = dict(TW2=('TW2', [75] * 8), TW8=('TW8', [75] * 8), DL2=('DL2', [75] * 8),
            TW2u=('TW2', [20, 50, 80, 150, 150, 80, 50, 20]))
BASE = dict(dsirp='p200_h10', ddwp='TW2')
CONFIGS = dict(dsirp=DSIRP, ddwp=DDWP)


def load(root, name, config=''):
    source = str(root / 'experiments' / 'ws_routing')
    if source not in sys.path:
        sys.path.insert(0, source)
    config = config or BASE[name]
    if name == 'dsirp':
        import inventory_task as base
        if config == BASE[name]:
            return base
        if config in DSIRP_SIZES:
            return _dsirp_generated(base, DSIRP_SIZES[config])
        return _dsirp(base, *DSIRP[config])
    import wave_task as base
    if config == BASE[name]:
        return base
    return _ddwp(base, *DDWP[config])


def _dsirp(base, penalty, horizon):
    class Variant(base.DSIRP):
        def __init__(self, path, rng=None):               # DSIRP.__init__ with the horizon and the penalty replaced
            d = base.instance(path)
            self.horizon = horizon
            self.d = dict(d, penalty=d['penalty'] * (penalty / 200.))   # the exported penalty is 200 x holding cost
            self.t, self.tour = 0, base.tsp(path)
            self.inv = d['initial'].copy()
            self.n = len(self.inv)
            hist, test = d['hist'], rng is None
            start = hist.shape[1] if test else int(rng.integers(20, hist.shape[1] - horizon + 1))
            self.hist = hist[:, :start]
            self.real = d['test'][:, :horizon] if test else hist[:, start:start + horizon]
            self.ctx = np.zeros((self.n, horizon, 8))
            if 'context_hist' in d:
                self.ctx = (d['context_test'][:, :horizon] if test else
                            d['context_hist'][:, start:start + horizon]) / 5.
            assert self.real.shape == (self.n, horizon)

        def observe(self):
            dec = super().observe()
            dec.time = (horizon - self.t) / horizon       # share of the horizon that is left
            dec.x[:, -2] = dec.time
            return dec

    def training(rng, total):
        for i in range(total):
            if i % len(base.FILES) == 0:
                order = rng.permutation(len(base.FILES))
            yield Variant(base.FILES[order[i % len(base.FILES)]], rng)

    def testing():
        for path in base.FILES:
            yield Variant(path)

    module = types.ModuleType('inventory_task')
    module.FEATURES, module.training, module.testing, module.DSIRP = base.FEATURES, training, testing, Variant
    return module


def _dsirp_generated(base, n):
    import dsirp_gen
    items = dsirp_gen.instances(n)
    routers = {}

    class Variant(base.DSIRP):
        scale = DSIRP_SCALE[n]

        def __init__(self, d, rng=None):                  # DSIRP.__init__ on a generated instance
            if d['name'] not in routers:
                routers[d['name']] = dsirp_gen.router(d['dist'])
            self.d, self.t, self.tour = d, 0, routers[d['name']]
            self.inv = d['initial'].copy()
            self.n = len(self.inv)
            hist, test = d['hist'], rng is None
            start = hist.shape[1] if test else int(rng.integers(20, hist.shape[1] - self.horizon + 1))
            self.hist = hist[:, :start]
            self.real = d['test'] if test else hist[:, start:start + self.horizon]
            self.ctx = np.zeros((self.n, self.horizon, 8))
            if 'context_hist' in d:
                self.ctx = (d['context_test'] if test else d['context_hist'][:, start:start + self.horizon]) / 5.
            assert self.real.shape == (self.n, self.horizon)

    def training(rng, total):
        for i in range(total):
            if i % len(items) == 0:
                order = rng.permutation(len(items))
            yield Variant(items[order[i % len(items)]], rng)

    def testing():
        for d in items:
            yield Variant(d)

    module = types.ModuleType('inventory_task')
    module.FEATURES, module.training, module.testing, module.DSIRP = base.FEATURES, training, testing, Variant
    return module


def _ddwp(base, sampling, requests):
    assert len(requests) == base.DDWP.horizon

    class Variant(base.DDWP):
        def __init__(self, path, seed):
            self.name, self.seed = path.stem, seed
            self.env = base.configure_environment(seed, base.base_map(path), 5., base.SAMPLING_METHODS[sampling],
                                                  list(requests))
            self.state, self.info = self.env.reset()

    def training(rng, total):
        for i in range(total):
            if i % len(base.MAPS) == 0:
                order = rng.permutation(len(base.MAPS))
            yield Variant(base.MAPS[order[i % len(base.MAPS)]], 10001 + i)

    def testing():
        for path in base.MAPS:
            for seed in range(1, 11):
                yield Variant(path, seed)

    def replay(rows):
        for env, row in zip(testing(), rows, strict=True):
            assert (env.name, env.seed) == (row['instance'], row['seed'])
            for d in row['days']:
                env.state, reward, done = env.env.step(d['routes'])
                assert -reward == d['cost']
            assert env.report(row['days'])['cost'] == row['cost']

    module = types.ModuleType('wave_task')
    module.FEATURES, module.training, module.testing = base.FEATURES, training, testing
    module.replay, module.DDWP = replay, Variant
    return module
