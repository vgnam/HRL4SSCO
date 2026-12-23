#!/usr/bin/env python
"""ML-CO of the DSIRP paper (Greif et al., arXiv 2402.04463) on the generated instances with 20 and 50 customers.

    python mlco.py --n 20 --instance 0 --source history --seed 42 --out ../runs_mlco/...

A port of src/pipeline_dagger.jl, stat_model.jl and evaluation_pipeline.jl of github.com/tonigreif/InferOpt_DSIRP (their
default paradigm) with their default settings.  One model is trained for every instance, as there:

  prize of customer i = w1 . relu(hold (stock - need)) + w2 . relu(penalty (need - stock)), need = cumulative demand of 1..6
  periods at 12 quantiles of the past demands (contextual instances: plus a linear model of the 8 features and their products)
  decision  = CPCTSP with these prizes
  training  = 150 epochs at most; per epoch 20 periods are played by a mixture of the anticipative and the current policy, in every
              state 5 demand scenarios are solved to optimality and their first period is the label; then up to 50 full-batch Adam steps
              on the Fenchel-Young loss (5 perturbed CPCTSPs, epsilon 20); stop 5 epochs after the best cost on 5 validation scenarios

What differs from their code
  * the solvers (solvers.py) replace Gurobi;
  * --source history: training and validation demands are drawn from each customer's past demands and only the features of the
    current period are known, the information that WS-option, the flat DQN and INTACT-RL have.
    --source paper: demands are drawn from the true distribution (bimodal: their equal mixture of the two modes) and the features of
    the next 6 periods are known in advance, as in their code and paper;
  * contextual instances: their mixture policy looks for features in a list that holds only demands; the past samples are used here;
  * the test plays the environment of the other methods (flat_dqn/routing_configs.py), so tours are priced by the same router.
"""
import argparse
import csv
import itertools
import json
import os
import sys
import time
from pathlib import Path

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'flat_dqn')]
import dsirp_gen  # noqa: E402
import solvers as S  # noqa: E402

QUANTILES = np.array([0.01, 0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 0.99])
PAIRS = list(itertools.combinations(range(8), 2))
AHEAD = 6
CFG = dict(epochs=150, inner=50, periods=20, scenarios=5, alpha_0=1.0, alpha_decay=0.05, alpha_min=0.1, keep_epochs=10, keep_share=0.5,
           patience=5, lr=0.01, samples=5, epsilon=20.0, irp_rounds=3000, kicks=5, test_kicks=200)


def with_products(x):
    """The 8 features and their 28 products."""
    a, b = zip(*PAIRS)
    return np.concatenate([x, x[..., list(a)] * x[..., list(b)]], axis=-1)


class Instance:
    def __init__(self, d, source='history', parameters=None):
        self.d, self.name, self.family, self.source = d, d['name'], d['name'].split('-')[0], source
        self.n, self.cap = len(d['maximum']), float(d['cap'])
        self.top, self.hold, self.pen = (np.asarray(d[k], float) for k in ('maximum', 'hold', 'penalty'))
        self.dist, self.initial, self.hist = np.ascontiguousarray(d['dist'], float), np.asarray(d['initial'], float), np.asarray(d['hist'], float)
        self.context = d.get('context_hist')
        self.table = S.tour_table(self.dist) if self.n <= 20 else np.zeros(1, np.float32)
        self.parameters = parameters

    def draw(self, rng, periods):
        """Demands [n, periods] and, for contextual instances, their features [n, periods, 8]; independent over customers and periods."""
        if self.source == 'history' or self.family == 'contextual':
            at = rng.integers(0, self.hist.shape[1], (self.n, periods))
            demand = np.take_along_axis(self.hist, at, axis=1)
            return demand, None if self.context is None else np.take_along_axis(self.context, at[..., None], axis=1)
        modes = self.parameters
        out = np.stack([dsirp_gen.truncated(rng, m[:, None], s[:, None], self.top[:, None], (self.n, periods)) for m, s in modes])
        pick = rng.integers(0, len(modes), (self.n, periods))
        return np.take_along_axis(out, pick[None], axis=0)[0], None

    def irp(self, inv, demand, rounds, seed):
        return S.irp(np.asarray(inv, float), self.top, np.ascontiguousarray(demand, float), self.hold, self.pen, self.cap, self.dist, rounds, np.array([seed], np.uint64))

    def cpctsp(self, thetas, invs, kicks, seed, exact=True):
        table = self.table if exact else np.zeros(1, np.float32)
        return S.cpctsp_batch(np.ascontiguousarray(thetas), np.ascontiguousarray(self.top - invs), self.cap, self.dist, table, kicks, np.array([seed], np.uint64))


def true_parameters(n, index):
    """(means, sds) of the modes of a generated instance: dsirp_gen.make draws them and does not store them."""
    seen, real = [], dsirp_gen.truncated

    def spy(rng, mean, sd, high, size):
        if np.ndim(mean) == 2:
            seen.append((np.asarray(mean, float)[:, 0], np.asarray(sd, float)[:, 0]))
        return real(rng, mean, sd, high, size)

    family = dsirp_gen.FAMILIES[index // 10]
    dsirp_gen.truncated = spy
    try:
        d = dsirp_gen.make(family, n, index % 10)
    finally:
        dsirp_gen.truncated = real
    if family != 'contextual':
        assert np.allclose(sum(m for m, _ in seen) / len(seen), d['maximum'] - d['initial'])
    return seen


class Model(torch.nn.Module):
    def __init__(self, inst):
        super().__init__()
        m = AHEAD * len(QUANTILES)
        self.w_hold = torch.nn.Parameter(torch.full((m,), -1.0 / m, dtype=torch.float64))
        self.w_pen = torch.nn.Parameter(torch.full((m,), 1.0 / m, dtype=torch.float64))
        self.regression = torch.nn.Parameter(torch.zeros(36, dtype=torch.float64)) if inst.context is not None else None
        self.hold, self.pen = torch.tensor(inst.hold), torch.tensor(inst.pen)
        self.k = torch.arange(AHEAD, dtype=torch.float64)

    def forward(self, inv, quant, feat):
        """inv [s, n], quant [s, n, 12], feat [s, n, 6, 36] or None -> prizes [s, n]."""
        need = quant[:, :, None, :]                        # [s, n, period, quantile]
        if self.regression is not None:
            need = need + (feat @ self.regression)[..., None]
        need = torch.relu(need).expand(-1, -1, AHEAD, -1)
        total = need[:, :, :1] + self.k[:, None] * need[:, :, 1:].mean(2, keepdim=True)
        total = total.transpose(2, 3).reshape(*inv.shape, -1)
        stock = inv[..., None]
        return torch.relu(self.hold[:, None] * (stock - total)) @ self.w_hold + torch.relu(self.pen[:, None] * (total - stock)) @ self.w_pen


def quantiles(hist):
    return np.quantile(hist, QUANTILES, axis=1).T


def features(inst, ctx):
    """[n, 6, 8] features of the coming periods -> what the model sees; unknown future features enter as zero."""
    if ctx is None:
        return np.zeros((inst.n, 0, 36), np.float32)
    f = with_products(ctx)
    if inst.source == 'history':
        f[:, 1:] = 0.0
    return f.astype(np.float32)


def decide(inst, model, inv, hist, ctx, kicks, seed):
    with torch.no_grad():
        theta = model(torch.tensor(inv)[None], torch.tensor(quantiles(hist))[None], torch.tensor(features(inst, ctx), dtype=torch.float64)[None]).numpy()
    return inst.cpctsp(theta, inv[None], kicks, seed)[0], theta[0]


def play(inst, model, demand, ctx, hist, inv, kicks):
    """Cost of the policy on one demand path (evaluate_pctsp); tours are exact up to 20 customers, 2-opt/Or-opt above."""
    inv, total, route = inv.copy(), np.zeros(3), None
    for t in range(10):
        go, _ = decide(inst, model, inv, np.concatenate([hist, demand[:, :t]], axis=1), None if ctx is None else ctx[:, t:t + AHEAD], kicks, 1 + t)
        if len(inst.table) > 1:
            length = float(inst.table[sum(1 << int(i) for i in np.flatnonzero(go))])
        else:
            route = route or dsirp_gen.router(inst.dist)
            length = route(frozenset((np.flatnonzero(go) + 1).tolist()))[0]
        after = np.where(go, inst.top, inv) - demand[:, t]
        inv = np.maximum(after, 0.0)
        total += inv @ inst.hold, np.maximum(-after, 0.0) @ inst.pen, length
    return total


def train(inst, seed, cfg, say=print, hours=0.0):
    rng = np.random.default_rng([seed, 77])
    torch.manual_seed(seed)
    model = Model(inst)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    check = [inst.draw(np.random.default_rng([2402, seed, k]), 10 + AHEAD - 1) for k in range(cfg['scenarios'])]
    inv, hist, past = inst.initial.copy(), inst.hist.copy(), None if inst.context is None else inst.context
    old, best, log, start = [], None, [], time.time()
    for e in range(1, cfg['epochs'] + 1):
        clock, now = time.time(), []
        old = old[-cfg['scenarios'] * cfg['periods'] * cfg['keep_epochs']:]
        alpha = max(cfg['alpha_min'], cfg['alpha_0'] * np.exp(-cfg['alpha_decay'] * e))
        demand, ctx = inst.draw(rng, AHEAD)
        for p in range(cfg['periods']):
            if rng.random() < alpha:                       # anticipative policy on a forecast from the past
                guess = hist[:, -AHEAD:].copy()
                if ctx is not None:                        # contextual: the past demand with the most similar features
                    for k in range(AHEAD if inst.source == 'paper' else 1):
                        near = ((past - ctx[:, k:k + 1]) ** 2).sum(2).argmin(1)
                        guess[:, k] = inst.hist[np.arange(inst.n), near]
                go = inst.irp(inv, guess, cfg['irp_rounds'], int(rng.integers(1, 1 << 62)))[0][:, 0]
            else:
                go, _ = decide(inst, model, inv, hist, ctx, cfg['test_kicks'], int(rng.integers(1, 1 << 62)))
            inv = np.maximum(np.where(go, inst.top, inv) - demand[:, 0], 0.0)
            hist = np.concatenate([hist[:, 1:], demand[:, :1]], axis=1)
            more, more_ctx = inst.draw(rng, 1)
            demand = np.concatenate([demand[:, 1:], more], axis=1)
            ctx = None if ctx is None else np.concatenate([ctx[:, 1:], more_ctx], axis=1)
            quant = quantiles(hist)
            for _ in range(cfg['scenarios']):
                roll, roll_ctx = inst.draw(rng, AHEAD)
                label = inst.irp(inv, roll, cfg['irp_rounds'], int(rng.integers(1, 1 << 62)))[0][:, 0]
                now.append((inv.copy(), quant, features(inst, roll_ctx), label))
        made = time.time() - clock
        pick = [old[i] for i in rng.integers(0, len(old), round(cfg['keep_share'] * len(old)))] if old else []
        batch = pick + now
        I, Q, F, Y = (np.stack([b[k] for b in batch]) for k in range(4))
        tI, tQ, tF = torch.tensor(I), torch.tensor(Q), torch.tensor(F, dtype=torch.float64)
        M, loads = cfg['samples'], np.repeat(I, cfg['samples'], axis=0)
        for _ in range(max(1, cfg['inner'] - int(np.ceil(0.5 * e)) + 1)):
            theta = model(tI, tQ, tF)
            noisy = np.repeat(theta.detach().numpy(), M, axis=0)
            noisy = noisy + cfg['epsilon'] * rng.standard_normal(noisy.shape)
            y = inst.cpctsp(noisy, loads, cfg['kicks'], int(rng.integers(1, 1 << 62)), exact=inst.n <= 10)   # above: the search, as good and faster
            grad = (y.reshape(len(batch), M, -1).mean(1) - Y) / len(batch)     # gradient of the Fenchel-Young loss in the prizes
            opt.zero_grad()
            theta.backward(torch.tensor(grad))
            opt.step()
        cost = sum(play(inst, model, d, c, inst.hist, inst.initial, cfg['test_kicks']).sum() for d, c in check) / len(check)
        log.append(dict(epoch=e, cost=float(cost), off=float(np.abs(grad).sum() * 1.0), samples=len(batch), make=round(made, 1), total=round(time.time() - clock, 1)))
        if best is None or cost < best[0]:
            best = cost, e, {k: v.detach().clone() for k, v in model.state_dict().items()}
        say(f'epoch {e}: validation cost {cost:.0f} (best {best[0]:.0f} in epoch {best[1]}), {len(batch)} samples, labels {made:.0f} s, epoch {time.time() - clock:.0f} s')
        if best[1] + cfg['patience'] == e or (hours and time.time() - start > hours * 3600):
            break
        old += now
    model.load_state_dict(best[2])
    return model, dict(best_epoch=best[1], best_cost=float(best[0]), epochs=len(log), stopped='patience' if best[1] + cfg['patience'] == e else 'limit', log=log)


def test(inst, model, env, cfg, seed):
    """The 10 test periods in the environment that also scores the other methods."""
    extra = None
    if inst.context is not None:                           # features after the last test period: never seen by the environment, drawn from the past
        extra = np.concatenate([env.ctx * 5.0, inst.draw(np.random.default_rng([99, seed]), AHEAD)[1]], axis=1)
    days = []
    for t in range(env.horizon):
        env.observe()
        go, _ = decide(inst, model, env.inv.astype(float), env.hist, None if extra is None else extra[:, t:t + AHEAD], cfg['test_kicks'], 1 + t)
        days.append(env.step(go))
    return env.report(days)


def environments(n):
    import routing_configs
    root = next((p.parent for p in HERE.parents if p.name == '.claude'), HERE.parents[1])
    return list(routing_configs.load(root, 'dsirp', f'n{n}').testing())


def check_published(repo):
    """The model stored in the authors' repository must reproduce the cost stored next to it."""
    f = next((repo / 'training/solutions').rglob('*_solutions.json'))
    run, raw = json.loads(f.read_text())['pctsp'], json.loads((repo / 'instances' / (f.parent.name + '.json')).read_text())
    xy = np.vstack([[0, 0], np.column_stack([raw['x'], raw['y']])]).astype(float)
    hold = np.array(raw['holding_cost'], float)
    d = dict(name=raw['idx'], maximum=np.array(raw['max_inventory'], float), initial=np.array(raw['max_inventory'], float) - np.array(raw['mean_demand'], float),
             hold=hold, penalty=200 * hold, cap=round(raw['vehicle_capacity']), hist=np.array(raw['demand_hist'], float),
             dist=np.linalg.norm(xy[:, None] - xy[None], axis=2))
    inst = Instance(d, 'paper', [(np.array(raw['mean_demand'], float), np.array(raw['std_demand'], float))])
    stored = run[str(run['best_iteration'])]
    model = Model(inst)
    with torch.no_grad():
        model.w_hold.copy_(torch.tensor(np.array(stored['weights']['1'], float).ravel()))
        model.w_pen.copy_(torch.tensor(np.array(stored['weights']['2'], float).ravel()))
    demand = np.array(raw['demand_eval'], float)           # [customer, scenario, period]
    ours = sum(play(inst, model, demand[:, k], None, inst.hist, inst.initial, 50).sum() for k in range(demand.shape[1]))    # the stored cost is the sum over all 5 scenarios
    assert abs(ours - stored['objective']) < 0.1
    print(f'stored cost {stored["objective"]:.4f}, ours {ours:.4f}')
    print('cost of the untrained model on the 5 validation scenarios:', round(sum(play(inst, Model(inst), demand[:, k], None, inst.hist, inst.initial, 50).sum() for k in range(5)) / 5))
    cfg = dict(CFG)
    model, info = train(inst, 42, cfg)
    path = np.array(raw['demand_test'], float)[:, :10]
    ideal = min(inst.irp(inst.initial, path, 20000, s)[1] for s in (1, 2, 3))
    got = play(inst, model, path, None, inst.hist, inst.initial, 50)
    print(f'trained with the default settings: test cost {got.sum():.0f} (holding {got[0]:.0f}, shortage {got[1]:.0f}, tours {got[2]:.0f}); anticipative {ideal:.0f}: gap {100 * (got.sum() / ideal - 1):.1f}%')
    return ours, stored['objective']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--instance', type=int, required=True, help='0 to 29: ten bimodal, ten contextual, ten normal')
    ap.add_argument('--source', choices=['history', 'paper'], default='history')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--set', nargs='*', default=[], help='settings of the pipeline, NAME=VALUE')
    ap.add_argument('--max-hours', type=float, default=0, help='stop after this long and keep the best epoch')
    a = ap.parse_args()
    torch.set_num_threads(1)
    cfg = dict(CFG)
    for s in a.set:
        k, v = s.split('=')
        cfg[k] = type(cfg[k])(v)
    a.out.mkdir(parents=True, exist_ok=True)
    start, env = time.time(), environments(a.n)[a.instance]
    inst = Instance(env.d, a.source, true_parameters(a.n, a.instance) if a.source == 'paper' else None)
    model, info = train(inst, a.seed, cfg, lambda s: print(s, flush=True), a.max_hours)
    clock = time.time()
    row = test(inst, model, env, cfg, a.seed)
    torch.save(model.state_dict(), a.out / 'model.pt')
    keep = {k: row[k] for k in ('instance', 'family', 'cost', 'holding', 'shortage', 'travel', 'fill_rate')}
    (a.out / 'result.json').write_text(json.dumps(dict(keep, n=a.n, index=a.instance, source=a.source, seed=a.seed, config=cfg, train=info, days=row['days'],
                                                       test_seconds=round(time.time() - clock, 2), seconds=round(time.time() - start, 1)), default=float), encoding='utf-8')
    print(f'RESULT {inst.name} {a.source} seed {a.seed}: cost {row["cost"]:.1f}, {info["epochs"]} epochs, {time.time() - start:.0f} s', flush=True)


if __name__ == '__main__':
    main()
