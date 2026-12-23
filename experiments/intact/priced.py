#!/usr/bin/env python
"""INTACT-RL with a routing solver as its last step (DSIRP): the network prices the customers, the solver picks them.

    python priced.py --config n20 --seed 42 --out <folder> [--set NAME=VALUE ...]      (cwd: anywhere)

rl.py draws a set size, an effect target and then the customers one after the other.  Here
  price     theta_i = P1_i - H_i + D a_i,   a_i ~ N(mu_i(s), sd)
            P1 expected shortage cost avoided this period (from the past demands), H holding cost added, D the instance's
            unit of travel (tour through all customers / number of customers).  mu starts at 0: the unlearned rule
  decision  CPCTSP: the set and tour with the largest sum of prices - tour length that the vehicle can carry
            (mlco/solvers.py, the decision layer of ML-CO)
  credit    every customer gets its own reward: its holding and shortage cost and what the tour would save without it
            (CREDIT=total: the cost of the whole period for everybody)
  update    PPO on the a_i with one advantage per customer; critic V_i(s) with GAE
  test      a = mu(s), last model
No optimal plan, no scenario and no simulated continuation is used while learning; the reward is what the environment charged.
Episodes, instances and test periods are those of rl.py (flat_dqn/routing_configs.py).
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'flat_dqn'), str(HERE.parent / 'mlco')]
import core  # noqa: E402
import rl  # noqa: E402
import solvers as S  # noqa: E402
from numba import njit  # noqa: E402
from routing import knn_edges  # noqa: E402

CFG = dict(BATCH=16, EPOCHS=10, MINIBATCH=32, CLIP=0.2, GAMMA=1.0, LAM=0.95, LR=1e-3, LR_CRITIC=1e-3, LR_SD=1e-2, SD=0.5, KL=0.02,
           CRITIC_FIRST=20, HIDDEN=64, CREDIT='own', KICKS=5, TEST_KICKS=200, VALS=4, VAL_N=60)


@njit(cache=False)
def quick_tour(ids, dist, kicks, seed):
    """A good tour through ids (numbered from 1): length and stops."""
    k = len(ids)
    p = np.zeros(k + 3, np.int64)
    for a in range(k):
        d, at = S.place(p, a, ids[a], dist)
        S.put(p, a, ids[a], at)
    best, keep = 1e18, p.copy()
    for r in range(kicks + 1):
        if r:
            p[:] = keep
            if k < 8:
                break
            a, b, c = np.sort(np.array([1 + int(S.rnd(seed) * k) for _ in range(3)]))
            old = p.copy()
            m = a
            for j in range(b, c):
                p[m] = old[j]
                m += 1
            for j in range(a, b):
                p[m] = old[j]
                m += 1
        S.two_opt(p, k, dist)
        length = 0.0
        for j in range(k + 1):
            length += dist[p[j], p[j + 1]]
        if length < best - 1e-9:
            best = length
            keep[:] = p
    return best, keep[1:k + 1]


class Place:
    """What is fixed for an instance: tours, unit of travel, neighbour graph."""

    def __init__(self, d):
        self.dist, self.n = np.ascontiguousarray(d['dist'], float), len(d['maximum'])
        self.table = S.tour_table(self.dist) if self.n <= 20 else np.zeros(1, np.float32)
        self.cache = {}
        everyone = np.arange(self.n)
        self.unit = self.tour(everyone)[0] / self.n
        src, dst = (torch.as_tensor(e, dtype=torch.long) for e in knn_edges(self.dist[1:, 1:]))
        ones = torch.ones(len(dst))
        self.edges = (src, dst, torch.zeros(self.n).index_add_(0, dst, ones).clamp_(min=1).unsqueeze(1),
                      torch.zeros(self.n).index_add_(0, src, ones).clamp_(min=1).unsqueeze(1))
        # detour of a customer from its two nearest places (other customers or the depot)
        near = np.sort(self.dist[1:] + np.eye(self.n + 1)[1:] * 1e18, axis=1)[:, :2]
        self.detour = near.sum(1)

    def tour(self, ids):
        """Length of the tour through ids and what it gets shorter without each of them."""
        ids = np.asarray(ids, np.int64)
        if not len(ids):
            return 0.0, np.zeros(0)
        key = ids.tobytes()
        if key not in self.cache:
            if len(self.table) > 1:                        # exact
                mask = int(sum(1 << int(i) for i in ids))
                length = float(self.table[mask])
                save = np.array([length - float(self.table[mask ^ (1 << int(i))]) for i in ids])
            else:
                length, stops = quick_tour(ids + 1, self.dist, 10, np.array([1 + int(ids.sum())], np.uint64))
                full = np.concatenate([[0], stops, [0]])
                gain = self.dist[full[:-2], full[1:-1]] + self.dist[full[1:-1], full[2:]] - self.dist[full[:-2], full[2:]]
                save = np.empty(len(ids))
                save[np.searchsorted(ids, stops - 1)] = gain
            self.cache[key] = length, save
        return self.cache[key]


class Actor(nn.Module):
    def __init__(self, n_feat, n_glob, hidden, sd):
        super().__init__()
        self.enc = core.Encoder(n_feat, n_glob, hidden)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.log_sd = nn.Parameter(torch.tensor(math.log(sd)))
        with torch.no_grad():
            self.head[2].weight.mul_(0.01)
            self.head[2].bias.zero_()

    def mu(self, h, hg):
        return self.head(torch.cat([h, hg], dim=1)).squeeze(1)


class Critic(nn.Module):
    def __init__(self, n_feat, n_glob, hidden):
        super().__init__()
        self.enc = core.Encoder(n_feat, n_glob, hidden)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.register_buffer('mean', torch.zeros(1))
        self.register_buffer('std', torch.ones(1))

    def value(self, h, hg):
        return self.head(torch.cat([h, hg], dim=1)).squeeze(1)


class Agent:
    FEAT_MORE, GLOB = 5, 3

    def __init__(self, n_feat, cfg):
        self.cfg, self.places = cfg, {}
        self.actor = Actor(n_feat + self.FEAT_MORE, self.GLOB, cfg['HIDDEN'], cfg['SD'])
        self.critic = Critic(n_feat + self.FEAT_MORE, self.GLOB, cfg['HIDDEN'])

    def place(self, d):
        if d['name'] not in self.places:
            self.places[d['name']] = Place(d)
        return self.places[d['name']]

    def look(self, env):
        """Unlearned price of every customer and what the networks see."""
        d, pl, dec = env.d, self.place(env.d), env.observe()
        short1 = np.maximum(env.hist - env.inv[:, None], 0.0).mean(1) * d['penalty']
        short2 = np.maximum(env.hist[:, :-1] + env.hist[:, 1:] - env.inv[:, None], 0.0).mean(1) * d['penalty']
        load = d['maximum'] - env.inv
        price = short1 - load * d['hold']
        more = np.column_stack([price, short1, short2, load * d['hold'], pl.detour]) / pl.unit
        x = np.concatenate([dec.x, np.sign(more) * np.log1p(np.abs(more))], axis=1)
        glob = [dec.time, dec.limit / env.n, load.sum() / d['cap']]
        return price, (torch.as_tensor(x, dtype=torch.float32), pl.edges, torch.tensor(glob, dtype=torch.float32))

    @torch.no_grad()
    def decide(self, env, rng=None):
        price, t = self.look(env)
        pl = self.place(env.d)
        h, hg = self.actor.enc(*t)
        a = self.actor.mu(h, hg.expand(len(h), -1))
        item, kicks, seed = None, self.cfg['TEST_KICKS'], 1 + env.t
        if rng is not None:
            sd = self.actor.log_sd.exp()
            mu, a = a, a + sd * torch.as_tensor(rng.standard_normal(len(a)), dtype=torch.float32)
            h, hg = self.critic.enc(*t)
            v = self.critic.value(h, hg.expand(len(h), -1)) * self.critic.std + self.critic.mean
            item = dict(t=t, a=a, lp=-0.5 * ((a - mu) / sd) ** 2 - torch.log(sd), v=v.numpy().astype(float))
            kicks, seed = self.cfg['KICKS'], int(rng.integers(1, 1 << 62))
        theta = price + pl.unit * a.numpy().astype(float)
        load = (env.d['maximum'] - env.inv).astype(float)
        go = S.cpctsp_batch(theta[None], load[None], float(env.d['cap']), pl.dist, pl.table, kicks, np.array([seed], np.uint64))[0]
        return go, item

    def play(self, env, rng=None):
        """One episode: what the update needs (only with rng), and the cost."""
        pl, items, total = self.place(env.d), [], 0.0
        if rng is not None:                                # training: a fast tour instead of the test's router
            env.tour = lambda nodes: (pl.tour(np.sort(np.fromiter(nodes, np.int64)) - 1 if nodes else [])[0], [])
        for t in range(env.horizon):
            go, item = self.decide(env, rng)
            ids = np.flatnonzero(go)
            after = env.inv + (env.d['maximum'] - env.inv) * go - env.real[:, t]
            day = env.step(go)
            total += day['cost']
            if rng is not None:
                if self.cfg['CREDIT'] == 'own':
                    cost = np.maximum(after, 0) * env.d['hold'] + np.maximum(-after, 0) * env.d['penalty']
                    cost[ids] += pl.tour(ids)[1]
                else:
                    cost = np.full(env.n, day['cost'])
                items.append(dict(item, r=-cost / pl.unit))
        return items, total


def advantages(items, cfg):
    gae, nxt = 0.0, 0.0
    for s in reversed(items):
        gae = s['r'] + cfg['GAMMA'] * nxt - s['v'] + cfg['GAMMA'] * cfg['LAM'] * gae
        nxt = s['v']
        s['adv'], s['ret'] = gae, gae + s['v']


def togo(items):
    ret = np.cumsum([s['r'] for s in items[::-1]], axis=0)[::-1]
    for s, r in zip(items, ret):
        s['ret'] = r


def fit(agent, task, seed, episodes, say=print):
    cfg, start = agent.cfg, time.perf_counter()
    rng = np.random.default_rng([seed, 5])
    envs, noise = task.training(rng, episodes), np.random.default_rng([seed, 6])
    actor, critic = agent.actor, agent.critic
    opt_a = torch.optim.Adam([dict(params=[p for k, p in actor.named_parameters() if k != 'log_sd'], lr=cfg['LR']), dict(params=[actor.log_sd], lr=cfg['LR_SD'])])
    opt_c = torch.optim.Adam(critic.parameters(), lr=cfg['LR_CRITIC'])

    def batches(items):
        order = noise.permutation(len(items))
        for lo in range(0, len(items), cfg['MINIBATCH']):
            yield [items[i] for i in order[lo:lo + cfg['MINIBATCH']]]

    def critic_step(g, mb):
        target = (torch.as_tensor(np.concatenate([s['ret'] for s in mb]), dtype=torch.float32) - critic.mean) / critic.std
        h, hg = rl.encode(critic.enc, g)
        loss = nn.functional.smooth_l1_loss(critic.value(h, hg[g.owner]), target)
        opt_c.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        opt_c.step()

    def validate():
        """Training periods drawn with a seed of their own; logged, not used."""
        return float(np.mean([agent.play(env)[1] for env in task.training(np.random.default_rng(600000), cfg['VAL_N'])]))

    updates, curve = max(1, round(episodes / cfg['BATCH'])), []
    at = {round(updates * (i + 1) / cfg['VALS']) for i in range(cfg['VALS'])} if cfg['VALS'] else set()
    if cfg['VALS']:
        curve.append(dict(update=0, val=validate()))
        say(f'start: validation cost {curve[0]["val"]:.0f}')
    for u in range(1, updates + 1):
        frac = max(1.0 - (u - 1) / updates, 0.1)
        for group, first in zip([*opt_a.param_groups, *opt_c.param_groups], (cfg['LR'], cfg['LR_SD'], cfg['LR_CRITIC'])):
            group['lr'] = first * frac
        runs, costs = [], []
        for _ in range(cfg['BATCH']):
            env = next(envs, None)
            if env is None:
                break
            items, cost = agent.play(env, noise)
            runs.append(items)
            costs.append(cost)
        if not runs:
            break
        items = [s for r in runs for s in r]
        if u == 1:
            for r in runs:
                togo(r)
            ret = np.concatenate([s['ret'] for s in items])
            critic.mean.fill_(float(ret.mean()))
            critic.std.fill_(float(ret.std()) + 1e-6)
            for _ in range(cfg['CRITIC_FIRST']):
                for mb in batches(items):
                    critic_step(rl.Graphs([s['t'] for s in mb]), mb)
            with torch.no_grad():
                for s in items:
                    h, hg = critic.enc(*s['t'])
                    s['v'] = (critic.value(h, hg.expand(len(h), -1)) * critic.std + critic.mean).numpy().astype(float)
        for r in runs:
            advantages(r, cfg)
        adv, ret, v = (np.concatenate([s[k] for s in items]) for k in ('adv', 'ret', 'v'))
        mean, std, stop, steps = adv.mean(), adv.std() + 1e-8, False, 0
        for _ in range(cfg['EPOCHS']):
            kls = []
            for mb in batches(items):
                g = rl.Graphs([s['t'] for s in mb])
                critic_step(g, mb)
                if stop:
                    continue
                steps += 1
                a, old = torch.cat([s['a'] for s in mb]), torch.cat([s['lp'] for s in mb])
                w = torch.as_tensor((np.concatenate([s['adv'] for s in mb]) - mean) / std, dtype=torch.float32).clamp(-5, 5)
                h, hg = rl.encode(actor.enc, g)
                new = -0.5 * ((a - actor.mu(h, hg[g.owner])) / actor.log_sd.exp()) ** 2 - actor.log_sd
                loss = rl.clipped(new, old, w, cfg['CLIP']).mean()
                opt_a.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                opt_a.step()
                diff = (new - old).detach().clamp(-10, 10)
                kls.append(float((diff.exp() - 1 - diff).mean()))
            stop = stop or float(np.mean(kls)) > cfg['KL']
        row = dict(update=u, episodes=min(u * cfg['BATCH'], episodes), train=float(np.mean(costs)), sd=float(actor.log_sd.exp().detach()), steps=steps,
                   explained=float(1 - np.var(ret - v) / np.var(ret)), seconds=time.perf_counter() - start)
        if u in at:
            row['val'] = validate()
        if u in at or u % max(1, updates // 12) == 0:
            say(f'[{row["seconds"]:5.0f}s] {row["episodes"]} episodes: train {row["train"]:.0f} sd {row["sd"]:.2f} steps {steps} explained {row["explained"]:.2f}'
                + (f' | validation cost {row["val"]:.0f}' if 'val' in row else ''))
        curve.append(row)
    return dict(curve=curve, seconds=time.perf_counter() - start)


def test(agent, task):
    rows = []
    for env in task.testing():
        days = []
        for _ in range(env.horizon):
            days.append(env.step(agent.decide(env)[0]))
        r = env.report(days)
        rows.append({k: r[k] for k in ('instance', 'family', 'cost', 'holding', 'shortage', 'travel', 'demand', 'lost', 'fill_rate')}
                    | dict(visits=sum(len(x['route']) for x in days)))
    return rows


def main():
    import routing_configs
    from run import find_root
    from tasks import seed_all
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default='n20', choices=['n20', 'n50', 'n100'])
    ap.add_argument('--root', default='')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--episodes', type=int, default=2000)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--no-test', action='store_true', help='validation only, for choosing settings')
    ap.add_argument('--set', nargs='*', default=[], metavar='NAME=VALUE')
    a = ap.parse_args()
    cfg = dict(CFG)
    for s in a.set:
        k, v = s.split('=')
        cfg[k] = type(cfg[k])(v)
    torch.set_num_threads(1)
    seed_all(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    log = open(a.out / 'log.txt', 'w', encoding='utf-8')

    def say(line):
        print(line, flush=True)
        print(line, file=log, flush=True)

    task = routing_configs.load(find_root('dsirp', a.root), 'dsirp', a.config)
    agent = Agent(task.FEATURES, cfg)
    say(f'INTACT-RL with solver, dsirp {a.config}, seed {a.seed}, {a.episodes} episodes, {a.set}')
    info = fit(agent, task, a.seed, a.episodes, say)
    torch.save(dict(actor=agent.actor.state_dict(), critic=agent.critic.state_dict()), a.out / 'model.pt')
    out = dict(problem='dsirp', config=a.config, seed=a.seed, episodes=a.episodes, settings=cfg, train=info, method='INTACT-RL + solver')
    if not a.no_test:
        t0, rows = time.perf_counter(), test(agent, task)
        with open(a.out / 'episodes.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        out.update(score=float(np.mean([r['cost'] for r in rows])), n_test=len(rows), test_seconds=time.perf_counter() - t0)
        say(f'RESULT {out["score"]:.1f} on {len(rows)} instances, {info["seconds"]:.0f} s of training')
    (a.out / 'result.json').write_text(json.dumps(out, indent=1, default=float), encoding='utf-8')


if __name__ == '__main__':
    main()
