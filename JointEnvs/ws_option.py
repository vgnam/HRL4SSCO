"""WS-Option and a recurrent WS-Option on the four joint problems.

WS-Option (IM/Agent.py, RPP/Agent.py) has two Q networks. The upper one values an option: how much
to spend today, from Monte Carlo returns. The lower one adds one element at a time by double
Q-learning. In the sleep stage the budget is split evenly and only the lower choice explores; in
the wake stage the upper network chooses the budget.

Kept from the source: the two levels and their targets, sleep then wake, epsilon .9 -> .1, discount
.99, learning rates 1e-3 and 1e-4, batch 32, target copy every 10 steps, a 3-round graph network.
Changed:
* The source splits the reward of a day among its elements by simulating the true environment.
  Here the split uses only public outcomes (problems.Problem.split).
* A null action is not needed: the target of the last element of a day is the first of the next one.
* Every episode is a new instance, and the best of several checkpoints is kept.

ws          acts on the last public observation, as in the source.
recurrent   a GRU per object also reads the mean of its group, so it can infer the hidden laws.
Neither buys reports: the source has no such decision.
*-average   the learned lower network with the even budget of the sleep stage.
"""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import aim_reserve as old
from .aim_learn import make, prepare, seeds, write
from .problems import RULES, TASKS, pace, rule_episode, start

GAMMA, DYNAMIC, OPTION = .99, 5, 8


def option_row(b, cash, days, cfg):
    """The option of the source (days left, budget left, budget today), and the pace it implies."""
    pace = b*days/max(cash, 1e-9)                           # 1 = even split of what is left
    return [b/cfg.budget*3, (cash-b)/cfg.budget*3, days/cfg.days*3, min(pace, 3), min(max(pace-2, 0), 6)/2, (pace-1)**2/(1+pace)**2*3,
            b/max(cash, 1e-9)*3, 3.*(b == 0)]


class Net(nn.Module):
    """Encodes a day, then values budgets (upper) and elements (lower)."""
    def __init__(self, inputs, groups, recurrent, width=64):
        super().__init__()
        self.groups, self.recurrent, self.width = groups, recurrent, width
        self.look = nn.Sequential(nn.Linear(inputs, width), nn.ReLU())
        self.day = nn.GRUCell(2*width, width) if recurrent else nn.Sequential(nn.Linear(2*width, width), nn.Tanh())
        self.first = nn.Linear(width+DYNAMIC, width)
        self.rounds = nn.ModuleList(nn.Linear(2*width, width) for _ in range(3))
        self.value = nn.Sequential(nn.Linear(3*width+DYNAMIC, width), nn.ReLU(), nn.Linear(width, 1))
        self.option = nn.Sequential(nn.Linear(2*width+OPTION, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))

    def remember(self, x, group, h):
        """x (episodes*n, inputs). group numbers are distinct across episodes."""
        z = self.look(x)
        total = z.new_zeros(int(group.max())+1, self.width).index_add(0, group, z)
        size = z.new_zeros(len(total)).index_add(0, group, z.new_ones(len(z))).clamp(min=1)
        z = torch.cat([z, (total/size[:, None])[group]], 1)
        return self.day(z, h) if self.recurrent else self.day(z)

    def upper(self, h, scale):
        """h (items, n, width), scale (items, OPTION): option_row."""
        return self.option(torch.cat([h.mean(1), h.amax(1), scale], 1))[:, 0]

    def lower(self, h, dyn, edges):
        """h (items, n, width), dyn (items, n, DYNAMIC), edges (2, m) over items*n rows."""
        items, n, _ = h.shape
        flat = torch.cat([h, dyn], 2).reshape(items*n, -1)
        first = z = torch.relu(self.first(flat))
        degree = z.new_zeros(items*n).index_add(0, edges[1], z.new_ones(edges.shape[1])).clamp(min=1)[:, None]
        for layer in self.rounds:
            z = torch.relu(layer(torch.cat([z.new_zeros(z.shape).index_add(0, edges[1], z[edges[0]])/degree, first], 1)))
        pool = z.reshape(items, n, -1).mean(1)
        q = self.value(torch.cat([z, first, pool.repeat_interleave(n, 0), dyn.reshape(items*n, -1)], 1))
        return q.reshape(items, n)


def join(edges, n):
    """Edge lists of several graphs as one graph."""
    return torch.cat([e+i*n for i, e in enumerate(edges)], 1)


class Episode:
    """What training needs: observations, spending, and one row per element."""
    def __init__(self, p):
        self.group, self.edges = torch.from_numpy(p.group.astype(np.int64)), torch.from_numpy(p.edges.astype(np.int64))
        self.x, self.scale, self.rewards, self.rows = [], [], [], []


class WS:
    def __init__(self, task, recurrent, seed):
        torch.manual_seed(seed)
        self.task, self.cfg = task, TASKS[task]
        self.rng = np.random.default_rng([seed, 31])
        p = start(task, 0)
        self.net = Net(p.observe().shape[1], self.cfg.groups, recurrent)
        self.target = deepcopy(self.net).requires_grad_(False)
        upper = list(self.net.option.parameters())
        ids = {id(q) for q in upper}
        self.opt = torch.optim.Adam([dict(params=[q for q in self.net.parameters() if id(q) not in ids], lr=5e-4),
                                     dict(params=upper, lr=1e-3)])
        self.memory, self.steps = deque(maxlen=20000//self.cfg.days), 0      # 20000 days, as in the source
        self.eps, self.scale = [.9, .9], None

    def scales(self, options, cash, days):
        return torch.tensor([option_row(b, cash, days, self.cfg) for b in options], dtype=torch.float32)

    @torch.no_grad()
    def play(self, seed, stage="test", keep=False):
        p, n = start(self.task, seed), self.cfg.n
        out, h, total, spent = Episode(p), torch.zeros(n, self.net.width), 0., []
        while p.env.days_left:
            x, cash, days = p.observe(), float(p.env.remaining), p.env.days_left
            h = self.net.remember(torch.from_numpy(x), out.group, h)
            most = int(cash+1e-9)
            if days == 1 and p.spend_all:
                b = most
            elif stage in ("sleep", "average"):
                b = pace("average", self.cfg, p.env.day, cash)
            elif stage == "wake" and self.rng.random() < self.eps[0]:
                b = int(self.rng.integers(most+1))
            else:
                b = int(self.net.upper(h[None].expand(most+1, -1, -1), self.scales(range(most+1), cash, days)).argmax())
            left, picks, rows = float(b), [], []
            while left >= .5:
                cost = p.costs(picks)
                ok = cost <= left+1e-9
                if not ok.any():
                    break
                dyn = p.partial(picks, left)
                if stage in ("sleep", "wake") and self.rng.random() < self.eps[1]:
                    v = int(self.rng.choice(np.flatnonzero(ok)))
                else:
                    q = self.net.lower(h[None], torch.from_numpy(dyn)[None], out.edges)[0].numpy()
                    v = int(np.where(ok, q, -np.inf).argmax())
                rows.append([p.env.day, dyn, ok, v])
                left -= cost[v]
                picks.append(v)
            _, reward, parts = p.step(picks)
            spent.append(cash-float(p.env.remaining))
            total += reward
            if keep:
                out.x.append(torch.from_numpy(x))
                out.scale.append(option_row(b, cash, days, self.cfg))
                out.rewards.append(reward)
                # The part no element earned goes to the last element of the day.
                rest = reward-float(np.sum(parts))
                out.rows += [[*r, float(g)] for r, g in zip(rows, parts)]
                if rows:
                    out.rows[-1][4] += rest
                elif out.rows:
                    out.rows[-1][4] += rest*GAMMA**(p.env.day-1-out.rows[-1][0])
        return total, spent, out

    def add(self, episode):
        self.memory.append(episode)

    def learn(self, episodes=4, batch=32):
        if self.scale is None:
            self.scale = float(np.mean([np.abs(e.rewards).sum() for e in self.memory]))/10
        pick = [self.memory[i] for i in self.rng.choice(len(self.memory), episodes, replace=False)]
        n, days = self.cfg.n, self.cfg.days
        group = torch.cat([e.group+i*self.cfg.groups for i, e in enumerate(pick)])
        x = [torch.cat([e.x[t] for e in pick]) for t in range(days)]

        def unroll(net):
            h, out = torch.zeros(episodes*n, net.width), []
            for t in range(days):
                h = net.remember(x[t], group, h)
                out.append(h.reshape(episodes, n, -1))
            return torch.stack(out, 1)                                       # episode, day, n, width
        h = unroll(self.net)
        gain = np.zeros((episodes, days))
        for i, e in enumerate(pick):
            after = 0.
            for t in reversed(range(days)):
                gain[i, t] = after = e.rewards[t]+GAMMA*after
        scale = torch.tensor(np.array([e.scale for e in pick]), dtype=torch.float32)
        upper = self.net.upper(h.reshape(episodes*days, n, -1), scale.reshape(-1, OPTION))
        loss = (upper-torch.tensor(gain/self.scale, dtype=torch.float32).reshape(-1)).square().mean()
        every = [(i, j) for i, e in enumerate(pick) for j in range(len(e.rows))]
        if every:
            some = [every[k] for k in self.rng.choice(len(every), min(batch, len(every)), replace=False)]
            get = lambda i, j, c: pick[i].rows[j][c]
            q = self.net.lower(torch.stack([h[i, get(i, j, 0)] for i, j in some]),
                               torch.from_numpy(np.array([get(i, j, 1) for i, j in some])), join([pick[i].edges for i, _ in some], n))
            goal = np.array([get(i, j, 4) for i, j in some])/self.scale
            q = q[torch.arange(len(some)), torch.tensor([get(i, j, 3) for i, j in some])]
            more = [k for k, (i, j) in enumerate(some) if j+1 < len(pick[i].rows)]
            if more:
                nxt = [(some[k][0], some[k][1]+1) for k in more]
                with torch.no_grad():
                    ht = unroll(self.target)
                    dyn = torch.from_numpy(np.array([get(i, j, 1) for i, j in nxt]))
                    ok = torch.from_numpy(np.array([get(i, j, 2) for i, j in nxt]))
                    edges = join([pick[i].edges for i, _ in nxt], n)
                    best = self.net.lower(torch.stack([h[i, get(i, j, 0)] for i, j in nxt]).detach(), dyn, edges).masked_fill(~ok, -1e9).argmax(1)
                    far = self.target.lower(torch.stack([ht[i, get(i, j, 0)] for i, j in nxt]), dyn, edges)[torch.arange(len(nxt)), best].numpy()
                gap = np.array([get(i, j+1, 0)-get(i, j, 0) for i, j in (some[k] for k in more)])
                goal[more] += GAMMA**gap*far
            loss = loss+(q-torch.tensor(goal, dtype=torch.float32)).square().mean()
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 5.)
        self.opt.step()
        self.steps += 1
        if self.steps % 10 == 0:
            self.target.load_state_dict(self.net.state_dict())


def train(task, recurrent, seed, episodes=1000, checks=5, trials=40, updates=6, log=None):
    """Half sleep, half wake. Checkpoints of the wake stage are compared on `trials` more training instances."""
    agent, ids = WS(task, recurrent, seed), seeds(seed, "train", episodes+trials)
    best, state, trace = -np.inf, None, []
    for i, s in enumerate(ids[:episodes]):
        stage = "sleep" if i < episodes//2 else "wake"
        agent.add(agent.play(s, stage, keep=True)[2])
        if i >= 8:
            for _ in range(updates):
                agent.learn()
            agent.eps[1] = max(.1, agent.eps[1]*.99)
            if stage == "wake":
                agent.eps[0] = max(.1, agent.eps[0]*.99)
        if i >= episodes//2 and (i+1) % (episodes//2//checks) == 0:
            score = float(np.mean([agent.play(t)[0] for t in ids[episodes:]]))
            trace.append(round(score, 2))
            if log:
                log(i+1, score)
            if score > best:
                best, state = score, deepcopy(agent.net.state_dict())
    agent.net.load_state_dict(state)
    return agent, trace


def references(task, seed):
    if task.startswith("aim"):
        cfg = make(task[-1])
        return {f"{r}-{n}": old.baseline(cfg, seed, r, n)[0] for r, n in old.BASELINES}
    return {f"{r}-{k}": rule_episode(task, seed, r, k)[0] for r in ("normal", "average", "static") for k in RULES[task.split("-")[0]]}


def run_seed(job):
    meta, seed, folder = job
    torch.set_num_threads(1)
    folder = Path(folder)
    prepare(folder, meta)
    path = folder/f"{meta['method']}.pt"
    if not path.exists():
        agent, trace = train(meta["task"], meta["method"] == "recurrent", seed, meta["episodes"], updates=meta["updates"])
        torch.save(agent.net.state_dict(), path)
        (folder/"fit.json").write_text(json.dumps(trace), encoding="utf8")
    if not (folder/"test.csv").exists():
        agent = WS(meta["task"], meta["method"] == "recurrent", 0)
        agent.net.load_state_dict(torch.load(path, weights_only=True))
        rows = []
        for i, s in enumerate(seeds(meta["test_seed"], meta["split"], meta["tests"])):
            for name, stage in ((meta["method"], "test"), (meta["method"]+"-average", "average")):
                total, spent, _ = agent.play(s, stage)
                rows.append(dict(episode=i, method=name, reward=total, monitors=0, spent=" ".join(f"{b:g}" for b in spent)))
        write(folder/"test.csv", rows)
    return folder


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    p.add_argument("--methods", nargs="+", choices=("ws", "recurrent"), default=["ws", "recurrent"])
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104, 105])
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--updates", type=int, default=6, help="gradient steps after every episode")
    p.add_argument("--tests", type=int, default=200)
    p.add_argument("--test-seed", type=int, default=20261226)
    p.add_argument("--split", choices=("test", "dev"), default="test")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("results/ws_option"))
    a = p.parse_args(argv)
    jobs = [(dict(task=t, method=m, episodes=a.episodes, updates=a.updates, tests=a.tests, test_seed=a.test_seed, split=a.split), s,
             str(a.out/t/m/f"s{s}")) for t in a.tasks for m in a.methods for s in a.seeds]
    with ProcessPoolExecutor(a.workers) as pool:
        for f in [pool.submit(run_seed, j) for j in jobs]:
            print("finished", f.result(), flush=True)


if __name__ == "__main__":
    main()
