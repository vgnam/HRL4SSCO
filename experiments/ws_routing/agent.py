"""Wake-sleep option learning with variable graphs and native per-wave feasibility."""
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.nn.functional import mse_loss

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/ws_source/DSR"))
from Network import ActionNetwork, OptionNetwork


@dataclass
class State:
    x: np.ndarray
    adj: np.ndarray
    allowed: np.ndarray  # if no node is allowed, choose null


class Decision:
    """An option counts optional visits. Mandatory requests are already selected."""
    def __init__(self, features, distances, time_left, must=None, loads=None, cap=None):
        n = len(features)
        self.n, self.time = n, time_left
        self.selected = np.zeros(n, bool) if must is None else must.copy()
        self.loads, self.cap = loads, cap
        if loads is not None:
            self.limit = int((np.cumsum(np.sort(loads)) <= cap + 1e-9).sum())
        else:
            self.limit = int((~self.selected).sum())
        self.x = np.column_stack((features, np.full(n, time_left), self.selected)).astype('f')
        weights = np.exp(-distances / max(1., float(distances.mean()))).astype('f')
        self.adj = weights / weights.sum(axis=1, keepdims=True)

    def options(self):
        a = np.arange(self.limit + 1, dtype='f')
        return np.stack([np.full_like(a, self.time), np.full_like(a, self.limit / self.n),
                         a / self.n], axis=1)

    def state(self, left):
        available = ~self.selected if left else np.zeros(self.n, bool)
        if left and self.loads is not None:
            # A choice must leave room for the lightest possible completion.
            remaining = self.cap - self.loads[self.selected].sum()
            for u in np.flatnonzero(available):
                other = ~self.selected
                other[u] = False
                light = np.sort(self.loads[other])[:left - 1].sum()
                available[u] = self.loads[u] + light <= remaining + 1e-9
        assert bool(available.any()) == bool(left)
        self.x[:, -1] = self.selected
        return State(self.x.copy(), self.adj, available)


def pack(states):
    """Pad only within a minibatch. The padded rows never enter graph pooling."""
    b, n = len(states), max(len(s.x) for s in states)
    x = np.zeros((b, n, states[0].x.shape[1]), 'f')
    adj = np.zeros((b, n, n), 'f')
    valid = np.zeros((b, n, 1), 'f')
    mask = np.ones((b, n + 1), bool)
    for i, s in enumerate(states):
        m = len(s.x)
        x[i, :m], adj[i, :m, :m] = s.x, s.adj
        valid[i, :m] = 1
        mask[i, :m] = ~s.allowed
        mask[i, n] = s.allowed.any()
    return tuple(map(torch.from_numpy, (x, adj, valid, mask)))


def pooled(net, batch):
    x, adj, valid, _ = batch
    h = net.enc(x, adj)
    return h, (h * valid).sum(1) / valid.sum(1)


def low_values(net, batch):
    h, g = pooled(net, batch)
    nodes = net.node(torch.cat([h, g[:, None].expand_as(h)], -1)).squeeze(-1)
    return torch.cat([nodes, net.null(g)], dim=1).masked_fill(batch[3], -1e9)


def high_values(net, batch, options):
    _, g = pooled(net, batch)
    o = net.opt(torch.from_numpy(options)).relu()
    return net.head(torch.cat([g.expand_as(o), o], dim=-1)).flatten()


class WS:
    def __init__(self, features, seed):
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.high, self.low = OptionNetwork(features), ActionNetwork(features)
        self.target = deepcopy(self.low).requires_grad_(False)
        self.opt_high = torch.optim.Adam(self.high.parameters(), lr=1e-3)
        self.opt_low = torch.optim.Adam(self.low.parameters(), lr=1e-4)
        self.mc, self.td = deque(maxlen=20000), deque(maxlen=20000)
        self.gamma, self.steps = 0.99, 0
        self.eps_high = self.eps_low = 0.9

    @torch.no_grad()
    def choose(self, dec, phase):
        options = dec.options()
        if not dec.limit:
            k = 0
        elif phase == "sleep":
            k = (dec.limit + 1) // 2
        elif phase == "wake" and self.rng.random() < self.eps_high:
            k = self.rng.randrange(dec.limit + 1)
        else:
            k = int(high_values(self.high, pack([dec.state(0)]), options).argmax())
        seq = []
        for left in range(k, 0, -1):
            s = dec.state(left)
            if phase != "test" and self.rng.random() < self.eps_low:
                u = self.rng.choice(np.flatnonzero(s.allowed).tolist())
            elif s.allowed.sum() == 1:
                u = int(s.allowed.argmax())
            else:
                q = self.low(torch.from_numpy(s.x)[None], torch.from_numpy(s.adj))
                u = int(q[0, :-1].masked_fill(torch.from_numpy(~s.allowed), -1e9).argmax())
            assert s.allowed[u]
            seq.append((s, u))
            dec.selected[u] = True
        seq.append((dec.state(0), -1))
        return seq, options[k]

    def run(self, env, phase):
        trajectory, days = [], []
        for _ in range(env.horizon):
            dec = env.observe()
            seq, option = self.choose(dec, phase)
            row = env.step(dec.selected)
            row.update(k=len(seq)-1, feasible_k=dec.limit)
            days.append(row)
            trajectory.append((seq, option, -row["cost"] / env.scale))
        result = env.report(days)
        if phase == "test":
            return result
        gain, gains = 0., []
        for _, _, reward in reversed(trajectory):
            gain = reward + self.gamma * gain
            gains.append(gain)
        losses = []
        for t, (seq, option, reward) in enumerate(trajectory):
            self.mc.append((seq[0][0], option, gains.pop()))
            for (s, u), (ns, _) in zip(seq, seq[1:]):
                self.td.append((s, u, 0., ns, 1.))
            done = t + 1 == len(trajectory)
            nxt = seq[-1][0] if done else trajectory[t+1][0][0][0]
            self.td.append((seq[-1][0], -1, reward, nxt, 0. if done else self.gamma))
            losses.append(self.learn())
        if phase == "wake":
            self.eps_high = max(.1, self.eps_high * .98)
        return [result["cost"], *np.mean(losses, axis=0),
                np.mean([d["k"] for d in days])]

    def sample(self, memory):
        return zip(*self.rng.sample(memory, min(32, len(memory))))

    def learn(self):
        s, opt, gain = self.sample(self.mc)
        hi = mse_loss(high_values(self.high, pack(s), np.stack(opt)), torch.Tensor(gain))
        self.opt_high.zero_grad()
        hi.backward()
        self.opt_high.step()
        s, u, r, ns, disc = self.sample(self.td)
        q = low_values(self.low, pack(s))[torch.arange(len(u)), torch.tensor(u)]
        with torch.no_grad():
            batch = pack(ns)
            a = low_values(self.low, batch).argmax(dim=1, keepdim=True)
            qnext = low_values(self.target, batch).gather(1, a).flatten()
            target = torch.Tensor(r) + torch.Tensor(disc) * qnext
        lo = mse_loss(q, target)
        self.opt_low.zero_grad()
        lo.backward()
        self.opt_low.step()
        self.steps += 1
        if self.steps % 10 == 0:
            self.target.load_state_dict(self.low.state_dict())
        self.eps_low = max(.1, self.eps_low * .98)
        return hi.item(), lo.item()
