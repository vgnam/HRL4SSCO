"""Flat DQN baseline for sequential stochastic combinatorial optimisation.

What "flat" means here, following the baseline of LMTA (Wang et al., arXiv 2605.17058,
Appendix E): "a non-hierarchical RL baseline using a single GNN-based Q-network to select
one node per primitive step", "standard deep Q-learning with illegal-action masking", no
subgoals and no separate budget decision.

LMTA does not say how its flat DQN closes a day, which features it reads, or which
hyper-parameters it uses.  Choices made here, all of them replaceable from the command line:
  * a day is closed by a null action (as in S2V-DQN style micro-steps); the budget split
    over the days is therefore part of the same flat decision;
  * discount 1 inside a day and gamma between days;
  * exploration picks the null action with a probability the task supplies, so that a
    random policy spreads the budget over the days instead of spending it all on day one;
  * gamma, batch size and learning rate are those of WS-option's Table 6 (0.99, 32, 1e-3);
    replay size 10,000, target update every 100 gradient steps and epsilon 0.90 -> 0.05
    (exponential) are the values LMTA lists for its own low-level DQN.

The code is task-agnostic: a task is anything with the small interface of tasks.Task.

Device: updates run on `device`.  Actions are always computed on the CPU (one small graph per call is
faster there); with a GPU the CPU copy of the network is refreshed after every update.  With
device='cpu' nothing is copied and the arithmetic is exactly that of the CPU-only version.
"""
from collections import deque
from dataclasses import dataclass
import random

import numpy as np
import torch
from scipy.sparse import csr_matrix
from torch import nn

NULL = -1


@dataclass
class Obs:
    x: np.ndarray        # (n, F) node features
    adj: tuple           # graphs as (index (2, nnz), weight (nnz,)) pairs from to_sparse(); shared, never copied
    glob: np.ndarray     # (G,) global features
    valid: np.ndarray    # (n,) bool, nodes that may be added to today's set now
    can_stop: bool       # may the day be closed now
    stop_prob: float     # probability of the null action when exploring


def to_sparse(matrix):
    """A row-normalised (n, n) aggregation matrix as (index, weight) arrays."""
    rows, cols = np.nonzero(matrix)
    return np.stack([rows, cols]).astype(np.int64), matrix[rows, cols].astype(np.float32)


class Spread(torch.autograd.Function):
    """A @ h on the CPU for a fixed sparse A.  Same numbers as torch.sparse.mm, several times faster."""

    @staticmethod
    def forward(ctx, h, a, at):
        ctx.at = at
        return torch.from_numpy(a @ h.numpy())

    @staticmethod
    def backward(ctx, grad):
        return torch.from_numpy(ctx.at @ grad.numpy()), None, None


class Mix:
    """A sparse aggregation matrix: scipy on the CPU, a torch sparse tensor on a GPU."""

    def __init__(self, index, weight, size):
        self.index, self.weight, self.shape, self.coo = index, weight, (size, size), None
        self.a = self.at = None

    def to(self, dev):
        if torch.device(dev).type != 'cpu':
            self.coo = torch.sparse_coo_tensor(torch.from_numpy(self.index), torch.from_numpy(self.weight), self.shape).to(dev)
        return self

    def __call__(self, h):
        if h.device.type != 'cpu':
            return torch.sparse.mm(self.coo, h)
        if self.a is None:
            self.a = csr_matrix((self.weight, (self.index[0], self.index[1])), self.shape)
        if not (torch.is_grad_enabled() and h.requires_grad):
            return torch.from_numpy(self.a @ h.detach().numpy())
        if self.at is None:
            self.at = self.a.T.tocsr()
        return Spread.apply(h, self.a, self.at)


class QNet(nn.Module):
    """Message passing over the task's graph; one Q-value per node plus one for the null action."""

    def __init__(self, n_feat, n_glob, n_adj, hidden=64, rounds=2):
        super().__init__()
        self.inp = nn.Linear(n_feat, hidden)
        self.mp = nn.ModuleList([nn.Linear((1 + n_adj) * hidden, hidden) for _ in range(rounds)])
        self.node = nn.Sequential(nn.Linear(2 * hidden + n_glob, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.null = nn.Sequential(nn.Linear(hidden + n_glob, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x, adj, glob, real):
        # x (B, n, F), adj: sparse (B*n, B*n) block-diagonal matrices (Mix), glob (B, G),
        # real (B, n) = 1 for nodes that exist
        b, n, _ = x.shape
        h = torch.relu(self.inp(x))
        for layer in self.mp:
            flat = h.reshape(b * n, -1)
            h = torch.relu(layer(torch.cat([h] + [a(flat).reshape(b, n, -1) for a in adj], dim=-1)))
        h = h * real[..., None]
        pooled = h.sum(1) / real.sum(1, keepdim=True).clamp(min=1.0)
        g = glob[:, None, :].expand(-1, h.shape[1], -1)
        q_nodes = self.node(torch.cat([h, pooled[:, None, :].expand_as(h), g], dim=-1))[..., 0]
        return torch.cat([q_nodes, self.null(torch.cat([pooled, glob], dim=-1))], dim=1)


def pack(observations):
    """Pad a list of observations to one batch.  The null action sits at index n_max."""
    b, n = len(observations), max(len(o.x) for o in observations)
    first = observations[0]
    x = np.zeros((b, n, first.x.shape[1]), np.float32)
    real = np.zeros((b, n), np.float32)
    allowed = np.zeros((b, n + 1), bool)
    index, weight = [[] for _ in first.adj], [[] for _ in first.adj]
    for i, o in enumerate(observations):
        m = len(o.x)
        x[i, :m], real[i, :m], allowed[i, :m] = o.x, 1.0, o.valid
        allowed[i, n] = o.can_stop or not o.valid.any()
        for j, (idx, val) in enumerate(o.adj):
            index[j].append(idx + i * n)
            weight[j].append(val)
    adj = [Mix(np.concatenate(ix, axis=1), np.concatenate(w), b * n) for ix, w in zip(index, weight)]
    glob = np.stack([o.glob for o in observations]).astype(np.float32)
    return (torch.from_numpy(x), adj, torch.from_numpy(glob), torch.from_numpy(real), torch.from_numpy(allowed))


class FlatDQN:
    def __init__(self, n_feat, n_glob, n_adj, seed=0, gamma=0.99, lr=1e-3, batch=32, buffer=10000,
                 target_every=100, eps_start=0.9, eps_end=0.05, eps_frac=0.7, hidden=64, rounds=2,
                 learn_every=1, max_updates_per_day=0, device='cpu'):
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.dev = torch.device(device)
        self.net = QNet(n_feat, n_glob, n_adj, hidden, rounds).to(self.dev)
        self.target = QNet(n_feat, n_glob, n_adj, hidden, rounds).to(self.dev)
        self.target.load_state_dict(self.net.state_dict())
        self.target.requires_grad_(False)
        self.actor = self.net                             # the network that picks the actions
        if self.dev.type != 'cpu':
            self.actor = QNet(n_feat, n_glob, n_adj, hidden, rounds).requires_grad_(False)
            self.sync_actor()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.replay = deque(maxlen=buffer)
        self.gamma, self.batch, self.target_every = gamma, batch, target_every
        self.eps_start, self.eps_end, self.eps_frac = eps_start, eps_end, eps_frac
        self.learn_every, self.max_updates_per_day = learn_every, max_updates_per_day
        self.updates = self.micro_steps = 0

    # ------------------------------------------------------------------ acting
    @torch.no_grad()
    def sync_actor(self):
        if self.actor is not self.net:
            for cpu, trained in zip(self.actor.parameters(), self.net.parameters()):
                cpu.copy_(trained)

    @torch.no_grad()
    def act(self, obs, eps=0.0):
        nodes = np.flatnonzero(obs.valid)
        if len(nodes) == 0:
            return NULL
        if eps and self.rng.random() < eps:
            if obs.can_stop and self.rng.random() < obs.stop_prob:
                return NULL
            return int(nodes[self.rng.randrange(len(nodes))])
        x, adj, glob, real, allowed = pack([obs])
        q = self.actor(x, adj, glob, real)[0].masked_fill(~allowed[0], -1e9)
        a = int(q.argmax())
        return NULL if a == len(obs.x) else a

    def run_episode(self, task, eps=0.0, learn=False):
        """One episode.  Returns the task's report and the mean loss of the updates made."""
        task.reset()
        obs, losses, in_day = task.observe(), [], 0
        while True:
            a = self.act(obs, eps)
            if a == NULL:
                reward, disc, in_day = task.end_day(), self.gamma, 0
            else:
                reward, disc = task.add(a), 1.0
            done = task.done()
            nxt = None if done else task.observe()
            if learn:
                self.replay.append((obs, a, reward, nxt, disc))
                self.micro_steps += 1
                in_day += 1
                capped = self.max_updates_per_day and in_day > self.max_updates_per_day
                if self.micro_steps % self.learn_every == 0 and not capped:
                    loss = self.learn()
                    if loss is not None:
                        losses.append(loss)
            if done:
                break
            obs = nxt
        return task.report(), float(np.mean(losses)) if losses else float('nan')

    # ------------------------------------------------------------------ learning
    def learn(self):
        if len(self.replay) < self.batch:
            return None
        sample = self.rng.sample(self.replay, self.batch)
        obs, act, rew, nxt, disc = zip(*sample)
        dev = self.dev

        def batch(observations):
            x, adj, glob, real, allowed = pack(observations)
            return x.to(dev), [a.to(dev) for a in adj], glob.to(dev), real.to(dev), allowed.to(dev)

        x, adj, glob, real, _ = batch(obs)
        n = x.shape[1]
        index = torch.tensor([n if a == NULL else a for a in act], device=dev)
        q = self.net(x, adj, glob, real).gather(1, index[:, None])[:, 0]
        with torch.no_grad():
            live = torch.tensor([o is not None for o in nxt], device=dev)
            x2, adj2, glob2, real2, allowed2 = batch([o if o is not None else obs[i] for i, o in enumerate(nxt)])
            q2 = self.target(x2, adj2, glob2, real2).masked_fill(~allowed2, -1e9).max(dim=1).values
            y = (torch.tensor(rew, dtype=torch.float32, device=dev)
                 + torch.tensor(disc, dtype=torch.float32, device=dev) * q2 * live)
        loss = nn.functional.smooth_l1_loss(q, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
        self.opt.step()
        self.sync_actor()
        self.updates += 1
        if self.updates % self.target_every == 0:
            self.target.load_state_dict(self.net.state_dict())
        return loss.item()

    def epsilon(self, episode, episodes):
        """Exponential decay from eps_start that reaches eps_end after eps_frac of the training."""
        span = max(1.0, self.eps_frac * episodes)
        return max(self.eps_end, self.eps_start * (self.eps_end / self.eps_start) ** (episode / span))

    def train(self, stream, episodes, log=None):
        history = []
        for episode, task in enumerate(stream):
            eps = self.epsilon(episode, episodes)
            report, loss = self.run_episode(task, eps, learn=True)
            history.append(dict(episode=episode, eps=round(eps, 4), score=report['score'], loss=loss,
                                updates=self.updates))
            if log and (episode + 1) % 10 == 0:
                recent = np.mean([h['score'] for h in history[-10:]])
                log(f'episode {episode + 1}/{episodes} eps {eps:.3f} mean score of last 10: {recent:.3f} '
                    f'loss {loss:.4f} updates {self.updates}')
        return history
