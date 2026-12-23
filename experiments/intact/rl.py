"""INTACT-RL: the intent policy of core.py learned by reinforcement learning (actor-critic, PPO).

core.py fits the networks to a teacher: Prophet candidates valued by rollouts of a fixed base rule.
Here the policy is trained on what it earns itself.

  policy      pi(b | s) pi(g | s, b) pi(A | s, b, g): the planner draws a size and an effect target, the
              decoder draws the elements one after the other.  All three factors get the policy gradient.
  reward      the reward the environment pays from one decision to the next (days without a decision,
              e.g. after the budget is gone, are added to the decision before them)
  critic      V(s), a network of its own, bootstrapped with GAE
  update      PPO with a separate ratio clip per factor and element; the sharpness of the decoder's
              softmax is learned as well
  start       from an imitation-trained model, or from random weights
  test        median of pi(b | s), mean of its most likely mode, greedy decoding.  Sizes are ordered and
              pi(b | s) is often flat or has two peaks, where the most likely size is an accident.  No
              feasibility check: the check of core.Policy.act compares intents of different sizes and
              b = 0 always passes it.
  model       the last one, as for WS-option and the flat DQN; validation episodes are only logged

No hindsight solution, base rule or simulated continuation is used while learning.
"""
import contextlib
import math
import random
import time

import numpy as np
import torch
from scipy.sparse import csr_matrix
from torch import nn

import core


class RLCfg:
    BATCH = 16                    # episodes per update
    PER_INSTANCE = 4              # consecutive training episodes on one instance (AIM, RPP)
    EPOCHS = 10
    MINIBATCH = 32                # decisions
    PASSES = 128                  # decoder passes per minibatch (a random subset if there are more)
    CLIP = 0.2
    GAMMA = 1.0
    LAM = 0.95
    LR = 1e-3                     # falls linearly to a tenth
    LR_TEMP = 1e-2                # sharpness of the decoder
    LR_CRITIC = 1e-3
    ENT_B = 0.02                  # entropy bonus on the size, decays to 0
    ENT_A = 0.002                 # entropy bonus on the elements, decays to 0
    KL = 0.03                     # stop the epochs of an update beyond this
    CRITIC_FIRST = 20             # epochs of the critic on the first batch, before its advantages are taken
    VALS = 4                      # validations during training (logged, not used)
    VAL_N = 40
    MODE = 0                      # 1: the most likely size at test time instead of the median
    TRAIN_DECODER = 1

    def __init__(self, **kw):
        for k, v in kw.items():
            assert hasattr(RLCfg, k), k
            setattr(self, k, v)


class Critic(nn.Module):
    def __init__(self, n_feat, n_glob, d, hidden):
        super().__init__()
        self.enc = core.Encoder(n_feat + d, n_glob, hidden)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.register_buffer('mean', torch.zeros(1))
        self.register_buffer('std', torch.ones(1))


# -------------------------------------------------------------------------------------- batching
class Spread(torch.autograd.Function):
    """A @ h for a fixed sparse A; several times faster on a CPU than index_add_ over the edges."""

    @staticmethod
    def forward(ctx, h, a, at):
        ctx.at = at
        return torch.from_numpy(a @ h.numpy())

    @staticmethod
    def backward(ctx, grad):
        return torch.from_numpy(ctx.at @ grad.numpy()), None, None


class Graphs:
    """Several states as one graph."""

    def __init__(self, items):
        self.sizes = torch.tensor([len(t[0]) for t in items])
        start = torch.cat([torch.zeros(1, dtype=torch.long), self.sizes.cumsum(0)[:-1]])
        self.x = torch.cat([t[0] for t in items])
        src = torch.cat([t[1][0] + s for t, s in zip(items, start.tolist())]).numpy()
        dst = torch.cat([t[1][1] + s for t, s in zip(items, start.tolist())]).numpy()
        deg_in, deg_out = (torch.cat([t[1][k] for t in items]).squeeze(1).numpy() for k in (2, 3))
        shape = (len(self.x), len(self.x))
        a_in, a_out = csr_matrix((1 / deg_in[dst], (dst, src)), shape), csr_matrix((1 / deg_out[src], (src, dst)), shape)
        self.a_in, self.a_out = (a_in, a_in.T.tocsr()), (a_out, a_out.T.tocsr())     # mean over predecessors / successors
        self.glob = torch.stack([t[2] for t in items])
        self.owner = torch.repeat_interleave(torch.arange(len(items)), self.sizes)
        self.place = torch.arange(len(self.x)) - start[self.owner]
        self.nmax = int(self.sizes.max())


def encode(enc, g):
    """core.Encoder.forward for a batch of graphs: node embeddings and one embedding per graph."""
    h = torch.relu(enc.inp(g.x))
    for own, nb in zip(enc.own, enc.nb):
        h = torch.relu(own(h) + nb(torch.cat([Spread.apply(h, *g.a_in), Spread.apply(h, *g.a_out)], dim=1)))
    B = len(g.sizes)
    mean = torch.zeros(B, h.shape[1]).index_add_(0, g.owner, h) / g.sizes[:, None]
    top = torch.zeros(B, h.shape[1]).scatter_reduce_(0, g.owner[:, None].expand_as(h), h, 'amax', include_self=False)
    return h, torch.relu(enc.glob(torch.cat([mean, top, g.glob], dim=1)))


def gauss_logp(log_alpha, mu, log_sd, z):
    comp = -0.5 * (((z[:, None, :] - mu) / log_sd.exp()) ** 2).sum(2) - log_sd.sum(2) - 0.5 * mu.shape[2] * math.log(2 * math.pi)
    return torch.logsumexp(log_alpha + comp, dim=1)


def planner_logp(planner, hg, items, scale):
    """log pi(b | s), log pi(g | s, b) of the stored intents, and the entropy of pi(b | s)."""
    mask = torch.stack([i['mask'] for i in items])
    logp = torch.log_softmax(planner.budget(hg).masked_fill(~mask, -1e9), dim=1)
    lb = logp[torch.arange(len(items)), torch.tensor([i['c'] for i in items])]
    ent = -(logp.exp() * logp.clamp(min=-50)).sum(1)
    b = torch.tensor([float(i['b']) for i in items])
    hi = torch.tensor([float(max(i['hi'], 1)) for i in items])
    a = torch.stack([i['anchor'] for i in items])
    out = planner.mdn(torch.cat([hg, (b / hi)[:, None], (b / scale)[:, None], a], dim=1)).view(len(items), planner.mix, -1)
    mu = out[:, :, 1:1 + planner.d] + planner.skip(a)[:, None, :]
    lg = gauss_logp(torch.log_softmax(out[:, :, 0], dim=1), mu, out[:, :, 1 + planner.d:].clamp(-3.0, 3.0),
                    torch.stack([i['z'] for i in items]))
    return lb, lg, ent


def passes_logp(decoder, h, hg, g, rows, sharp=1.0):
    """Log-probability of the elements drawn in each decoder pass, in the order drawn (Plackett-Luce)."""
    P, n = len(rows), g.nmax
    H = torch.zeros(len(g.sizes), n, h.shape[1]).index_put((g.owner, g.place), h)
    owner = torch.tensor([r[0] for r in rows])
    step, valid = torch.zeros(P, n, rows[0][1].shape[1]), torch.zeros(P, n, dtype=torch.bool)
    for k, (_, s, v, _) in enumerate(rows):
        step[k, :len(v)], valid[k, :len(v)] = s, v
    z = torch.cat([H[owner], hg[owner][:, None, :].expand(-1, n, -1), step], dim=2)
    logits = (decoder.score(z).squeeze(2) * sharp).masked_fill(~valid, -1e9)
    lp = torch.log_softmax(logits, dim=1)
    ent = -(lp.exp() * lp.clamp(min=-50)).sum(1)
    m = max(len(r[3]) for r in rows)
    pick, real = torch.zeros(P, m, dtype=torch.long), torch.zeros(P, m, dtype=torch.bool)
    for k, (_, _, _, p) in enumerate(rows):
        pick[k, :len(p)], real[k, :len(p)] = torch.tensor(p), True
    return pl_logp(lp, pick, real), ent


def pl_logp(lp, pick, real):
    one = lp.gather(1, pick)
    taken = torch.cumsum(one.exp() * real, dim=1) - one.exp() * real          # probability of what was drawn before
    return ((one - torch.log((1 - taken).clamp(min=1e-6))) * real).sum(1)


# ----------------------------------------------------------------------------------------- agent
class Agent:
    def __init__(self, planner, decoder, norm, cfg, scale, critic):
        self.planner, self.decoder, self.norm, self.cfg, self.scale, self.critic = planner, decoder, norm, cfg, scale, critic
        self.log_sharp, self.mode = nn.Parameter(torch.zeros(1)), False

    def size(self, logp):
        return int(logp.argmax()) if self.mode else int((logp.exp().cumsum(0) < 0.5).sum())

    @torch.no_grad()
    def decide(self, state, sample):
        """One decision.  With `sample` the intent and the elements are drawn and everything the update needs is kept."""
        cfg, norm = self.cfg, self.norm
        t, anchor, mask = core.tensors(state, norm), core.anchors(state, norm), core.budget_mask(state)
        _, hg = self.planner.enc(*t)
        logp = self.planner.budget_logp(hg, mask)
        c = int(torch.multinomial(logp.exp(), 1)) if sample else self.size(logp)
        b = min(max(core.class_b(c, state.hi), state.lo), state.hi)
        log_alpha, mu, log_sd = self.planner.mixture(hg, b, state.hi, self.scale, anchor)
        k = int(torch.multinomial(log_alpha.exp(), 1)) if sample else int(log_alpha.argmax())
        z = mu[k] + log_sd[k].exp() * torch.randn(len(mu[k])) if sample else mu[k]
        chosen, rows = [], []
        if b:
            g = z.numpy().astype(float) * norm.std + norm.mean
            h, hd = self.decoder.enc(*t)
            per_pass, zero = max(1, math.ceil(b / cfg.MAX_STEPS)), np.zeros(len(norm.std))
            while len(chosen) < b:
                now = np.asarray(state.effect(chosen), float) if chosen else zero
                step, valid = core.step_features(state, chosen, now, g, b, norm)
                if not bool(valid.any()):
                    break
                scores = (self.decoder.logits(h, hd, step, valid) * self.log_sharp.exp()).masked_fill(~valid, -1e9)
                take = min(per_pass, b - len(chosen), int(valid.sum()))
                noisy = scores - torch.log(-torch.log(torch.rand(len(scores)).clamp(1e-20, 1 - 1e-7))) if sample else scores
                noisy = noisy.masked_fill(~valid, -float('inf'))
                picks = torch.topk(noisy, take).indices.tolist()
                if sample:
                    lp = pl_logp(torch.log_softmax(scores, 0)[None], torch.tensor([picks]), torch.ones(1, take, dtype=torch.bool))
                    rows.append((step, valid, picks, float(lp)))
                chosen += picks
        if not sample:
            return chosen
        lg = float(gauss_logp(log_alpha[None], mu[None], log_sd[None], z[None]))
        v = float(self.critic.head(self.critic.enc(*t)[1]) * self.critic.std + self.critic.mean)
        return chosen, dict(t=t, anchor=anchor[min(b, len(anchor) - 1)], mask=mask, c=c, b=b, hi=state.hi, lo=state.lo, z=z, rows=rows,
                            lb=float(logp[c]), lg=lg, v=v, r=0.0)

    def act(self, state):
        return self.decide(state, False)


def step_reward(world, action):
    """Plays a day and returns its reward, higher is better, in the problem's units."""
    if hasattr(world, 'total'):                            # AIM, RPP
        before = world.total
        world.play(action)
        return float(world.total - before)
    world.play(action)                                     # DSIRP, DDWP
    return -float(world.days[-1]['cost'])


def play_episode(world, agent, sample):
    world.reset()
    steps, total = [], 0.0
    while not world.done():
        state = world.state()
        if state.hi > 0:
            action = agent.decide(state, sample)
            if sample:
                action, item = action
                steps.append(item)
        else:
            action = []
        r = step_reward(world, action)
        total += r
        if sample and steps:
            steps[-1]['r'] += r
    return steps, total


@contextlib.contextmanager
def own_noise():
    """Test and validation worlds reseed the global generators; training must not notice."""
    keep = random.getstate(), np.random.get_state(), torch.get_rng_state()
    yield
    random.setstate(keep[0]), np.random.set_state(keep[1]), torch.set_rng_state(keep[2])


def validation_worlds(problem, count):
    """Instances of the training distribution that are neither trained on nor in the test set."""
    if problem.name == 'aim':
        from aim import AIMWorld
        bank = problem.bank
        for i in range(count):
            g = bank.nx.erdos_renyi_graph(bank.n, 0.01, directed=True, seed=600000 + i)
            env, coin = bank.FixedEdges(g, budget=bank.K, T=bank.T), random.Random(650000 + i)
            env.live, env.violations = [[v for v in g[u] if coin.random() < 1 / g.in_degree(v)] for u in range(bank.n)], 0
            yield AIMWorld(env, problem)
    elif problem.name == 'rpp':
        from rpp import RPPWorld
        for i in range(count):
            rng = np.random.default_rng(600000 + i)
            env = problem.bank.Env(loc=rng.random((problem.n, 2)) * 100, initial_profit=rng.uniform(0.5, 1.0, problem.n),
                                   budget=problem.K, T=problem.T)
            yield RPPWorld(env, problem, seed=650000 + i)
    else:
        yield from problem.train_worlds(np.random.default_rng(600000), count)


def evaluate(problem, act, worlds):
    """Mean return (higher is better) of `act` on the worlds, and the mean number of elements on the first day."""
    totals, first = [], []
    with own_noise():
        for w in worlds:
            w.reset()
            total, day = 0.0, 0
            while not w.done():
                s = w.state()
                a = act(s) if s.hi > 0 else []
                if day == 0:
                    first.append(len(a))
                total, day = total + step_reward(w, a), day + 1
            totals.append(total)
    return float(np.mean(totals)), float(np.mean(first))


# -------------------------------------------------------------------------------------- learning
def advantages(episodes, cfg):
    for steps in episodes:
        gae, nxt = 0.0, 0.0
        for s in reversed(steps):
            gae = s['r'] + cfg.GAMMA * nxt - s['v'] + cfg.GAMMA * cfg.LAM * gae
            nxt = s['v']
            s['adv'], s['ret'] = gae, gae + s['v']


def clipped(new, old, adv, clip):
    ratio = (new - old).clamp(-10, 10).exp()
    return -torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)


def fit(problem, agent, seed, episodes, cfg, say=print):
    """Trains the agent for `episodes` episodes of the training environment.  Returns the learning curve."""
    rng = np.random.default_rng([seed, 5])
    if hasattr(problem, 'bank'):
        problem.bank.per_instance = cfg.PER_INSTANCE
    worlds = problem.train_worlds(rng, episodes)
    planner, decoder, critic = agent.planner, agent.decoder, agent.critic
    agent.mode = bool(cfg.MODE)
    opt_p = torch.optim.Adam(planner.parameters(), lr=cfg.LR)
    opt_d = torch.optim.Adam([dict(params=decoder.parameters(), lr=cfg.LR), dict(params=[agent.log_sharp], lr=cfg.LR_TEMP)])
    opt_c = torch.optim.Adam(critic.parameters(), lr=cfg.LR_CRITIC)
    fixed = list(validation_worlds(problem, cfg.VAL_N)) if cfg.VALS and hasattr(problem, 'bank') else None

    def validate():
        out = {}
        for name, mode in (('val', False), ('val_mode', True)):
            agent.mode = mode
            out[name], out[name + '_first'] = evaluate(problem, agent.act, fixed or validation_worlds(problem, cfg.VAL_N))
        agent.mode = bool(cfg.MODE)
        return out

    start, curve = time.perf_counter(), []
    updates = max(1, round(episodes / cfg.BATCH))
    at = {round(updates * (i + 1) / cfg.VALS) for i in range(cfg.VALS)}
    if cfg.VALS:
        curve.append(dict(update=0, episodes=0, **validate()))
        say(f'start: {({k: round(v, 3) for k, v in curve[0].items()})}')
    for u in range(1, updates + 1):
        frac = 1.0 - (u - 1) / updates
        for opt in (opt_p, opt_d, opt_c):
            for group in opt.param_groups:
                group.setdefault('first_lr', group['lr'])
                group['lr'] = group['first_lr'] * max(frac, 0.1)
        batch, totals = [], []
        for _ in range(cfg.BATCH):
            world = next(worlds, None)
            if world is None:
                break
            steps, total = play_episode(world, agent, True)
            totals.append(total)
            if steps:
                batch.append(steps)
        items = [s for ep in batch for s in ep]
        if u == 1:                                         # the critic starts from the first batch
            togo = [sum(s['r'] for s in ep[i:]) for ep in batch for i in range(len(ep))]
            critic.mean.fill_(float(np.mean(togo)))
            critic.std.fill_(float(np.std(togo)) + 1e-6)
            for s, r in zip(items, togo):
                s['ret'] = r
            for _ in range(cfg.CRITIC_FIRST):
                for mb in minibatches(items, cfg, rng):
                    critic_step(critic, Graphs([s['t'] for s in mb]), mb, opt_c)
            with torch.no_grad():
                for s in items:
                    s['v'] = float(critic.head(critic.enc(*s['t'])[1]) * critic.std + critic.mean)
        advantages(batch, cfg)
        adv = np.array([s['adv'] for s in items])
        ret, v = np.array([s['ret'] for s in items]), np.array([s['v'] for s in items])
        for s, a in zip(items, (adv - adv.mean()) / (adv.std() + 1e-8)):
            s['a'] = float(a)
        row = dict(update=u, episodes=min(u * cfg.BATCH, episodes), train=float(np.mean(totals)), decisions=len(items),
                   first=float(np.mean([ep[0]['b'] for ep in batch])),
                   explained=float(1 - np.var(ret - v) / max(np.var(ret), 1e-9)))
        row.update(learn(agent, items, cfg, rng, (opt_p, opt_d, opt_c), frac), sharp=float(agent.log_sharp.exp()))
        if u in at:
            row.update(validate())
        row['seconds'] = time.perf_counter() - start
        if u in at or u % max(1, updates // 12) == 0:
            say(f'[{row["seconds"]:6.0f}s] {row["episodes"]} episodes: train {row["train"]:.3f} first day {row["first"]:.2f} '
                f'kl {row["kl"]:.4f} steps {row["steps"]} entropy b {row["ent_b"]:.2f} sharp {row["sharp"]:.2f} '
                f'explained {row["explained"]:.2f}' + (f' | validation {row["val"]:.3f} (first day {row["val_first"]:.2f}), '
                f'most likely size {row["val_mode"]:.3f} ({row["val_mode_first"]:.2f})' if 'val' in row else ''))
        curve.append(row)
    return dict(curve=curve, seconds=time.perf_counter() - start)


def minibatches(items, cfg, rng):
    order = rng.permutation(len(items))
    for lo in range(0, len(items), cfg.MINIBATCH):
        yield [items[i] for i in order[lo:lo + cfg.MINIBATCH]]


def critic_step(critic, g, mb, opt):
    target = (torch.tensor([s['ret'] for s in mb], dtype=torch.float32) - critic.mean) / critic.std
    loss = nn.functional.smooth_l1_loss(critic.head(encode(critic.enc, g)[1]).squeeze(1), target)
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
    opt.step()
    return float(loss.detach())


def learn(agent, items, cfg, rng, opts, frac):
    planner, decoder, critic, (opt_p, opt_d, opt_c) = agent.planner, agent.decoder, agent.critic, opts
    hist, stop, steps = dict(kl=[], ent_b=[], critic=[]), False, 0
    for epoch in range(cfg.EPOCHS):
        kls = []
        for mb in minibatches(items, cfg, rng):
            g = Graphs([s['t'] for s in mb])
            hist['critic'].append(critic_step(critic, g, mb, opt_c))
            if stop:
                continue
            steps += 1
            a = torch.tensor([s['a'] for s in mb], dtype=torch.float32)
            lb, lg, ent = planner_logp(planner, encode(planner.enc, g)[1], mb, agent.scale)
            old_b, old_g = torch.tensor([s['lb'] for s in mb]), torch.tensor([s['lg'] for s in mb])
            has = torch.tensor([float(s['b'] > 0) for s in mb])                # the effect target of an empty set does nothing
            loss = (clipped(lb, old_b, a, cfg.CLIP) + has * clipped(lg, old_g, a, cfg.CLIP)).mean() - cfg.ENT_B * frac * ent.mean()
            opt_p.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(planner.parameters(), 0.5)
            opt_p.step()
            diff = (lb - old_b).detach()
            kls.append(float((diff.exp() - 1 - diff).mean()))
            hist['ent_b'].append(float(ent.mean().detach()))
            rows = [(k, *r[:3]) for k, s in enumerate(mb) for r in s['rows']]
            if cfg.TRAIN_DECODER and rows:
                old = [r[3] for s in mb for r in s['rows']]
                pick = rng.permutation(len(rows))[:cfg.PASSES]
                ha, hd = encode(decoder.enc, g)
                lp, ent_a = passes_logp(decoder, ha, hd, g, [rows[i] for i in pick], agent.log_sharp.exp())
                adv = a[torch.tensor([rows[i][0] for i in pick])]
                loss = clipped(lp, torch.tensor([old[i] for i in pick]), adv, cfg.CLIP).mean() - cfg.ENT_A * frac * ent_a.mean()
                opt_d.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(decoder.parameters(), 0.5)
                opt_d.step()
        if kls:
            hist['kl'].append(float(np.mean(kls)))
            stop = hist['kl'][-1] > cfg.KL
        if stop and epoch >= cfg.EPOCHS // 2:              # the critic keeps learning for half of the epochs
            break
    return dict(kl=hist['kl'][-1], ent_b=float(np.mean(hist['ent_b'])), critic=float(np.mean(hist['critic'])), steps=steps)
