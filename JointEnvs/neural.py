"""One neural world model for all problems, after the recurrent state-space model of Dreamer.

Nothing about the form of the laws is given, nor which objects share one. The model knows the public
instance: the objects and who is linked to whom. A problem only declares its signals: what is
observed about an object after a day, as classes on a grid.

memory   per object: a GRU, for what changes, and a running sum, for evidence about what stays fixed
         during the episode.
slots    every day each object is softly assigned to a few learned slots from its memory and public
         features, so that objects that behave alike can pool their evidence. The number of slots is
         a size of the network, not the number of groups. An object also reads its linked objects.
latent   one categorical draw per slot and day. The prior sees the memory and the decision, the
         posterior also sees the outcome. It lets similar objects move together in an imagined day.
output   the class of every signal of every object. The second signal also reads the first. Classes are
         ordered, so their scores are a mixture of bumps on the grid plus a free correction.
"""
from collections import namedtuple

import numpy as np
import torch
from torch import nn
from torch.nn.functional import gumbel_softmax, one_hot

from .problems import start

Day = namedtuple("Day", "x amount y")        # public features, elements per object, classes (-1: not observed)
SIGNALS = {"aim": (2, 2), "rpp": (41, 41), "stock": (17, 32), "treatment": (16, 21)}
MOVE = .02                                   # width of a price class


def kind(task):
    return task.split("-")[0]


def features(p):
    """Observation without the group label: the model has to find out who is alike."""
    x = p.observe()
    k = p.cfg.groups
    return np.delete(x, slice(x.shape[1]-3-k, x.shape[1]-3), 1)


def classes(task, p, rec, before):
    """The declared signals of one day. `before` is (last price, age) in routing, else None."""
    y, put = np.full((p.cfg.n, 2), -1), None
    if kind(task) == "aim":
        y[rec.waiting, 0] = rec.adopted[rec.waiting]
    elif kind(task) == "stock":
        got = rec.crates > 0
        y[got, 0] = rec.sales[got]
    elif kind(task) == "treatment":
        y[:, 0] = np.minimum(rec.cases, 15)
    else:
        last, age = before
        step = lambda i, price: int(np.clip(round((price-last[i])/MOVE), -20, 20))+20
        for i in rec.route:
            if age[i] > 0:                   # a price seen yesterday evening holds no news
                y[i, 0] = step(i, rec.gains[i])
        put = {i: step(i, v) for i, v in {**rec.seen, **rec.report}.items()}
    for i, v in (rec.report if put is None else put).items():
        y[i, 1] = min(int(v), SIGNALS[kind(task)][1]-1)
    return y


def record(task, seed, act):
    """A real episode: act(problem) gives the elements and the monitors of the day."""
    p, days = start(task, seed), []
    while p.env.days_left:
        x, before = features(p), (p.last.copy(), p.age.copy()) if kind(task) == "rpp" else None
        picks, monitors = act(p)
        rec = p.step(picks, monitors)[0]
        amount = np.bincount(np.asarray(picks, int), minlength=p.cfg.n).astype(np.float32)
        days.append(Day(x, amount, classes(task, p, rec, before)))
    return p.cfg.n, p.edges, days


def explorer(rng):
    """Random spending around the even pace or early, half rule and half random elements, random reports."""
    buying, noise, early = rng.random() < .5, rng.random(), rng.random() < .4

    def act(p):
        cash, low = float(p.env.remaining), p.cfg.min_cost
        pace = rng.random()*cash if early else rng.exponential(1.2)*cash/p.env.days_left+low*(rng.random() < .5)
        left, picks = min(cash, pace), []
        rule = p.rule(int(left), None) if int(left) else []
        while True:
            cost = p.costs(picks)
            ok = np.flatnonzero(cost <= left+1e-9)
            if not len(ok):
                break
            legal = [i for i in rule if cost[i] <= left+1e-9 and (p.maxed > 1 or i not in picks)]
            v = int(legal[0]) if legal and rng.random() > noise else int(rng.choice(ok))
            left -= cost[v]
            picks.append(v)
        sites = list(dict.fromkeys(picks))
        most = min(len(sites), int((cash-float(p.env.cost(p.action(picks))))/p.cfg.price+1e-9)) if buying else 0
        return picks, sites[:int(rng.integers(most+1))]
    return act


class Batch:
    """Episodes of one problem side by side, as one graph."""
    def __init__(self, episodes):
        n = episodes[0][0]                                   # (objects, edges, days) per episode
        self.count, self.n, self.size = len(episodes), n*len(episodes), n
        self.episode = torch.arange(self.count).repeat_interleave(n)
        self.edges = torch.from_numpy(np.concatenate([e+i*n for i, (_, e, _) in enumerate(episodes)], 1).astype(np.int64))
        self.degree = torch.zeros(self.n).index_add(0, self.edges[1], torch.ones(self.edges.shape[1])).clamp(min=1)[:, None]
        pile = lambda f: [torch.from_numpy(np.concatenate([f(e[2][t]) for e in episodes])) for t in range(len(episodes[0][2]))]
        self.x, self.amount, self.y = pile(lambda d: d.x), pile(lambda d: d.amount.astype(np.float32)), pile(lambda d: d.y.astype(np.int64))

    def near(self, v):
        return v.new_zeros(v.shape).index_add(0, self.edges[1], v[self.edges[0]])

    def pool(self, v, a):
        """Sum (how much evidence) and mean (what it says) per slot: rows are episode x slot."""
        v, a = v.reshape(self.count, self.size, -1), a.reshape(self.count, self.size, -1)
        total = a.transpose(1, 2) @ v
        return torch.cat([total/10, total/(a.sum(1)[..., None]+.1)], 2).flatten(0, 1)

    def spread(self, v, a):
        """Every object reads the slots by its own assignment."""
        a = a.reshape(self.count, self.size, -1)
        return (a @ v.reshape(self.count, a.shape[2], -1)).flatten(0, 1)


def mlp(a, b, width):
    return nn.Sequential(nn.Linear(a, width), nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, b))


class Grid(nn.Module):
    """Scores of k ordered classes: a mixture of discretized logistic bumps plus a free correction."""
    def __init__(self, inputs, k, bumps=5):
        super().__init__()
        self.k, self.bumps = k, bumps
        self.shape, self.free = nn.Linear(inputs, 3*bumps), nn.Linear(inputs, k)
        nn.init.zeros_(self.free.weight)
        nn.init.zeros_(self.free.bias)

    def forward(self, h):
        if self.k == 2:
            return self.free(h)
        weight, center, width = self.shape(h).chunk(3, 1)
        at = torch.arange(self.k, dtype=h.dtype)
        center = (center/2+torch.linspace(.1, .9, self.bumps))*(self.k-1)
        z = (at-center[..., None])/(.15+nn.functional.softplus(width+1))[..., None]
        bump = -z-2*nn.functional.softplus(-z)-nn.functional.softplus(width+1).add(.15).log()[..., None]
        return torch.logsumexp(weight.log_softmax(1)[..., None]+bump, 1)+self.free(h)


class Neural(nn.Module):
    def __init__(self, inputs, signals, width=64, draws=4, options=8, slots=8, remember=True):
        super().__init__()
        self.signals, self.width, self.draws, self.options, self.remember = signals, width, draws, options, remember
        z, self.slots = draws*options, slots
        self.register_buffer("mean", torch.zeros(inputs))
        self.register_buffer("sd", torch.ones(inputs))
        self.look = mlp(3*(inputs+1), width, width)                       # own, sum and mean of the linked objects
        self.outcome = mlp(width+sum(signals)+4, width, width)            # what happened, given what was done
        self.one = nn.GRUCell(3*width, width)
        self.proof = nn.Linear(width, width)                              # evidence for the running sum
        self.key, self.names = mlp(2*width+inputs, width, width), nn.Parameter(torch.randn(slots, width))
        self.value, self.summary = mlp(2*width, width, width), mlp(3*width, width, width)
        self.prior = mlp(3*width, z, width)
        self.post = mlp(5*width, z, width)
        self.body = nn.Sequential(mlp(5*width+z, width, width), nn.SiLU(), nn.Dropout(.1))
        self.first, self.second = Grid(width, signals[0]), Grid(width+signals[0]+2, signals[1])

    def begin(self, b):
        return torch.zeros(b.n, 2*self.width)

    def recall(self, b, x, state):
        """Who is alike today, what each slot knows, and what each object remembers (own, slots, linked objects)."""
        a = (self.key(torch.cat([state, (x-self.mean)/self.sd], 1)) @ self.names.T/self.width**.5*2).softmax(1)
        v = self.value(state)
        slots = self.summary(torch.cat([b.pool(v, a), self.names.repeat(b.count, 1)], 1))
        return a, slots, torch.cat([state, b.spread(slots, a), b.near(v)/b.degree], 1)

    def see(self, b, x, amount):
        r = torch.cat([(x-self.mean)/self.sd, amount[:, None]], 1)
        s = b.near(torch.cat([x, amount[:, None]], 1))
        return self.look(torch.cat([r, s/4, s/b.degree], 1))

    def told(self, e, y):
        """Embeds the outcome. A signal that was not observed is a class of its own."""
        return self.outcome(torch.cat([e, *(self.code(y[:, i], k) for i, k in enumerate(self.signals))], 1))

    @staticmethod
    def code(y, k):
        return torch.cat([one_hot(y+1, k+1).float(), y.clamp(min=0)[:, None]/(k-1)], 1)

    def logits(self, b, e, seen, z, y0):
        a, _, memory = seen
        h = self.body(torch.cat([e, memory, b.spread(z, a)], 1))
        return self.first(h), self.second(torch.cat([h, self.code(y0, self.signals[0])], 1))

    def before(self, b, e, seen):
        return self.split(self.prior(torch.cat([b.pool(e, seen[0]), seen[1]], 1)))

    def advance(self, b, state, seen, told):
        if not self.remember:
            return state
        w, a = self.width, seen[0]
        one = self.one(torch.cat([told, b.spread(b.pool(told, a), a)], 1), state[:, :w])
        return torch.cat([one, state[:, w:]+self.proof(told)/3], 1)

    @torch.no_grad()
    def imagine(self, b, x, amount, state, telling, gen):
        """Draws the classes of a day. `telling`: objects whose first signal will be observed."""
        e, seen = self.see(b, x, amount), self.recall(b, x, state)
        draw = lambda p: torch.multinomial(p, 1, generator=gen)[:, 0]
        z = draw(self.before(b, e, seen).exp().reshape(-1, self.options)).reshape(-1, self.draws)
        z = one_hot(z, self.options).float().flatten(1)
        y0 = draw(self.logits(b, e, seen, z, torch.full((b.n,), -1))[0].softmax(1))
        return y0, draw(self.logits(b, e, seen, z, torch.where(telling, y0, -1))[1].softmax(1))

    def learn(self, b, x, amount, state, y):
        """The memory after a day with outcome y."""
        e = self.see(b, x, amount)
        return self.advance(b, state, self.recall(b, x, state), self.told(e, y))

    def split(self, logits):
        """Class log-probabilities per draw, with one percent uniform as in DreamerV3."""
        p = logits.reshape(-1, self.draws, self.options).softmax(2)
        return (.99*p+.01/self.options).log()

    def likelihood(self, logits, y):
        """Log-probability of the observed classes, per object."""
        total = 0.
        for q, c in zip(logits, y.T):
            total = total+q.log_softmax(1).gather(1, c.clamp(min=0)[:, None])[:, 0]*(c >= 0)
        return total

    def loss(self, b, hide=None):
        """hide: per object, share of the second signal kept from the memory. The course of the episode is the
        same with and without it, so the model cannot take the act of observing for a cause."""
        state, total, count = self.begin(b), 0., 0
        for x, amount, y in zip(b.x, b.amount, b.y):
            e, told = self.see(b, x, amount), None
            told = self.told(e, y)
            mem = self.recall(b, x, state)
            kept = told if hide is None else self.told(e, torch.stack([y[:, 0], torch.where(torch.rand(b.n) < hide, -1, y[:, 1])], 1))
            prior = self.before(b, e, mem)
            post = self.split(self.post(torch.cat([b.pool(e, mem[0]), b.pool(told, mem[0]), mem[1]], 1)))
            z = gumbel_softmax(post, hard=True, dim=2).flatten(1)
            nll = -self.likelihood(self.logits(b, e, mem, z, y[:, 0]), y).sum()
            kl = lambda p, q: (p.exp()*(p-q)).sum()
            total = total+nll+.8*kl(post.detach(), prior)+.2*kl(post, prior.detach())
            count += int((y >= 0).sum())
            state = self.advance(b, state, mem, kept)
        return total/count

    @torch.no_grad()
    def evidence(self, b, samples=32):
        """Log-probability of all outcomes, predicted a day ahead: averaged over draws of the prior latent."""
        state, total = self.begin(b), 0.
        for x, amount, y in zip(b.x, b.amount, b.y):
            e, mem = self.see(b, x, amount), self.recall(b, x, state)
            prior, runs = self.before(b, e, mem), []
            for _ in range(samples):
                z = one_hot(torch.distributions.Categorical(logits=prior).sample(), self.options).float().flatten(1)
                like = self.likelihood(self.logits(b, e, mem, z, y[:, 0]), y)
                runs.append(like.reshape(b.count, -1).sum(1))
            total += float((torch.logsumexp(torch.stack(runs), 0)-np.log(samples)).sum())
            state = self.advance(b, state, mem, self.told(e, y))
        return total


def fit(task, data, seed, steps=1500, batch=8, lr=2e-3, remember=True, held=.1, log=None, old=None):
    """Adam with cosine decay. The snapshot with the best one-day-ahead loss on held-out training episodes is kept.
    `old`: weights to go on from, instead of a new network."""
    torch.manual_seed(seed)
    rng, cut = np.random.default_rng([seed, 50]), min(100, max(4, int(len(data)*held)))
    train, check = data[cut:], Batch(data[:cut])
    x = np.concatenate([d.x for e in train[:100] for d in e[2]])
    net = Neural(x.shape[1], SIGNALS[kind(task)], remember=remember)
    net.mean[:], net.sd[:] = torch.from_numpy(x.mean(0)), torch.from_numpy(x.std(0).clip(.05))
    if old:                                  # its input scaling belongs to its weights
        net.load_state_dict(old)
    opt, best = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.01), (np.inf, None)
    count = sum(int((y >= 0).sum()) for y in check.y)
    for i in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr*min(1, (i+1)/50)*(.02+.98*.5*(1+np.cos(np.pi*i/steps)))
        b = Batch([train[j] for j in rng.choice(len(train), min(batch, len(train)), replace=False)])
        share = torch.tensor([0., .5, 1.])[torch.randint(3, (b.count,))]
        value = net.loss(b, share.repeat_interleave(b.size))
        opt.zero_grad()
        value.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 10.)
        opt.step()
        if (i+1) % max(1, steps//10) == 0:
            score = -net.eval().evidence(check, 8)/count
            if log:
                log(i+1, value.item(), score)
            net.train()
            if score < best[0]:
                best = score, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best[1])
    return net.eval()
