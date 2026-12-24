"""Hidden AIM: actor-critic trained inside a learned world model (aim_world.py).

actor    pi(b | s) pi(z | s, b) pi(m | s, b): seeds today, kind of effect wanted, share of them monitored.
         The order size -> intent -> people and PPO with one ratio clip per factor follow INTACT-RL.
decoder  turns (b, z) into people: greedy on the graph with the adoption curves the belief expects.
critic   V(s, law). In an imagined episode the law was drawn by the model itself, so the critic may
         see it. The actor sees only public features and the belief. The critic is not used at test time.
training real episodes only fit the world model. All policy updates use imagined episodes, on the
         graphs of training instances.
planning (test only) for the size chosen by the actor, every intent is decoded and simulated in the
         world model, and the best set is played.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import aim_learn as fixed
from . import aim_reserve as old
from .aim import AimEnv, AimRecord
from .aim_check import Planner
from .aim_learn import CELLS, Pair, TOP, cover, make, seeds, write
from .aim_world import BINS, WorldModel, bins, counts

SHARES = np.array([0, .05, .1, .2, .3, .45, .65, 1.])       # of the cash left
WATCH = np.array([0, .2, .5, 1.])                           # of the seeds of the day
INTENTS = ("score", "reach", "ramp", "late-ramp", "cascade", "optimist")
CONDITIONS = ("dream", "dream-plan", "no-buy", "masked", "blind", "day-one")


class Dream:
    """An episode played by the world model on a real graph. Same interface as AimEnv."""
    def __init__(self, cfg, base, model, seed):
        self.cfg, self.planner, self.group, self.model = cfg, base.planner, base.group, model
        rng = np.random.default_rng(seed)
        self.kind = rng.choice(model.kinds, cfg.groups, p=model.prior)
        self.noise = rng.random((cfg.days, 2, cfg.n)).astype(np.float32)
        self.active, self.remaining, self.day = np.zeros(cfg.n, bool), float(cfg.budget), 0

    @property
    def days_left(self):
        return self.cfg.days-self.day

    def step(self, nodes, monitors=(), reveal=True):
        self.remaining -= len(nodes)+self.cfg.price*len(monitors)
        if self.remaining < -1e-6 or not set(monitors) <= set(nodes):
            raise ValueError("Illegal decision")
        s = np.zeros(self.cfg.n, bool)
        s[list(nodes)] = True
        after = self.active | s
        e, k = self.planner.exposure(after), self.kind[self.group]
        adopted = ~after & (self.noise[self.day, 0] < self.model.p[k, bins(e)])
        report = {}
        if len(monitors) and reveal:
            seen = np.flatnonzero(self.planner.adj[list(monitors)].any(0) & ~after)
            z = self.noise[self.day, 1, seen] < self.model.q[k[seen], bins(e[seen])]
            report = dict(zip(seen.tolist(), z.astype(int).tolist()))
        self.active = after | adopted
        self.day += 1
        return AimRecord(s, adopted, e, ~after, report), float(s.sum()+adopted.sum()), self.day == self.cfg.days


class Base:
    """The public part of an instance, kept for imagined episodes."""
    def __init__(self, env):
        self.group, self.planner = env.group, Planner(env, 0)


class View:
    """Everything public in one state, with the belief of the world model."""
    def __init__(self, cfg, planner, group, model, c, active, cash, days, last):
        self.cfg, self.planner, self.group, self.model = cfg, planner, group, model
        self.belief, self.active, self.cash, self.days = model.belief(c), active, cash, days
        self.e, self.last = planner.exposure(active), last

    def features(self):
        cfg, n, off = self.cfg, self.cfg.n, ~self.active
        curve = self.belief @ self.model.p
        spread = np.sqrt((self.belief @ self.model.p**2-curve**2).clip(0))
        ent = -(self.belief*np.log(self.belief+1e-9)).sum(1)
        c, u = curve[:, 2:5], spread[:, 2:5]
        return np.concatenate([
            [self.days/cfg.days, 1/self.days, self.cash/cfg.budget, np.log1p(self.cash)/4, self.active.mean(), self.last/n*5],
            [(off & (self.e == k)).mean() for k in (1, 2, 3)], [(off & (self.e > 3)).mean()],
            [curve[self.group, bins(self.e)][off].sum()/n*5, ent.mean(), ent.max()],
            c.mean(0), c.min(0), c.max(0), u.mean(0)]).astype(np.float32)

    def tables(self, z):
        """What person v is worth with e active neighbors, for one intent."""
        p, e = self.model.p[:, bins(np.arange(TOP))], np.arange(TOP)
        reach = 1-(1-p)**min(4, self.days)
        if z == 1:
            v = self.belief @ reach
        elif z == 5:
            mean = self.belief @ reach
            v = mean+np.sqrt((self.belief @ reach**2-mean**2).clip(0))
        else:
            need = np.arange(1, BINS)
            ramp = np.minimum(1, e[:, None]/need)**(1 if z == 2 else 2)
            v = self.belief @ (reach[:, None, 1:BINS]*ramp).max(2)
        return v[self.group]

    def draw(self, size):
        """Group laws from the belief, and noise. Fixed per state, so that plans are compared fairly."""
        rng = np.random.default_rng([self.days, int(self.active.sum()), size])
        cut = self.belief.cumsum(1)
        k = np.minimum((rng.random((size, len(cut), 1)) >= cut).sum(2), self.model.kinds-1)
        return k[:, self.group], rng.random((self.days, size, self.cfg.n), dtype=np.float32)

    def simulate(self, sets, size=32):
        """Mean final adoption of each set when nothing is spent later."""
        kind, noise = self.draw(size)
        x = np.repeat(self.active[None], len(sets)*size, 0)
        for i, a in enumerate(sets):
            x[i*size:(i+1)*size, list(a)] = True
        p, kind = self.model.p.astype(np.float32).ravel(), np.tile(kind, (len(sets), 1))*BINS
        for t in range(self.days):
            e = (self.planner.sparse @ x.T.astype(np.float32)).T.astype(int)
            x |= np.tile(noise[t], (len(sets), 1)) < p[kind+bins(e)]
        return x.sum(1).reshape(len(sets), size).mean(1)

    def cascade(self, near, size=10, horizon=10):
        """Chance to be active at the end by exposure, along simulated spreads started from `near`."""
        kind, noise = self.draw(size)
        x = np.repeat(self.active[None], size, 0)
        x[:, near] = True
        p, stay = self.model.p.astype(np.float32).ravel(), np.ones((size, self.cfg.n, TOP), np.float32)
        first = (self.planner.sparse @ x.T.astype(np.float32)).T.astype(int)
        grid = np.arange(TOP)[None, None]
        for t in range(min(horizon, self.days)):
            e = (self.planner.sparse @ x.T.astype(np.float32)).T.astype(int)
            stay *= 1-p[kind[:, :, None]*BINS+bins(grid+(e-first)[:, :, None])]
            x |= noise[t] < p[kind*BINS+bins(e)]
        return 1-stay.mean(0)

    def decode(self, size, z):
        if z == 0:
            return tuple(sorted(self.planner.ranked(self.active, size).tolist()))
        if z == 4:
            value = self.cascade(self.planner.greedy(self.active, size, self.tables(2)))
        else:
            value = self.tables(z)
        return tuple(self.planner.greedy(self.active, size, value.astype(float)).tolist())

    def watch(self, nodes, m):
        """Cover the neighbors whose reaction the belief predicts worst."""
        after = self.active.copy()
        after[list(nodes)] = True
        q = self.model.q[:, bins(self.planner.exposure(after))]                 # kind, person
        b = self.belief[self.group].T
        mean = (b*q).sum(0)
        return list(cover(self, nodes, np.where(after, 0., (b*q**2).sum(0)-mean**2+1e-6), m))[-1] if m else ()


def privileged(v, kind):
    """What the critic sees besides: the law that the model drew."""
    c = v.model.p[kind]
    now = c[v.group, bins(v.e)][~v.active].sum()/v.cfg.n*5
    c = c[:, 2:5]
    return np.concatenate([v.features(), c.mean(0), c.min(0), c.max(0), [now]]).astype(np.float32)


FEATURES = 25


class Actor(nn.Module):
    def __init__(self, width=64, features=FEATURES, sizes=len(SHARES), intents=len(INTENTS)):
        super().__init__()
        self.sizes = sizes
        self.body = nn.Sequential(nn.Linear(features, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh())
        self.size = nn.Linear(width, sizes)
        self.intent = nn.Linear(width+sizes, intents)
        self.watch = nn.Linear(width+sizes, len(WATCH))
        for head in (self.size, self.intent, self.watch):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.register_buffer("mean", torch.zeros(features))
        self.register_buffer("sd", torch.ones(features))

    def forward(self, x, size=None):
        """Logits of the size, and of intent and share of monitors given the size."""
        h = self.body((x-self.mean)/self.sd)
        first = self.size(h)
        if size is None:
            return h, first
        j = torch.cat([h, nn.functional.one_hot(size, self.sizes).float()], 1)
        return first, self.intent(j), self.watch(j)


class Critic(nn.Module):
    def __init__(self, width=64, features=FEATURES+10):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(features, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(),
                                  nn.Linear(width, 1))
        self.register_buffer("mean", torch.zeros(features))
        self.register_buffer("sd", torch.ones(features))

    def forward(self, x):
        return self.body((x-self.mean)/self.sd)[:, 0]


def seeds_for(share, cash, room):
    return min(int(np.ceil(share*int(cash+1e-9))), room)


def most_watch(cfg, cash, size, days):
    """Monitors that still leave one later seed."""
    left = cash-size-1
    if days == 1 or left < 0 or not size:
        return 0
    return size if not cfg.price else min(size, int((left+1e-9)/cfg.price))


@torch.no_grad()
def choose(v, actor, sample, rng=None, mode="dream"):
    """The decision, and the choices made by the actor."""
    cfg, room = v.cfg, int((~v.active).sum())
    x = v.features()
    h, first = actor(torch.from_numpy(x)[None])
    prob = first.softmax(1)[0].double().numpy()
    prob /= prob.sum()
    if mode == "day-one":
        c = len(SHARES)-1
    else:
        # The median, as in INTACT-RL: sizes are ordered and often have two peaks.
        c = int(rng.choice(len(prob), p=prob)) if sample else int((prob.cumsum() < .5).sum())
    size = seeds_for(SHARES[c], v.cash, room)
    _, two, three = actor(torch.from_numpy(x)[None], torch.tensor([c]))
    pick = lambda logit: (int(torch.multinomial(logit.softmax(1), 1)) if sample else int(logit.argmax()))
    z, w = pick(two), pick(three)
    most = most_watch(cfg, v.cash, size, v.days)
    if not size:
        return Pair(()), (x, c, z, w, False, False)
    if mode in ("dream", "masked", "blind", "no-buy"):
        nodes = v.decode(size, z)
    else:
        sets = list(dict.fromkeys(v.decode(size, k) for k in range(len(INTENTS))))
        nodes = sets[int(v.simulate(sets).argmax())]
    m = 0 if mode in ("no-buy", "day-one") else min(int(np.ceil(WATCH[w]*size)), most)
    return Pair(nodes, v.watch(nodes, m)), (x, c, z, w, True, most > 0)


def play(cfg, env, base, model, actor, sample=False, rng=None, mode="dream", keep=False):
    """One episode, real or imagined. The belief is updated from public feedback only."""
    c, active, last, steps = np.zeros((4, cfg.groups, BINS)), np.zeros(cfg.n, bool), 0, []
    total, bought, spent, days = 0., 0, [], []
    while env.days_left:
        cash = float(env.remaining)
        p = Pair(())
        if cash >= 1 and not active.all():
            v = View(cfg, base.planner, base.group, model, c*(mode != "blind"), active, cash, env.days_left, last)
            p, choice = choose(v, actor, sample, rng, mode)
            if keep:
                steps.append([choice, privileged(v, env.kind), 0.])
        rec, reward, _ = env.step(p.nodes, p.monitors, reveal=mode != "masked")
        day = counts(base.group, cfg.groups, rec)
        c += day
        active, last = env.active.copy(), int(rec.adopted.sum())
        total += reward
        bought += len(p.monitors)
        spent.append(len(p.nodes))
        if keep:
            steps[-1][2] += reward
    return dict(total=total, bought=bought, spent=spent, counts=c, steps=steps)


class PPO:
    """PPO on imagined episodes. The critic knows the drawn law, the actor does not."""
    def __init__(self, seed, updates, worlds=8, copies=4, epochs=6, clip=.2, lam=.95, lr=1e-3, entropy=.04, nets=None):
        torch.manual_seed(seed)
        self.actor, self.critic = nets() if nets else (Actor(), Critic())
        self.rng = np.random.default_rng([seed, 21])
        self.opt = torch.optim.Adam([*self.actor.parameters(), *self.critic.parameters()], lr=lr)
        self.updates, self.worlds, self.copies, self.epochs = updates, worlds, copies, epochs
        self.clip, self.lam, self.lr, self.entropy, self.done, self.scale = clip, lam, lr, entropy, 0, None

    def update(self, cfg, bases, model, imagine=None):
        imagine = imagine or (lambda base, seed: play(cfg, Dream(cfg, base, model, seed), base, model, self.actor, True, self.rng, keep=True))
        rows, totals = [], []
        for _ in range(self.worlds):
            base, seed = bases[self.rng.integers(len(bases))], int(self.rng.integers(2**31))
            for _ in range(self.copies):                   # same graph, law and noise, other choices
                r = imagine(base, seed)
                rows.append(r["steps"])
                totals.append(r["total"])
        flat = [s for steps in rows for s in steps]
        x, xc = (torch.from_numpy(np.array(a)) for a in ([s[0][0] for s in flat], [s[1] for s in flat]))
        c, z, w, hz, hw = (torch.tensor([s[0][i] for s in flat]) for i in range(1, 6))
        if self.scale is None:
            self.scale = float(np.std(totals))+1
            for net, a in ((self.actor, x), (self.critic, xc)):
                net.mean, net.sd = a.mean(0), a.std(0).clip(min=.02)
        with torch.no_grad():
            value = self.critic(xc).numpy()
        adv, ret, i = np.zeros(len(flat)), np.zeros(len(flat)), 0
        for steps in rows:
            gae, after = 0., 0.
            for j in reversed(range(len(steps))):
                gae = steps[j][2]/self.scale+after-value[i+j]+self.lam*gae
                after = value[i+j]
                adv[i+j], ret[i+j] = gae, gae+after
            i += len(steps)
        adv = torch.tensor((adv-adv.mean())/(adv.std()+1e-6), dtype=torch.float32)
        ret = torch.tensor(ret, dtype=torch.float32)

        def logs():
            out = [t.log_softmax(1) for t in self.actor(x, c)]
            return [t[torch.arange(len(x)), k] for t, k in zip(out, (c, z, w))], out
        with torch.no_grad():
            before, _ = logs()
        left = 1-self.done/self.updates
        for g in self.opt.param_groups:
            g["lr"] = self.lr*(.1+.9*left)
        masks = (torch.ones(len(x)), hz.float(), hw.float())
        for _ in range(self.epochs):
            now, dist = logs()
            loss = 0.
            for new, was, full, mask in zip(now, before, dist, masks):
                ratio = (new-was).exp()
                gain = torch.minimum(ratio*adv, ratio.clamp(1-self.clip, 1+self.clip)*adv)
                spread = -(full.exp()*full).sum(1)
                loss = loss-(mask*(gain+self.entropy*left*spread)).sum()/len(x)
            loss = loss+.5*(self.critic(xc)-ret).square().mean()
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([*self.actor.parameters(), *self.critic.parameters()], 1.)
            self.opt.step()
        self.done += 1
        return float(np.mean(totals))


def random_episode(cfg, env, base, rng, free):
    """Randomized spending, sets and reports, to identify the laws."""
    plan, buying = old.random_plan(cfg, rng), rng.random() < .25

    def act(s, t):
        size = min(int(plan[t]), int(s.cash+1e-9), int((~s.active).sum()))
        nodes = old.noisy(s, free, rng, size) if size else ()
        most = old.room(s, size) if buying and size else 0
        return Pair(nodes, tuple(rng.choice(nodes, rng.integers(1, most+1), replace=False).tolist()) if most else ())
    c, active, hist = np.zeros((4, cfg.groups, BINS)), np.zeros(cfg.n, bool), fixed.History(cfg, base.group)
    while env.days_left:
        s = fixed.State(env, base.planner, active, hist)
        p = act(s, env.day)
        rec = env.step(p.nodes, p.monitors)[0]
        hist.update(rec)
        c += counts(base.group, cfg.groups, rec)
        active = env.active.copy()
    return c


def imagined_score(cfg, bases, model, actor, seed, count=200):
    """Mean return of the greedy actor on imagined episodes. The same seed gives the same episodes."""
    rng, out = np.random.default_rng([seed, 22]), []
    for _ in range(count):
        base, s = bases[rng.integers(len(bases))], int(rng.integers(2**31))
        out.append(play(cfg, Dream(cfg, base, model, s), base, model, actor)["total"])
    return float(np.mean(out))


def train(cfg, seed, episodes=300, updates=300, runs=3):
    """A third of the real episodes is random, two thirds are played by an actor that is still learning.

    On the final world model several actors are trained from scratch, because one run can settle on
    spending everything on day one. The best one in imagined episodes is kept."""
    rng, ids = np.random.default_rng([seed, 20]), seeds(seed, "train", episodes)
    bases, data, free, trace = [], [], old.Policy(), []
    first = PPO(1000*seed, 2*(updates//3))
    for part in range(3):
        for s in ids[part*episodes//3:(part+1)*episodes//3]:
            env = AimEnv(cfg, s)
            base = Base(env)
            bases.append(base)
            data.append(random_episode(cfg, env, base, rng, free) if part == 0 else
                        play(cfg, env, base, model, first.actor, True, rng)["counts"])
        model = WorldModel()
        model.fit(np.concatenate(data, 1), seed)
        if part < 2:
            for _ in range(updates//3):
                first.update(cfg, bases, model)
    actors, scores = [], []
    for r in range(runs):
        ppo = PPO(1000*seed+r+1, updates)
        trace.append([round(ppo.update(cfg, bases, model), 1) for _ in range(updates)])
        actors.append(ppo.actor.eval())
        scores.append(imagined_score(cfg, bases, model, ppo.actor, seed))
    best = int(np.argmax(scores))
    return model, actors[best], dict(imagined=trace, scores=scores, best=best, model=model.state())


def run_seed(job):
    """Trains on real episodes, tests on new instances. `fixed` repeats the rows of the fixed schedule if they exist."""
    meta, seed, folder = job
    torch.set_num_threads(1)
    folder, cfg = Path(folder), make(meta["cell"], meta["price"])
    fixed.prepare(folder, meta)
    if not (folder/"actor.pt").exists():
        model, actor, info = train(cfg, seed, meta["episodes"], meta["updates"])
        (folder/"fit.json").write_text(json.dumps(info, indent=1), encoding="utf8")
        torch.save(actor.state_dict(), folder/"actor.pt")
    model = WorldModel.load(json.loads((folder/"fit.json").read_text())["model"])
    actor = Actor()
    actor.load_state_dict(torch.load(folder/"actor.pt", weights_only=True))
    if not (folder/"test.csv").exists():
        rows = []
        for i, s in enumerate(seeds(meta["test_seed"], meta["split"], meta["tests"])):
            for r, n in old.BASELINES:
                total, _, spent = old.baseline(cfg, s, r, n)
                rows.append(dict(episode=i, method=f"{r}-{n}", reward=total, monitors=0, spent=" ".join(map(str, spent))))
            base = Base(AimEnv(cfg, s))
            for c in CONDITIONS:
                r = play(cfg, AimEnv(cfg, s), base, model, actor, mode=c)
                rows.append(dict(episode=i, method=c, reward=r["total"], monitors=r["bought"], spent=" ".join(map(str, r["spent"]))))
        write(folder/"test.csv", rows)
    return folder


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--cells", nargs="+", choices=list(CELLS), default=list(CELLS))
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104, 105])
    p.add_argument("--episodes", type=int, default=300, help="real episodes")
    p.add_argument("--updates", type=int, default=300, help="PPO updates of 32 imagined episodes, for each of the final actors")
    p.add_argument("--price", type=float, default=.5)
    p.add_argument("--tests", type=int, default=200)
    p.add_argument("--test-seed", type=int, default=20261227)
    p.add_argument("--split", choices=("test", "dev"), default="test")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("results/aim_dream"))
    a = p.parse_args(argv)
    jobs = [(dict(cell=c, episodes=a.episodes, updates=a.updates, price=a.price, tests=a.tests, test_seed=a.test_seed,
                  split=a.split), s, str(a.out/c/f"s{s}"))
            for c in sorted(a.cells, key=lambda c: -CELLS[c][1]*CELLS[c][0]) for s in a.seeds]
    with ProcessPoolExecutor(a.workers) as pool:
        for f in [pool.submit(run_seed, j) for j in jobs]:
            print("finished", f.result(), flush=True)
    old.report(a.out, a.cells)


if __name__ == "__main__":
    main()
