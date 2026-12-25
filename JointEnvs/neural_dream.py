"""Actor-critic inside the neural world model (neural.py). One method for every problem.

actor    reads the public features and the memory of the world model, as in Dreamer. In the order of
         INTACT-RL: how much to spend, then the elements one by one, then for each chosen site whether
         to buy its report. No hand-written planner: the element scores are learned.
critic   value of the day, from the same inputs.
start    the element scores first imitate the simple public rule of the problem.
training real episodes only fit the world model. PPO sees only episodes that the model imagines on the
         public graphs of training instances: a day is drawn from the prior latent, class by class.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .aim import AimRecord
from .aim_learn import prepare, seeds, write
from .dream import PACES
from .ws_option import references
from .neural import MOVE, SIGNALS, Batch, Day, Neural, classes, explorer, features, fit, kind, mlp, record
from .problems import KINDS, TASKS, start
from .rpp import RppRecord
from .stock import StockRecord
from .treatment import TreatmentRecord

DYNAMIC = 5
CONDITIONS = ("neural", "sample", "no-buy", "even")


def ghost(task, env):
    """An environment with the public instance of `env`, whose outcomes come from `fate` = (classes, noise)."""
    Env = KINDS[kind(task)].Env

    class Ghost(Env):
        def __init__(self):
            hidden = ("_law", "_level", "_price", "_mix", "_chance", "_noise", "_measure", "_law_rng", "_rng", "_pmf",
                      "_cases", "_positives")
            self.__dict__.update({k: v for k, v in env.__dict__.items() if k not in hidden})
            self._cash = type(env._cash)(str(env.cfg.budget))
            self.day, self.last, self.fate = 0, None, None
            if hasattr(env, "open"):
                self.open, self.at = env.open.copy(), 0
                self.known, self.age = env.start_prices.copy(), np.zeros(env.cfg.n)
            if hasattr(env, "active"):
                self.active = np.zeros(env.cfg.n, bool)

        def telling(self, amount):
            """Objects whose first signal will be observed after this decision."""
            k = kind(task)
            if k == "aim":
                return ~self.active & (amount == 0)
            return amount > 0 if k == "stock" else (amount > 0) & (self.age > 0) if k == "rpp" else np.ones(len(amount), bool)

        def step(self, action, monitors=(), *, reveal=True):
            sites, k, n = self._nodes(action, "A"), kind(task), self.cfg.n
            monitors = self._pay(sites, monitors, self.cost(action))
            (first, second), jitter = self.fate
            on = np.zeros(n, bool)
            on[sites] = True
            covered = np.zeros(n, bool)
            if k == "stock":
                crates = np.zeros(n, int)
                crates[sites] = [action[i] for i in sites]
                sales = np.where(on, np.minimum(first, crates*self.cfg.crate), -1)
                covered[monitors] = True
                if self.cfg.scope == "zone":
                    covered = np.isin(self.zone, self.zone[monitors])
                rec = StockRecord(crates, sales, {int(i): int(max(second[i], sales[i])) for i in np.flatnonzero(covered)})
                reward = float(sales[on].sum())
            elif k == "treatment":
                if monitors:
                    covered = self.adj[monitors].any(0)
                    covered[monitors] = True
                rec = TreatmentRecord(on, first, {int(i): int(second[i]) for i in np.flatnonzero(covered)})
                reward = -float(first.sum())
            elif k == "aim":
                after = self.active | on
                e, adopted = self.adj @ after.astype(int), ~after & (first == 1)
                if monitors:
                    covered = self.adj[monitors].any(0) & ~after
                rec = AimRecord(on, adopted, e, ~after, {int(i): int(second[i]) for i in np.flatnonzero(covered)})
                self.active, reward = after | adopted, float(on.sum()+adopted.sum())
            else:
                # Known prices plus the drawn change, spread evenly inside its class.
                price = lambda c: np.maximum(self.known+(c-20+jitter-.5)*MOVE, self.cfg.floor)
                fee, gains = self.fee(sites), np.zeros(n)
                gains[sites] = np.where(self.age > 0, price(first), self.known)[sites]
                self.open[sites] = False
                self.at = sites[-1] if sites else self.at
                self.age += 1
                new, free = price(second), self.open & (self.near[self.at] if self.cfg.scope == "local" else True)
                if monitors:
                    covered = self.open & self.near[monitors].any(0)
                rec = RppRecord(tuple(sites), gains, fee, *({int(i): float(new[i]) for i in np.flatnonzero(m)} for m in (free, covered)))
                self.known, self.age = np.where(free | covered, new, self.known), np.where(free | covered, 0, self.age)
                reward = float(gains.sum()-fee)
            self.day += 1
            return rec, reward, self.day == self.cfg.days
    return Ghost()


class Actor(nn.Module):
    def __init__(self, inputs, width=64):
        super().__init__()
        self.look = nn.Sequential(mlp(inputs, width, width), nn.SiLU())
        self.size = mlp(2*width+3, len(PACES), width)
        self.element = nn.Sequential(nn.Linear(3*width+2*DYNAMIC, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        self.watch = nn.Sequential(nn.Linear(3*width+1, width), nn.SiLU(), nn.Linear(width, 1))
        with torch.no_grad():
            self.size[-1].weight.zero_()
            self.size[-1].bias[:] = torch.tensor([-1., .5, 1, 2, 1, 0, -1, -2])
            self.watch[-1].bias.fill_(-2.)

    def embed(self, s):
        """s (days, n, inputs): one row per object. Returns objects and the pooled day."""
        u = self.look(s)
        return u, torch.cat([u.mean(1), u.amax(1)], 1)

    def scores(self, u, pool, dyn, near):
        """Element scores for decisions (m, n, ...)."""
        return self.element(torch.cat([u, pool[:, None].expand(-1, u.shape[1], -1), dyn, near], 2))[..., 0]


class Critic(nn.Module):
    def __init__(self, inputs, width=64):
        super().__init__()
        self.look, self.head = nn.Sequential(mlp(inputs, width, width), nn.SiLU()), mlp(2*width+3, 1, width)

    def forward(self, s, glob):
        u = self.look(s)
        return self.head(torch.cat([u.mean(1), u.amax(1), glob], 1))[:, 0]


class Store:
    """The decisions of a batch of episodes: one row per day, element and offered report."""
    def __init__(self):
        self.s, self.glob, self.size, self.free, self.reward, self.episode = [], [], [], [], [], []
        self.elements, self.sites = [], []                       # (day row, dyn, near, ok, pick), (day row, object, paid fraction, bought)


@torch.no_grad()
def play(task, net, problems, actor=None, mode="sample", store=None, gen=None, data=False, world=None):
    """Runs episodes side by side. Ghost environments get their outcomes from the model `world`
    (default `net`). The actor always reads the memory of `net`, as in a real episode.

    mode: sample, greedy, no-buy (greedy, no reports), even (greedy elements, even pace, no reports),
    rule (the public rule at the even pace)."""
    cfg, B, n = problems[0].cfg, len(problems), problems[0].cfg.n
    b = Batch([(n, p.edges, []) for p in problems])
    world = world or net
    other, total, bought = world.begin(b), np.zeros(B), np.zeros(B, int)
    state = net.begin(b)
    links = [np.zeros((n, n), np.float32) for _ in problems]
    for a, p in zip(links, problems):
        a[p.edges[1], p.edges[0]] = 1
        a /= np.maximum(a.sum(1, keepdims=True), 1)
    days, spent = [[] for _ in problems], [[] for _ in problems]
    gen = gen or torch.Generator().manual_seed(0)
    for t in range(cfg.days):
        x = [features(p) for p in problems]
        xs = torch.from_numpy(np.concatenate(x))
        s = torch.cat([(xs-net.mean)/net.sd, net.recall(b, xs, state)[2]], 1).reshape(B, n, -1)
        glob = torch.tensor([[(cfg.days-t)/cfg.days, 1/(cfg.days-t), float(p.env.remaining)/cfg.budget] for p in problems])
        cash, c = np.array([float(p.env.remaining) for p in problems]), np.full(B, 3)
        free = np.array([not (t == cfg.days-1 and p.spend_all) and m >= cfg.min_cost for p, m in zip(problems, cash)])
        if actor:
            u, pool = actor.embed(s)
            q = actor.size(torch.cat([pool, glob], 1)).softmax(1)
            if mode == "sample":
                c = torch.multinomial(q, 1, generator=gen)[:, 0].numpy()
            elif mode != "even":
                c = (q.cumsum(1) < .5).sum(1).clamp(max=len(PACES)-1).numpy()
        money = np.where(c > 0, np.minimum(cash, np.maximum(PACES[c]*cash/(cfg.days-t), cfg.min_cost)), 0)
        if cfg.min_cost == 1:
            money = np.where((c > 0) & (c < len(PACES)-1), np.minimum(np.round(money), cash), money)
        left = np.where(free, money, cash if problems[0].spend_all and t == cfg.days-1 else 0)
        left, picks = np.where(cash >= cfg.min_cost, left, 0.), [[] for _ in problems]
        base = store and len(store.s)
        if mode == "rule":
            picks = [p.rule(int(m+1e-9), "insert") if int(m+1e-9) else [] for p, m in zip(problems, left)]
        alive = [i for i in range(B) if left[i] > 0 and (mode != "rule" or store)]
        done = [0]*B
        while alive:
            dyn, ok, keep = [], [], []
            for i in alive:
                before = picks[i][:done[i]] if mode == "rule" else picks[i]
                if mode == "rule" and done[i] == len(picks[i]):
                    continue
                legal = problems[i].costs(before) <= left[i]+1e-9
                if legal.any():
                    dyn.append(problems[i].partial(before, left[i]))
                    ok.append(legal)
                    keep.append(i)
            alive = keep
            if not alive:
                break
            near = [links[i] @ d for i, d in zip(alive, dyn)]
            if mode == "rule":
                v = [picks[i][done[i]] for i in alive]
            else:
                d, m, legal = (torch.from_numpy(np.array(a)) for a in (dyn, near, ok))
                score = actor.scores(u[alive], pool[alive], d, m).masked_fill(~legal, -1e9)
                v = (torch.multinomial(score.softmax(1), 1, generator=gen)[:, 0] if mode == "sample" else score.argmax(1)).tolist()
            for j, i in enumerate(alive):
                if store:
                    store.elements.append((base+i, dyn[j], near[j], ok[j], v[j]))
                left[i] -= problems[i].costs(picks[i][:done[i]] if mode == "rule" else picks[i])[v[j]]
                done[i] += 1
                if mode != "rule":
                    picks[i].append(v[j])
        monitors = [[] for _ in problems]
        if mode in ("sample", "greedy") and t < cfg.days-1:
            for i, p in enumerate(problems):
                sites = list(dict.fromkeys(picks[i]))
                room = cash[i]-float(p.env.cost(p.action(picks[i])))-cfg.min_cost
                if not sites or room < cfg.price:
                    continue
                g = actor.watch(torch.cat([u[i, sites], pool[i].expand(len(sites), -1), torch.full((len(sites), 1), cfg.price/cfg.budget*10)], 1))[:, 0].sigmoid()
                take = (torch.rand(len(sites), generator=gen) < g) if mode == "sample" else g > .5
                for v, yes in zip(sites, take.tolist()):
                    if room < cfg.price:
                        break
                    if store:
                        store.sites.append((base+i, v, yes))
                    if yes:
                        monitors[i].append(v)
                        room -= cfg.price
        amount = np.array([np.bincount(np.asarray(a, int), minlength=n) for a in picks], np.float32)
        done_today = torch.from_numpy(amount.ravel())
        if any(hasattr(p.env, "fate") for p in problems):
            told = torch.from_numpy(np.concatenate([p.env.telling(a) for p, a in zip(problems, amount)]))
            y0, y1 = world.imagine(b, xs, done_today, other, told, gen)
            jitter = torch.rand(b.n, generator=gen).double().numpy()
            for i, p in enumerate(problems):
                part = slice(i*n, (i+1)*n)
                p.env.fate = (y0[part].numpy(), y1[part].numpy()), jitter[part]
        ys = []
        for i, p in enumerate(problems):
            before = (p.last.copy(), p.age.copy()) if kind(task) == "rpp" else None
            rec, reward, _ = p.step(picks[i], monitors[i])
            ys.append(classes(task, p, rec, before))
            total[i] += reward
            bought[i] += len(monitors[i])
            spent[i].append(cash[i]-float(p.env.remaining))
            if data:
                days[i].append(Day(x[i], amount[i], ys[-1]))
            if store:
                store.reward.append(reward)
                store.episode.append(i)
        if store:
            store.s += list(s)
            store.glob += list(glob)
            store.size += c.tolist()
            store.free += free.tolist()
        y = torch.from_numpy(np.concatenate(ys))
        state = net.learn(b, xs, done_today, state, y)
        if world is net:
            other = state
        elif any(hasattr(p.env, "fate") for p in problems):
            other = world.learn(b, xs, done_today, other, y)
    return dict(total=total, bought=bought, spent=spent, data=[(n, p.edges, d) for p, d in zip(problems, days)])


class Learner:
    def __init__(self, inputs, seed, updates, lr=5e-4, clip=.2, lam=.95, epochs=4, entropy=.01):
        torch.manual_seed(seed)
        self.actor, self.critic = Actor(inputs), Critic(inputs)
        self.opt = torch.optim.Adam([*self.actor.parameters(), *self.critic.parameters()], lr=lr)
        self.lr, self.clip, self.lam, self.epochs, self.entropy = lr, clip, lam, epochs, entropy
        self.done, self.updates, self.scale = 0, updates, None

    @staticmethod
    def pack(store):
        el, si = store.elements, store.sites
        t = lambda a: torch.from_numpy(np.array(a))
        return dict(s=torch.stack(store.s), glob=torch.stack(store.glob), size=t(store.size), free=t(store.free).float(),
                    at=t([r[0] for r in el]).long(), dyn=t([r[1] for r in el]), near=t([r[2] for r in el]), ok=t([r[3] for r in el]),
                    pick=t([r[4] for r in el]).long(), day=t([r[0] for r in si]).long(), site=t([r[1] for r in si]).long(),
                    yes=t([r[2] for r in si]).float())

    def logs(self, d, price):
        """Log-probabilities and entropies of the three factors."""
        u, pool = self.actor.embed(d["s"])
        size = self.actor.size(torch.cat([pool, d["glob"]], 1)).log_softmax(1)
        out = [(size.gather(1, d["size"][:, None])[:, 0], -(size.exp()*size).sum(1))]
        q = self.actor.scores(u[d["at"]], pool[d["at"]], d["dyn"], d["near"]).masked_fill(~d["ok"], -1e9).log_softmax(1)
        out.append((q.gather(1, d["pick"][:, None])[:, 0], -(q.exp()*q.clamp(min=-50)).sum(1)))
        if len(d["day"]):
            g = self.actor.watch(torch.cat([u[d["day"], d["site"]], pool[d["day"]], torch.full((len(d["day"]), 1), price)], 1))[:, 0]
            ent = nn.functional.binary_cross_entropy_with_logits(g, g.sigmoid(), reduction="none")
            out.append((-nn.functional.binary_cross_entropy_with_logits(g, d["yes"], reduction="none"), ent))
        return out

    @staticmethod
    def pieces(d, limit=2e5):
        """The same decisions cut into runs of days, so that large graphs fit in memory. Yields (days, elements, sites, part)."""
        rows = len(d["s"])
        size = d["s"].shape[1]*(rows+len(d["at"]))
        for days in torch.arange(rows).chunk(int(np.ceil(size/limit))):
            low, high = int(days[0]), int(days[-1])
            el, si = (torch.nonzero((d[k] >= low) & (d[k] <= high))[:, 0] for k in ("at", "day"))
            part = {k: d[k][days] for k in ("s", "glob", "size", "free")}
            part |= {k: d[k][el] for k in ("dyn", "near", "ok", "pick")} | {k: d[k][si] for k in ("site", "yes")}
            yield days, el, si, part | dict(at=d["at"][el]-low, day=d["day"][si]-low)

    def imitate(self, store, steps=150, batch=128):
        """The element scores copy the public rule."""
        d = self.pack(store)
        gen = torch.Generator().manual_seed(1)
        opt = torch.optim.Adam(self.actor.parameters(), lr=2e-3)
        for _ in range(steps):
            i = torch.randint(len(d["at"]), (batch,), generator=gen)
            u, pool = self.actor.embed(d["s"][d["at"][i]])
            q = self.actor.scores(u, pool, d["dyn"][i], d["near"][i]).masked_fill(~d["ok"][i], -1e9)
            loss = nn.functional.cross_entropy(q, d["pick"][i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        return loss.item()

    def update(self, store, episodes, price):
        d, reward = self.pack(store), np.array(store.reward).reshape(-1, episodes)
        if self.scale is None:
            self.scale = float(reward.sum(0).std())+1e-3
            self.shift = float(reward.sum(0).mean())/self.scale
        with torch.no_grad():
            # The average return per day is taken out first, so that the critic learns the rest.
            base = self.shift*d["glob"][:, 0]
            cut = list(self.pieces(d))
            value = (torch.cat([self.critic(c["s"], c["glob"]) for *_, c in cut])+base).numpy().reshape(reward.shape)
            old = [[q for q, _ in self.logs(c, price)] for *_, c in cut]
        adv, gae = np.zeros_like(value), 0.
        for t in reversed(range(len(reward))):
            after = value[t+1] if t+1 < len(reward) else 0.
            gae = reward[t]/self.scale+after-value[t]+self.lam*gae
            adv[t] = gae
        goal = torch.tensor((adv+value).ravel(), dtype=torch.float32)-base
        # Episodes of one world share instance and start, so days are compared within the same day.
        adv = torch.tensor(((adv-adv.mean())/(adv.std()+1e-6)).ravel(), dtype=torch.float32)
        rest = 1-self.done/self.updates
        for g in self.opt.param_groups:
            g["lr"] = self.lr*(.1+.9*rest)
        count = len(adv), len(d["at"]), max(len(d["day"]), 1)
        for _ in range(self.epochs):
            drift = np.zeros(3)
            self.opt.zero_grad()
            for (days, _, _, c), before in zip(cut, old):
                loss = (self.critic(c["s"], c["glob"])-goal[days]).square().sum()/len(adv)*.5
                where = torch.arange(len(days)), c["at"], c["day"]
                for k, ((new, ent), was, at) in enumerate(zip(self.logs(c, price), before, where)):
                    ratio, a, w = (new-was).exp(), adv[days][at], c["free"] if k == 0 else 1.
                    gain = torch.minimum(ratio*a, ratio.clamp(1-self.clip, 1+self.clip)*a)
                    loss = loss-(w*(gain+self.entropy*rest*ent)).sum()/count[k]
                    drift[k] += (w*(ratio-1-(new-was))).sum().item()/count[k]
                loss.backward()
            drift = drift.max()
            if drift > .03:
                break
            nn.utils.clip_grad_norm_([*self.actor.parameters(), *self.critic.parameters()], 1.)
            self.opt.step()
        self.done += 1
        return float(reward.sum(0).mean())


def compact(episode):
    """The same episode in small integers: thousands of them stay in memory."""
    n, edges, days = episode
    return n, edges.astype(np.int16), [Day(d.x, d.amount.astype(np.int16), d.y.astype(np.int8)) for d in days]


def keep(file, episodes):
    """One pickle per episode, so that writing needs no second copy of all of them."""
    with open(f"{file}.new", "wb") as f:
        for e in episodes:
            pickle.dump(e, f, protocol=5)
    Path(f"{file}.new").replace(file)


def kept(file):
    out = []
    with open(file, "rb") as f:
        while f.peek(1):
            out.append(pickle.load(f))
    return out


def train(task, seed, episodes=300, updates=240, steps=800, worlds=8, copies=4, members=1, batch=8, lr=2e-3, refit=1., rounds=3, log=lambda *a: None, save=None):
    """`rounds` equal shares of the real episodes: the first at random, each later one by the actor in training.
    After each share the model is fitted again and the actor goes on inside it, so that real episodes
    correct the model where the actor has learned to use its errors.

    `members` models are fitted on the same episodes. The actor reads the first one; imagined episodes
    come from each in turn, so that an error of a single model does not pay.
    refit: share of `steps` for each later fit. Below 1 they go on from the weights of the fit before.
    save: file that keeps the state after each part, so that a stopped run can go on."""
    cfg, Kind, ids = TASKS[task], KINDS[kind(task)], seeds(seed, "train", episodes)
    rng, gen = np.random.default_rng([seed, 60]), torch.Generator().manual_seed(seed)
    fake = lambda s: Kind(cfg, ghost(task, Kind.Env(cfg, s)))
    data, trace, agent, crew, first = [], [], None, [], 0
    if save and Path(save).exists():
        first, trace, agent, crew, rng, gen_state = torch.load(save, weights_only=False)
        data = [e for part in range(first) for e in kept(f"{save}.data{part}")]
        gen.set_state(gen_state)
        net = crew[0]
    for part in range(first, rounds):
        mine = ids[part*episodes//rounds:(part+1)*episodes//rounds]
        if part == 0:
            data = [compact(record(task, s, explorer(rng))) for s in mine]
        else:
            for at in range(0, len(mine), 125):
                data += map(compact, play(task, net, [start(task, s) for s in mine[at:at+125]], agent.actor, "sample", gen=gen, data=True)["data"])
                gc.collect()
        warm, crew = [c.state_dict() for c in crew] if refit < 1 else [], []
        for m in range(members):
            order = np.random.default_rng([seed, 61, part, m]).permutation(len(data))
            done = save and Path(f"{save}.fit{part}-{m}")
            if done and done.exists():
                crew.append(torch.load(done, weights_only=False))
                continue
            crew.append(fit(task, [data[i] for i in order], seed+1000*m, batch=batch, lr=lr,
                            steps=int(steps*refit) if warm else steps, old=warm[m] if warm else None,
                            log=lambda *a: log("model", part, m, *a)).requires_grad_(False))
            if done:
                torch.save(crew[-1], done)
        net = crew[0]
        if agent is None:
            agent = Learner(net.mean.shape[0]+4*net.width, seed, updates)
            store = Store()
            play(task, net, [fake(s) for s in mine[:40]], None, "rule", store, gen)
            log("imitation", agent.imitate(store))
        for i in range(updates//rounds):
            pick = [int(rng.choice(ids[:(part+1)*episodes//rounds])) for _ in range(worlds)]
            store = Store()
            play(task, net, [fake(s) for s in pick for _ in range(copies)], agent.actor, "sample", store, gen,
                 world=crew[i % members])
            trace.append(round(agent.update(store, worlds*copies, cfg.price/cfg.budget*10), 2))
            store = None
            gc.collect()                     # imagined environments are reference cycles with large graphs
            if (i+1) % 10 == 0:
                log("actor", part, i+1, float(np.mean(trace[-10:])))
        if save and part < rounds-1:
            keep(f"{save}.data{part}", data[-len(mine):])
            torch.save((part+1, trace, agent, crew, rng, gen.get_state()), str(save)+".new")
            Path(str(save)+".new").replace(save)
    return net, agent.actor.eval(), dict(imagined=trace)


def run_seed(job):
    meta, seed, folder = job
    torch.set_num_threads(1)
    folder, task, file = Path(folder), meta["task"], Path(folder)/"nets.pt"
    signals = SIGNALS[kind(task)]
    prepare(folder, meta)
    if not file.exists():
        net, actor, info = train(task, seed, meta["episodes"], meta["updates"], meta["steps"], members=meta["members"],
                                 batch=meta["batch"], lr=meta["lr"], refit=meta["refit"], rounds=meta["rounds"], save=folder/"partial.pt",
                                 log=lambda *a: print(task, seed, *a, flush=True))
        (folder/"fit.json").write_text(json.dumps(info), encoding="utf8")
        torch.save([net.state_dict(), actor.state_dict()], file)
        for f in folder.glob("partial.pt*"):
            f.unlink()
    parts = torch.load(file, weights_only=True)
    net = Neural(len(parts[0]["mean"]), signals).eval()
    actor = Actor(len(parts[0]["mean"])+4*net.width).eval()
    net.load_state_dict(parts[0])
    actor.load_state_dict(parts[1])
    if not (folder/"test.csv").exists():
        rows, ids = [], seeds(meta["test_seed"], meta["split"], meta["tests"])
        for i, s in enumerate(ids):
            rows += [dict(episode=i, method=m, reward=v, monitors=0, spent="") for m, v in references(task, s).items()]
        for c in CONDITIONS:
            for at in range(0, len(ids), 20):
                r = play(task, net, [start(task, s) for s in ids[at:at+20]], actor, "greedy" if c == "neural" else c,
                         gen=torch.Generator().manual_seed(at))
                rows += [dict(episode=at+i, method=c, reward=v, monitors=int(b), spent=" ".join(f"{x:g}" for x in m))
                         for i, (v, b, m) in enumerate(zip(r["total"], r["bought"], r["spent"]))]
        write(folder/"test.csv", rows)
    return folder


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104, 105])
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--updates", type=int, default=240)
    p.add_argument("--steps", type=int, default=1000, help="Adam steps of each fit of the world model")
    p.add_argument("--batch", type=int, default=8, help="Episodes per step of the world model")
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--refit", type=float, default=1., help="Below 1: later fits go on from the last one, with this share of the steps")
    p.add_argument("--rounds", type=int, default=3, help="Turns of real episodes, model fit and actor training")
    p.add_argument("--members", type=int, default=1, help="World models that imagine episodes")
    p.add_argument("--tests", type=int, default=200)
    p.add_argument("--test-seed", type=int, default=20261226)
    p.add_argument("--split", choices=("test", "dev"), default="test")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("results/neural"))
    a = p.parse_args(argv)
    jobs = [(dict(task=t, episodes=a.episodes, updates=a.updates, steps=a.steps, members=a.members, batch=a.batch, lr=a.lr, refit=a.refit, rounds=a.rounds, tests=a.tests, test_seed=a.test_seed, split=a.split),
             s, str(a.out/t/f"s{s}")) for t in a.tasks for s in a.seeds]
    with ProcessPoolExecutor(a.workers) as pool:
        for f in [pool.submit(run_seed, j) for j in jobs]:
            print("finished", f.result(), flush=True)


if __name__ == "__main__":
    main()
