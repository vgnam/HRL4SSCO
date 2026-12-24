"""Actor-critic in a learned world model, for routing, stock and treatment (worlds.py).

The same method as aim_dream.py, whose actor heads, critic and PPO are used as they are:
real episodes only fit the model, all policy updates use imagined episodes, the critic may see the
hidden law that the model drew, and the best of three actors in imagination is kept.
Per problem only the model, the features and the decoder differ. The sizes are multiples of the
even daily pace, because these problems pay out every day.

dream    the method
no-buy   the same actor, never buys a report
even     no learned policy: the model, its first intent and the even daily pace
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch

from . import aim_reserve as old
from .aim_dream import PPO, WATCH, Actor, Critic
from .aim_learn import prepare, seeds, write
from .check import play as bayes
from .problems import TASKS, start
from .worlds import WORLDS
from .ws_option import references

PACES = np.array([0, .5, .75, 1, 1.35, 2, 3.5, 100])
CONDITIONS = ("dream", "no-buy", "even")
SHARED, SECRET = 4+8, 4


def features(w):
    cfg, env = w.cfg, w.env
    cash = float(env.remaining)
    return np.array([env.days_left/cfg.days, 1/env.days_left, cash/cfg.budget, cash/env.days_left/cfg.budget*cfg.days/3, *w.summary()],
                    np.float32)


def watch(w, sites, most):
    """The sites whose reports cover the most doubt."""
    left, out = w.doubt.copy(), []
    for _ in range(most):
        gain = w.cover[sites] @ left
        gain[[sites.index(i) for i in out]] = -1
        i = sites[int(gain.argmax())]
        out.append(i)
        left[w.cover[i]] = 0
    return out


@torch.no_grad()
def choose(w, actor, rng=None, mode="dream"):
    env, cfg, x = w.env, w.cfg, features(w)
    cash, days = float(env.remaining), env.days_left
    if mode == "even":
        c = z = m = 0
        money = min(cash, max(cash/days, cfg.min_cost))
    else:
        first = actor(torch.from_numpy(x)[None])[1]
        prob = first.softmax(1)[0].double().numpy()
        prob /= prob.sum()
        c = int(rng.choice(len(prob), p=prob)) if rng is not None else int((prob.cumsum() < .5).sum())
        _, two, three = actor(torch.from_numpy(x)[None], torch.tensor([c]))
        pick = lambda logit: int(torch.multinomial(logit.softmax(1), 1)) if rng is not None else int(logit.argmax())
        z, m = pick(two), pick(three)
        # At least one intervention unless the size is zero.
        money = min(cash, max(PACES[c]*cash/days, cfg.min_cost)) if c else 0.
        if cfg.min_cost == 1 and 0 < c < len(PACES)-1:
            money = float(round(money))                     # unit costs: round the pace, do not cut it
    action = w.decode(min(money, cash), z) if money >= cfg.min_cost else []
    sites = w.sites(action)
    most = 0
    if sites and days > 1:
        most = max(0, min(len(sites), int((cash-float(env.cost(action))-cfg.min_cost+1e-9)/cfg.price)))
    count = 0 if mode in ("no-buy", "even") else min(int(np.ceil(WATCH[m]*len(sites))), most)
    return action, watch(w, sites, count) if count else [], (x, c, z, m, bool(sites), most > 0)


def play(World, learned, env, actor, rng=None, mode="dream", keep=False):
    """An episode on `env`, real or imagined. The belief uses the learned numbers and public records only."""
    w, steps, total, bought, spent, records = World(learned, env), [], 0., 0, [], []
    while env.days_left:
        cash = float(env.remaining)
        action, monitors, choice = choose(w, actor, rng, mode)
        if keep:
            steps.append([choice, np.array([*choice[0], *World.secret(env)], np.float32), 0.])
        rec, reward, done = env.step(action, monitors)
        if not done:
            w.update(rec)
        total += reward
        bought += len(monitors)
        spent.append(cash-float(env.remaining))
        records.append(rec)
        if keep:
            steps[-1][2] = reward
    return dict(total=total, bought=bought, spent=spent, steps=steps, records=records, world=w)


def sample(task, World, cfg, env, records):
    """What the model learns from one real episode."""
    if task.startswith("rpp"):
        w = World(cfg, env)                                  # only its bookkeeping of last seen prices is used
        for r in records:
            w.update(r)
        return env.group, w.log
    return (env.group, records) if task.startswith("stock") else (env.group, env.adj, records)


def random_episode(task, seed, rng):
    """Random spending around the even pace, half rule and half random elements, random reports."""
    p, records, buying, noise = start(task, seed), [], rng.random() < .5, rng.random()
    while p.env.days_left:
        cash = float(p.env.remaining)
        left, picks = min(cash, rng.exponential(1.2)*cash/p.env.days_left+p.cfg.min_cost*(rng.random() < .5)), []
        rule = p.rule(int(left), None) if int(left) else []
        while True:
            ok = p.costs(picks) <= left+1e-9
            if not ok.any():
                break
            v = next((i for i in rule if ok[i] and (i not in picks or p.maxed > 1)), None) if rng.random() > noise else None
            v = int(rng.choice(np.flatnonzero(ok))) if v is None else v
            left -= p.costs(picks)[v]
            picks.append(v)
        sites = list(dict.fromkeys(picks))
        most = min(len(sites), int((float(p.env.remaining)-float(p.env.cost(p.action(picks))))/p.cfg.price+1e-9)) if buying else 0
        records.append(p.step(picks, sites[:int(rng.integers(most+1))])[0])
    return records


def nets(World):
    return lambda: (Actor(features=SHARED, sizes=len(PACES), intents=len(World.intents)), Critic(features=SHARED+SECRET))


def train(task, seed, episodes=300, updates=150, runs=3, log=None):
    cfg, World = TASKS[task], WORLDS[task.split("-")[0]]
    rng, ids = np.random.default_rng([seed, 40]), seeds(seed, "train", episodes)
    fresh = lambda s: World.Env(cfg, s)
    bases, data, trace = [], [], []
    ppo = PPO(1000*seed, 2*(updates//3), nets=nets(World))

    def improve(agent, learned, count):
        imagine = lambda base, s: play(World, learned, World.dream(learned, base, np.random.default_rng(s)), agent.actor, agent.rng, keep=True)
        return [round(agent.update(learned, bases, None, imagine), 2) for _ in range(count)]
    for part in range(3):
        for s in ids[part*episodes//3:(part+1)*episodes//3]:
            records = random_episode(task, s, rng) if part == 0 else play(World, learned, fresh(s), ppo.actor, rng)["records"]
            bases.append(fresh(s))
            data.append(sample(task, World, cfg, bases[-1], records))
        learned = World.fit(cfg, data, seed)
        if log:
            log("model", part, learned)
        if part < 2:
            improve(ppo, learned, updates//3)
    actors, scores = [], []
    for r in range(runs):
        agent = PPO(1000*seed+r+1, updates, nets=nets(World))
        trace.append(improve(agent, learned, updates))
        actors.append(agent.actor.eval())
        check = np.random.default_rng([seed, 41])
        scores.append(float(np.mean([play(World, learned, World.dream(learned, bases[check.integers(len(bases))], np.random.default_rng([seed, 42, i])),
                                          agent.actor)["total"] for i in range(300)])))
        if log:
            log("actor", trace[-1][::15], scores[-1])
    best = int(np.argmax(scores))
    return learned, actors[best], dict(imagined=trace, scores=scores, best=best, model=asdict(learned))


def run_seed(job):
    meta, seed, folder = job
    torch.set_num_threads(1)
    folder, task = Path(folder), meta["task"]
    cfg, World = TASKS[task], WORLDS[task.split("-")[0]]
    prepare(folder, meta)
    if not (folder/"actor.pt").exists():
        _, actor, info = train(task, seed, meta["episodes"], meta["updates"])
        (folder/"fit.json").write_text(json.dumps(info, indent=1), encoding="utf8")
        torch.save(actor.state_dict(), folder/"actor.pt")
    model = json.loads((folder/"fit.json").read_text())["model"]
    deep = lambda x: tuple(map(deep, x)) if isinstance(x, list) else x
    learned = replace(cfg, **{k: deep(v) for k, v in model.items()})
    actor = nets(World)()[0]
    actor.load_state_dict(torch.load(folder/"actor.pt", weights_only=True))
    if not (folder/"test.csv").exists():
        rows = []
        for i, s in enumerate(seeds(meta["test_seed"], meta["split"], meta["tests"])):
            for name, total in references(task, s).items():
                rows.append(dict(episode=i, method=name, reward=total, monitors=0, spent=""))
            if not task.startswith("rpp"):                  # exact filter that knows the family, even pace
                rows.append(dict(episode=i, method="bayes-even", reward=bayes(task.split("-")[0], cfg, s, "keep")[0], monitors=0, spent=""))
            for c in CONDITIONS:
                r = play(World, learned, World.Env(cfg, s), actor, mode=c)
                rows.append(dict(episode=i, method=c, reward=r["total"], monitors=r["bought"], spent=" ".join(f"{b:g}" for b in r["spent"])))
        write(folder/"test.csv", rows)
    return folder


def main(argv=None):
    names = [t for t in TASKS if not t.startswith("aim")]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tasks", nargs="+", choices=names, default=names)
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104, 105])
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--updates", type=int, default=150)
    p.add_argument("--tests", type=int, default=200)
    p.add_argument("--test-seed", type=int, default=20261226)
    p.add_argument("--split", choices=("test", "dev"), default="test")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("results/dream"))
    a = p.parse_args(argv)
    jobs = [(dict(task=t, episodes=a.episodes, updates=a.updates, tests=a.tests, test_seed=a.test_seed, split=a.split), s,
             str(a.out/t/f"s{s}")) for t in a.tasks for s in a.seeds]
    with ProcessPoolExecutor(a.workers) as pool:
        for f in [pool.submit(run_seed, j) for j in jobs]:
            print("finished", f.result(), flush=True)
    for t in a.tasks:
        old.report(a.out, [t], against="average-"+{"r": "insert", "s": "sales", "t": "cases"}[t[0]])


if __name__ == "__main__":
    main()
