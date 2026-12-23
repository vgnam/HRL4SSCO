"""Learned value model for AIM: a small recurrent GNN that predicts, for every inactive
node, the expected marginal coverage of seeding it now (given today's earlier picks).

Labels come from the exact scenario sampler in prophet_unlearned.py. The model sees raw
node features only: status, today's picks, degrees, edge probabilities, time and budget.

  gen    sample training states and label them
  train  fit the GNN
  eval   play test episodes with the model picking nodes, one pass a day or one pass a pick
"""
import argparse
import csv
import json
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from prophet_unlearned import Sim, budget_today, hop_gain, instance, sample_scenarios

F = 9
HERE = Path(__file__).parent


# ---------------------------------------------------------------- data
def gen_episode(task):
    n, T, K, Mlab, gseed, eseed = task
    inst = instance(n, gseed, eseed)
    sim = Sim(inst, T, K)
    rng = np.random.default_rng([eseed, 99])
    u = rng.random()
    mode = 'average' if u < .6 else 'static' if u < .8 else 'random'
    plan = rng.multinomial(K, np.ones(T) / T)
    S, C, TR, KR, Y = [], [], [], [], []
    for t in range(T):
        t_r = T - t
        if mode == 'random':
            b = sim.budget_r if t_r == 1 else min(sim.budget_r, int(plan[t]))
        else:
            b = budget_today(mode, t_r, sim.budget_r, T, K)
        cands = [v for v in range(n) if sim.status[v] == 0]
        b = min(b, len(cands))
        chosen = []
        if b:
            reaches, bases = sample_scenarios(inst, sim.status, t_r, Mlab, rng)
            cov = list(bases)
            lab = set(range(b)) if b <= 6 else \
                {0} | set(rng.choice(np.arange(1, b), 5, replace=False).tolist())
            st = np.array(sim.status, dtype=np.uint8)
            for i in range(b):
                taken = set(chosen)
                if i in lab:
                    y = np.full(n, -1.0, np.float32)
                    for v in cands:
                        if v not in taken:
                            y[v] = sum((reaches[j][v] & ~cov[j]).bit_count()
                                       for j in range(Mlab)) / Mlab
                    cm = np.zeros(n, bool)
                    cm[chosen] = True
                    S.append(st), C.append(cm), TR.append(t_r), KR.append(sim.budget_r)
                    Y.append(y)
                    order = np.argsort(-y, kind='stable')
                    v = int(order[0])
                    if rng.random() < .15:                 # explore near the top
                        alt = int(order[rng.integers(0, 20)])
                        v = alt if y[alt] >= 0 else v
                else:
                    g, inact = hop_gain(inst, sim.status, t_r, chosen)
                    g = np.where(inact, g, -1.0)
                    g[chosen] = -1.0
                    v = int(np.argmax(g))
                chosen.append(v)
                for j in range(Mlab):
                    cov[j] |= reaches[j][v]
        sim.budget_r -= len(chosen)
        sim.step(chosen)
    return dict(gseed=gseed, n=n, src=inst.src.astype(np.int16), dst=inst.dst.astype(np.int16),
                indeg=np.array(inst.indeg, np.int16), status=np.stack(S), chosen=np.stack(C),
                tr=np.array(TR, np.int16), kr=np.array(KR, np.int16),
                y=np.stack(Y).astype(np.float16))


def gen(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, base, count in (('train', 720000, args.train), ('val', 730000, args.val)):
        tasks = [(args.n, args.T, args.K, args.Mlab, base + i, base + 100000 + i)
                 for i in range(count)]
        start, eps = time.perf_counter(), []
        with Pool(args.procs) as pool:
            for k, ep in enumerate(pool.imap_unordered(gen_episode, tasks, chunksize=2)):
                eps.append(ep)
                if (k + 1) % max(1, count // 5) == 0:
                    print(f'  [{name}] {k + 1}/{count} episodes, '
                          f'{time.perf_counter() - start:.0f}s', flush=True)
        eps.sort(key=lambda e: e['gseed'])
        with (out / f'{name}.pkl').open('wb') as f:
            pickle.dump(eps, f, protocol=4)
        print(name, len(eps), 'episodes,', sum(len(e['tr']) for e in eps), 'labelled states',
              flush=True)


class Data:
    def __init__(self, episodes, T, K, dev):
        self.T, self.K, self.dev = T, K, dev
        self.n = n = episodes[0]['n']
        emax = max(len(e['src']) for e in episodes)
        ne = len(episodes)
        src = torch.zeros(ne, emax, dtype=torch.long)
        dst = torch.zeros(ne, emax, dtype=torch.long)
        ev = torch.zeros(ne, emax, dtype=torch.bool)
        indeg = torch.zeros(ne, n)
        outdeg = torch.zeros(ne, n)
        for i, e in enumerate(episodes):
            m = len(e['src'])
            src[i, :m] = torch.from_numpy(e['src'].astype(np.int64))
            dst[i, :m] = torch.from_numpy(e['dst'].astype(np.int64))
            ev[i, :m] = True
            indeg[i] = torch.from_numpy(e['indeg'].astype(np.float32))
            outdeg[i] = torch.bincount(src[i, :m], minlength=n).float()
        self.src, self.dst, self.ev = src.to(dev), dst.to(dev), ev.to(dev)
        self.indeg, self.outdeg = indeg.to(dev), outdeg.to(dev)
        self.pin = torch.where(self.indeg > 0, 1 / self.indeg.clamp(min=1), torch.zeros(()).to(dev))
        cat = lambda k, dt: torch.from_numpy(np.concatenate([e[k] for e in episodes]).astype(dt))
        self.ep = torch.cat([torch.full((len(e['tr']),), i, dtype=torch.long)
                             for i, e in enumerate(episodes)]).to(dev)
        self.status = cat('status', np.int64).to(dev)
        self.chosen = cat('chosen', np.float32).to(dev)
        self.tr = cat('tr', np.float32).to(dev)
        self.kr = cat('kr', np.float32).to(dev)
        self.y = cat('y', np.float32).to(dev)
        self.size = len(self.ep)

    def batch(self, idx):
        n, B = self.n, len(idx)
        ep, st = self.ep[idx], self.status[idx]
        ones = torch.ones(B, n, device=self.dev)
        x = torch.stack([(st == 0).float(), (st == 1).float(), (st == 2).float(),
                         self.chosen[idx], self.indeg[ep] / 10, self.outdeg[ep] / 10,
                         self.pin[ep], ones * (self.tr[idx] / self.T)[:, None],
                         ones * (self.kr[idx] / self.K)[:, None]], -1).view(B * n, F)
        src, dst = self.src[ep], self.dst[ep]
        valid = self.ev[ep] & (st.gather(1, src) != 2) & (st.gather(1, dst) == 0)
        off = (torch.arange(B, device=self.dev) * n)[:, None]
        p = self.pin[ep].gather(1, dst)[valid]
        y = self.y[idx].view(-1)
        return x, (src + off)[valid], (dst + off)[valid], p, y, y >= 0


# ---------------------------------------------------------------- model
class ValueGNN(nn.Module):
    """Weight-tied message passing along live-edge probabilities, both directions."""

    def __init__(self, d=64, L=10):
        super().__init__()
        self.L = L
        self.enc = nn.Sequential(nn.Linear(F, d), nn.ReLU(), nn.Linear(d, d))
        self.fwd, self.bwd = nn.Linear(d, d), nn.Linear(d, d)
        self.gru = nn.GRUCell(2 * d + F, d)
        self.out = nn.Sequential(nn.Linear(d + F, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, x, src, dst, p):
        h = self.enc(x)
        w = p[:, None]
        for _ in range(self.L):
            from_succ = torch.zeros_like(h).index_add_(0, src, w * self.fwd(h)[dst])
            from_pred = torch.zeros_like(h).index_add_(0, dst, w * self.bwd(h)[src])
            h = self.gru(torch.cat([from_succ, from_pred, x], 1), h)
        return self.out(torch.cat([h, x], 1)).squeeze(1)


@torch.no_grad()
def evaluate(model, data, bs=64):
    model.eval()
    se, cnt, ratio = 0.0, 0, []
    for i in range(0, data.size, bs):
        idx = torch.arange(i, min(i + bs, data.size), device=data.dev)
        x, src, dst, p, y, m = data.batch(idx)
        pred = model(x, src, dst, p)
        se += float(((pred - y)[m] ** 2).sum())
        cnt += int(m.sum())
        pm = torch.where(m, pred, torch.full_like(pred, -1e9)).view(len(idx), -1)
        ym = y.view(len(idx), -1)
        pick = ym.gather(1, pm.argmax(1, keepdim=True)).squeeze(1)
        ratio += (pick / ym.max(1).values.clamp(min=1e-6)).tolist()
    return se / cnt, float(np.mean(ratio))


def train(args):
    dev = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    root = Path(args.out)
    tr = Data(pickle.load((root / 'train.pkl').open('rb')), args.T, args.K, dev)
    va = Data(pickle.load((root / 'val.pkl').open('rb')), args.T, args.K, dev)
    model = ValueGNN(args.d, args.L).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (tr.size // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=.05)
    print(f'train {tr.size} states, val {va.size}, device {dev}, '
          f'{sum(p.numel() for p in model.parameters())} parameters', flush=True)
    start, log = time.perf_counter(), []
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(tr.size, device=dev)
        tot, nb = 0.0, 0
        for i in range(0, tr.size - args.bs + 1, args.bs):
            x, src, dst, p, y, m = tr.batch(perm[i:i + args.bs])
            loss = ((model(x, src, dst, p) - y)[m] ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot, nb = tot + loss.item(), nb + 1
        mse, ratio = evaluate(model, va)
        row = dict(epoch=epoch, train_mse=tot / nb, val_mse=mse, val_top1_ratio=ratio,
                   seconds=time.perf_counter() - start)
        log.append(row)
        print(json.dumps(row), flush=True)
    torch.save(dict(state=model.state_dict(), d=args.d, L=args.L, T=args.T, K=args.K),
               root / 'model.pt')
    (root / 'train_log.json').write_text(json.dumps(log, indent=2))


# ---------------------------------------------------------------- play
class Player:
    def __init__(self, model, inst, T, K):
        self.model, self.T, self.K, self.n = model, T, K, inst.n
        self.src = torch.from_numpy(inst.src)
        self.dst = torch.from_numpy(inst.dst)
        indeg = torch.tensor(inst.indeg, dtype=torch.float32)
        self.indeg = indeg / 10
        self.outdeg = torch.bincount(self.src, minlength=inst.n).float() / 10
        self.pin = torch.where(indeg > 0, 1 / indeg.clamp(min=1), torch.zeros(()))

    @torch.no_grad()
    def scores(self, status, chosen, t_r, k_r):
        st = torch.tensor(status)
        cm = torch.zeros(self.n)
        cm[chosen] = 1.0
        ones = torch.ones(self.n)
        x = torch.stack([(st == 0).float(), (st == 1).float(), (st == 2).float(), cm,
                         self.indeg, self.outdeg, self.pin, ones * t_r / self.T,
                         ones * k_r / self.K], -1)
        valid = (st[self.src] != 2) & (st[self.dst] == 0)
        src, dst = self.src[valid], self.dst[valid]
        pred = self.model(x, src, dst, self.pin[dst])
        pred[st != 0] = -1e9
        pred[chosen] = -1e9
        return pred

    def act(self, status, t_r, k_r, b, ar):
        b = min(b, sum(s == 0 for s in status))
        if not ar:
            return torch.topk(self.scores(status, [], t_r, k_r), b).indices.tolist()
        chosen = []
        for _ in range(b):
            chosen.append(int(self.scores(status, chosen, t_r, k_r).argmax()))
        return chosen


def play(args):
    torch.set_num_threads(args.threads)
    root = Path(args.out)
    ck = torch.load(root / 'model.pt', map_location='cpu')
    model = ValueGNN(ck['d'], ck['L'])
    model.load_state_dict(ck['state'])
    model.eval()
    n, T, K = args.n, args.T, args.K
    rows = []
    for sched in args.schedules.split(','):
        for ar in (True, False):
            name = f'{sched}-gnn-{"ar" if ar else "top"}'
            spreads, secs, nd = [], 0.0, 0
            for i in range(args.test):
                g, e = 700000 + i, 800000 + i
                inst = instance(n, g, e)
                sim, pl = Sim(inst, T, K), Player(model, inst, T, K)
                total, acts = 0, []
                for t in range(T):
                    b = budget_today(sched, T - t, sim.budget_r, T, K)
                    start = time.perf_counter()
                    a = pl.act(sim.status, T - t, sim.budget_r, b, ar) if b else []
                    secs += time.perf_counter() - start
                    nd += 1
                    sim.budget_r -= len(a)
                    total += sim.step(a)
                    acts.append(a)
                spreads.append(total)
                rows.append([name, g, e, total, json.dumps(acts)])
            x = np.array(spreads, float)
            print(f'  {name:24s} {x.mean():7.2f} +- {x.std(ddof=1) / len(x) ** .5:4.2f}   '
                  f'{1000 * secs / nd:6.2f} ms per decision', flush=True)
    tag = f'play_n{n}_K{K}.csv'
    with (root / tag).open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['policy', 'graph_seed', 'edge_seed', 'spread', 'actions'])
        w.writerows(rows)
    print('wrote', root / tag, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['gen', 'train', 'eval'])
    ap.add_argument('--n', type=int, default=500)
    ap.add_argument('--K', type=int, default=50)
    ap.add_argument('--T', type=int, default=10)
    ap.add_argument('--Mlab', type=int, default=64)
    ap.add_argument('--train', type=int, default=1200)
    ap.add_argument('--val', type=int, default=60)
    ap.add_argument('--test', type=int, default=100)
    ap.add_argument('--procs', type=int, default=10)
    ap.add_argument('--out', default=str(HERE / 'runs_prophet' / 'value_gnn'))
    ap.add_argument('--d', type=int, default=64)
    ap.add_argument('--L', type=int, default=10)
    ap.add_argument('--bs', type=int, default=48)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--schedules', default='average')
    args = ap.parse_args()
    dict(gen=gen, train=train, eval=play)[args.cmd](args)


if __name__ == '__main__':
    main()
