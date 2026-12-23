"""INTACT: actionable intents learned from many possible futures.  Problem-independent part.

Training (one iteration; `train` repeats it on the states the current policy visits):

  1. Prophet teacher.  At a state, sample M futures from what is known now, solve each in hindsight
     and keep the decision for the current period.  Every such decision A, cut to several sizes b,
     is turned into an intent z = (b, g) with g = E(s, A), the effect of A computed from present
     information only.  Consensus C(z) is a kernel density of z among the M Prophet intents.
  2. Direct decoder  pi(A | s, z).  Trained on every decision known to realise z (other Prophet
     decisions and verified swaps), so that any element that still leads to a realisation is a
     correct choice (multi-positive loss), plus a margin loss between conflicting intents of the
     same size at the same state.
  3. Intent planner  p(b | s) p(g | s, b)  (masked softmax and a mixture density).  Each candidate
     intent is decoded and the decoded action is played on L fresh futures, the remaining periods
     by a base policy that sees nothing in advance.  Value and consensus give the teacher
     distribution q*(z | s) the planner is fitted to.

At test time only the two networks run: the planner proposes a few intents, the decoder realises
each, the realisation is checked against its intent, and one is executed.

A problem plugs in through a `State` (see aim.py for the reference adapter):

    n, lo, hi                  elements, least and most that may be chosen now
    features() -> x, (src, dst), glob
    valid(chosen) -> bool[n]
    effect(action) -> float[d]            larger is "more of the intent" in every coordinate
    marginals(chosen) -> float[n, d]      cheap estimate of effect(chosen + [v]) - effect(chosen)
    sample_future(rng), hindsight(future) -> (order, b_star), levels(b_star, m) -> sizes to try
    base_action() -> list, rollout(action, future) -> return (higher is better)
"""
import math
import time

import numpy as np
import torch
from torch import nn

CLASSES = 64                      # budget classes; a class is b itself while hi <= CLASSES


class Cfg:
    M = 8                         # Prophet futures per state
    L = 8                         # fresh futures an intent is valued on
    CMAX = 8                      # candidate intents kept per state
    H = 1.0                       # kernel width of the consensus, in standard deviations
    LAMBDA_B = 1.0                # weight of the size term in the intent distance
    LAMBDA_C = 0.1                # weight of log-consensus against value
    TAU = 1.0                     # temperature of the teacher distribution
    EPS = 0.05                    # an intent counts as met within EPS standard deviations per coordinate
    SWAPS = 12                    # single swaps tried to find other realisations of an intent
    MIX = 3                       # mixture components of the planner
    HIDDEN = 64
    MARGIN = 1.0
    LAMBDA_CTR = 0.5
    MAX_STEPS = 64                # the decoder adds ceil(b / MAX_STEPS) elements per pass
    N_BUDGETS = 2                 # intents proposed at test time: this many sizes ...
    N_MODES = 2                   # ... times this many mixture components

    def __init__(self, **kw):
        for k, v in kw.items():
            assert hasattr(Cfg, k), k
            setattr(self, k, v)


def b_class(b, hi):
    return int(b) if hi <= CLASSES else int(round(b * CLASSES / hi))


def class_b(c, hi):
    return int(c) if hi <= CLASSES else int(round(c * hi / CLASSES))


class Norm:
    """Per-coordinate scale of the effects, from the calibration states."""

    def __init__(self, mean, std):
        self.mean, self.std = np.asarray(mean, float), np.maximum(np.asarray(std, float), 1e-6)

    def z(self, g):
        return (np.asarray(g, float) - self.mean) / self.std

    def scale(self, g):               # differences of effects: no shift
        return np.asarray(g, float) / self.std


def satisfies(g_action, g_intent, norm, eps):
    return bool(np.all(norm.scale(g_action - g_intent) >= -eps))


def jaccard_distance(sets):
    out = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            a, b = set(sets[i]), set(sets[j])
            out.append(1.0 - len(a & b) / len(a | b) if a | b else 0.0)
    return float(np.mean(out)) if out else 0.0


def effect_distance(gs, norm):
    z = np.array([norm.scale(g) for g in gs])
    out = [math.sqrt(float(np.mean((z[i] - z[j]) ** 2))) for i in range(len(z)) for j in range(i + 1, len(z))]
    return float(np.mean(out)) if out else 0.0


# ------------------------------------------------------------------------------- Prophet teacher
def propose(state, rng, cfg, norm, stats=True):
    """Stage 1 at one state.  Returns a dict: kept candidate intents with their realisations."""
    raw, votes = {}, []

    def put(action, kind):
        key = tuple(sorted(int(v) for v in action))
        if len(key) != len(action) or not state.lo <= len(key) <= state.hi:
            return None
        if key not in raw:
            raw[key] = dict(action=[int(v) for v in action], b=len(key), g=np.asarray(state.effect(list(action)), float),
                            kind=kind)
        return raw[key]

    for _ in range(cfg.M):
        order, b_star = state.hindsight(state.sample_future(rng))
        b_star = min(max(b_star, state.lo), state.hi, len(order))
        vote = put(order[:b_star], 'prophet')
        if vote is not None:
            votes.append(vote)
        for b in state.levels(b_star, len(order)):
            put(order[:b], 'level')
    base = put(state.base_action(), 'base')
    ref = put([], 'ref') if state.lo == 0 else None
    cands = list(raw.values())
    if not votes:
        votes = [c for c in (base, ref) if c is not None] or cands[:1]

    hi = max(state.hi, 1)
    z = np.array([norm.z(c['g']) for c in cands])
    zv = np.array([norm.z(c['g']) for c in votes])
    bv = np.array([c['b'] for c in votes], float)
    for c, zi in zip(cands, z):
        dist = cfg.LAMBDA_B * ((c['b'] - bv) / hi) ** 2 + ((zi - zv) ** 2).mean(axis=1)
        c['C'] = float(np.exp(-dist / (2 * cfg.H ** 2)).mean())

    # keep at most CMAX: the base and the reference, then per size class the candidate most agreed on,
    # then per size class the one farthest from it (two intents of one size are what the margin loss needs)
    kept = [c for c in (base, ref) if c is not None]
    groups = {}
    for c in cands:
        groups.setdefault(b_class(c['b'], state.hi), []).append(c)
    ranked = sorted(groups.values(), key=lambda g: -sum(c['C'] for c in g))
    firsts = []
    for g in ranked:
        g.sort(key=lambda c: -c['C'])
        firsts.append(g[0])
    seconds = []
    for g in ranked:
        if len(g) > 1:
            far = max(g[1:], key=lambda c: float(np.sum(norm.scale(c['g'] - g[0]['g']) ** 2)))
            seconds.append(far)
    for c in firsts + seconds:
        if len(kept) >= cfg.CMAX:
            break
        if not any(c is k for k in kept):
            kept.append(c)

    # other realisations of each kept intent
    for c in kept:
        pos = {tuple(sorted(o['action'])): o['action'] for o in cands
               if o['b'] == c['b'] and satisfies(o['g'], c['g'], norm, cfg.EPS)}
        if 0 < c['b'] and cfg.SWAPS:
            act = list(c['action'])
            for _ in range(cfg.SWAPS):
                if len(pos) >= 5:
                    break
                i = int(rng.integers(len(act)))
                rest = act[:i] + act[i + 1:]
                ok = np.flatnonzero(state.valid(rest))
                ok = ok[~np.isin(ok, act)]
                if not len(ok):
                    break
                new = rest + [int(ok[rng.integers(len(ok))])]
                key = tuple(sorted(new))
                if key not in pos and satisfies(np.asarray(state.effect(new), float), c['g'], norm, cfg.EPS):
                    pos[key] = new
        c['pos'] = list(pos.values())
    pairs = [(i, j) for i in range(len(kept)) for j in range(i + 1, len(kept))
             if b_class(kept[i]['b'], state.hi) == b_class(kept[j]['b'], state.hi) and min(kept[i]['b'], kept[j]['b']) > 0
             and not satisfies(kept[i]['g'], kept[j]['g'], norm, cfg.EPS)
             and not satisfies(kept[j]['g'], kept[i]['g'], norm, cfg.EPS)]

    out = dict(state=state, cands=kept, pairs=pairs, n_raw=len(cands), q=None)
    if stats and len(votes) > 1:
        # RQ1: do futures agree more on effects than on actions?  Control: random feasible actions of the same sizes
        rand = [state.random_action(v['b'], rng) for v in votes]
        rand_g = [np.asarray(state.effect(a), float) for a in rand]
        out['rq1'] = dict(action=jaccard_distance([v['action'] for v in votes]), action_rand=jaccard_distance(rand),
                          effect=effect_distance([v['g'] for v in votes], norm),
                          effect_rand=effect_distance(rand_g, norm), b=float(bv.mean()), hi=state.hi)
    return out


def value(state, actions, rng, cfg):
    """Mean return of each action on L fresh futures (the same futures for every action)."""
    futures = [state.sample_future(rng) for _ in range(cfg.L)]
    cache, rows = {}, []
    for a in actions:
        key = tuple(sorted(a))
        if key not in cache:
            cache[key] = [state.rollout(list(a), f) for f in futures]
        rows.append(cache[key])
    return np.asarray(rows, float)


def teacher_distribution(returns, consensus, cfg):
    q_mean = returns.mean(axis=1)
    best = int(q_mean.argmax())
    diff = returns - returns[best]
    se = diff.std(axis=1, ddof=1) / math.sqrt(returns.shape[1]) if returns.shape[1] > 1 else np.zeros(len(returns))
    floor = 1e-3 * (abs(q_mean[best]) + 1.0)
    zval = (q_mean - q_mean[best]) / np.maximum(se, floor)
    score = (zval + cfg.LAMBDA_C * np.log(np.asarray(consensus) + 1e-6)) / cfg.TAU
    score -= score.max()
    q = np.exp(score)
    return q / q.sum(), q_mean


# ------------------------------------------------------------------------------------- networks
class Encoder(nn.Module):
    def __init__(self, n_feat, n_glob, hidden, rounds=2):
        super().__init__()
        self.inp = nn.Linear(n_feat, hidden)
        self.own = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(rounds))
        self.nb = nn.ModuleList(nn.Linear(2 * hidden, hidden, bias=False) for _ in range(rounds))
        self.glob = nn.Linear(2 * hidden + n_glob, hidden)

    def forward(self, x, edges, glob):
        h = torch.relu(self.inp(x))
        src, dst, deg_in, deg_out = edges
        for own, nb in zip(self.own, self.nb):
            m_in = torch.zeros_like(h).index_add_(0, dst, h[src]) / deg_in
            m_out = torch.zeros_like(h).index_add_(0, src, h[dst]) / deg_out
            h = torch.relu(own(h) + nb(torch.cat([m_in, m_out], dim=1)))
        hg = torch.relu(self.glob(torch.cat([h.mean(dim=0), h.max(dim=0).values, glob])))
        return h, hg


def tensors(state, norm):
    """Network inputs.  Every element also carries its own marginal effect (present information only)."""
    x, (src, dst), glob = state.features()
    n = len(x)
    x = np.concatenate([np.asarray(x, np.float32), np.clip(norm.scale(state.marginals([])), -20, 20).astype(np.float32)], axis=1)
    src, dst = torch.as_tensor(src, dtype=torch.long), torch.as_tensor(dst, dtype=torch.long)
    deg_in = torch.zeros(n).index_add_(0, dst, torch.ones(len(dst))).clamp_(min=1).unsqueeze(1)
    deg_out = torch.zeros(n).index_add_(0, src, torch.ones(len(src))).clamp_(min=1).unsqueeze(1)
    return torch.as_tensor(x, dtype=torch.float32), (src, dst, deg_in, deg_out), torch.as_tensor(glob, dtype=torch.float32)


def anchors(state, norm):
    """For every size b: what b elements can reach at most, and what b average elements give, per coordinate.

    Both are sums of single-element marginal effects at the empty set, in the units of the intents."""
    m = np.asarray(state.marginals([]), float)
    ok = np.asarray(state.valid([]), bool)
    m = m[ok] if ok.any() else np.zeros((1, m.shape[1]))
    hi = max(int(state.hi), 0)
    top = np.vstack([np.zeros((1, m.shape[1])), np.cumsum(-np.sort(-m, axis=0), axis=0)])
    rows = np.minimum(np.arange(hi + 1), len(m))
    upper, avg = top[rows], np.arange(hi + 1)[:, None] * m.mean(axis=0)[None, :]
    out = np.concatenate([norm.z(upper), norm.z(avg)], axis=1)
    return torch.as_tensor(np.clip(out, -20, 20), dtype=torch.float32)


class Decoder(nn.Module):
    """Scores every element for the next place in the set, given what the intent still lacks."""

    def __init__(self, n_feat, n_glob, d, hidden):
        super().__init__()
        self.enc = Encoder(n_feat + d, n_glob, hidden)
        self.score = nn.Sequential(nn.Linear(2 * hidden + 5 * d + 3, hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def logits(self, h, hg, step, valid):
        z = torch.cat([h, hg.expand(len(h), -1), step], dim=1)
        out = self.score(z).squeeze(1)
        return out.masked_fill(~valid, -1e9)


def step_features(state, chosen, effect_now, g, b, norm):
    """What the decoder sees at one prefix: marginal effects, what is still missing, how tight it is."""
    valid = np.asarray(state.valid(chosen), bool)
    delta = norm.scale(state.marginals(chosen))
    resid = norm.scale(np.asarray(g, float) - effect_now)
    k = max(b - len(chosen), 1)
    d = delta.shape[1]
    if valid.any():
        dv = delta[valid]
        kk = min(k, len(dv))
        upper = np.partition(dv, len(dv) - kk, axis=0)[-kk:].sum(axis=0)
        top = dv.max(axis=0)
    else:
        upper, top = np.zeros(d), np.zeros(d)
    slack = upper - resid
    deficit = top[None, :] - delta
    n = len(delta)
    feat = np.concatenate([delta, deficit, np.maximum(deficit - slack[None, :], 0.0),
                           np.broadcast_to(slack, (n, d)), np.broadcast_to(resid, (n, d)),
                           np.full((n, 1), slack.min()), np.full((n, 1), k / max(state.hi, 1)),
                           np.full((n, 1), len(chosen) / max(b, 1))], axis=1)
    return torch.as_tensor(np.clip(feat, -20, 20), dtype=torch.float32), torch.as_tensor(valid)


@torch.no_grad()
def decode(state, b, g, decoder, norm, cfg, enc=None):
    """Greedy realisation of the intent (b, g)."""
    if enc is None:
        enc = decoder.enc(*tensors(state, norm))
    h, hg = enc
    chosen = []
    per_pass = max(1, math.ceil(b / cfg.MAX_STEPS))
    zero = np.zeros(len(norm.std))
    while len(chosen) < b:
        effect_now = np.asarray(state.effect(chosen), float) if chosen else zero
        step, valid = step_features(state, chosen, effect_now, g, b, norm)
        if not bool(valid.any()):
            break
        scores = decoder.logits(h, hg, step, valid)
        take = min(per_pass, b - len(chosen), int(valid.sum()))
        chosen += [int(v) for v in torch.topk(scores, take).indices]
    return chosen


class Planner(nn.Module):
    def __init__(self, n_feat, n_glob, d, hidden, mix):
        super().__init__()
        self.d, self.mix = d, mix
        self.enc = Encoder(n_feat + d, n_glob, hidden)
        self.budget = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, CLASSES + 1))
        self.mdn = nn.Sequential(nn.Linear(hidden + 2 + 2 * d, hidden), nn.ReLU(), nn.Linear(hidden, mix * (1 + 2 * d)))
        self.skip = nn.Linear(2 * d, d)                    # the means are corrections of what the anchors say

    def budget_logp(self, hg, mask):
        return torch.log_softmax(self.budget(hg).masked_fill(~mask, -1e9), dim=0)

    def mixture(self, hg, b, hi, scale, anchor):
        a = anchor[min(int(b), len(anchor) - 1)]
        z = torch.cat([hg, torch.tensor([b / max(hi, 1), b / scale]), a])
        out = self.mdn(z).view(self.mix, 1 + 2 * self.d)
        mu = out[:, 1:1 + self.d] + self.skip(a)[None, :]
        return torch.log_softmax(out[:, 0], dim=0), mu, out[:, 1 + self.d:].clamp(-3.0, 3.0)

    def intent_logp(self, hg, b, hi, scale, target, anchor):
        log_alpha, mu, log_sd = self.mixture(hg, b, hi, scale, anchor)
        comp = -0.5 * (((target - mu) / log_sd.exp()) ** 2).sum(dim=1) - log_sd.sum(dim=1) \
            - 0.5 * self.d * math.log(2 * math.pi)
        return torch.logsumexp(log_alpha + comp, dim=0)


def budget_mask(state):
    ok = torch.zeros(CLASSES + 1, dtype=torch.bool)
    for c in range(CLASSES + 1):
        ok[c] = state.lo <= class_b(c, state.hi) <= state.hi and (state.hi > CLASSES or c <= state.hi)
    if not ok.any():
        ok[b_class(state.hi, state.hi)] = True
    return ok


class Policy:
    """The deployed agent: planner, decoder, check, execute.  No futures are sampled."""

    def __init__(self, planner, decoder, norm, cfg, scale):
        self.planner, self.decoder, self.norm, self.cfg, self.scale = planner, decoder, norm, cfg, scale

    @torch.no_grad()
    def act(self, state, info=None):
        cfg, norm = self.cfg, self.norm
        if state.hi == 0:
            return []
        t, anchor = tensors(state, norm), anchors(state, norm)
        _, hg = self.planner.enc(*t)
        logp = self.planner.budget_logp(hg, budget_mask(state))
        proposals = []
        for c in torch.topk(logp, min(cfg.N_BUDGETS, int((logp > -1e8).sum()))).indices.tolist():
            b = min(max(class_b(c, state.hi), state.lo), state.hi)
            log_alpha, mu, _ = self.planner.mixture(hg, b, state.hi, self.scale, anchor)
            for k in torch.topk(log_alpha, min(cfg.N_MODES, len(log_alpha))).indices.tolist():
                g = mu[k].numpy().astype(float) * norm.std + norm.mean
                proposals.append((float(logp[c] + log_alpha[k]), b, g))
        enc = self.decoder.enc(*t)
        best = None
        for logprob, b, g in sorted(proposals, key=lambda p: -p[0]):
            action = decode(state, b, g, self.decoder, norm, cfg, enc)
            if not state.lo <= len(action) <= state.hi:
                continue
            got = np.asarray(state.effect(action), float) if action else np.zeros(len(norm.std))
            short = float(np.maximum(norm.scale(g - got), 0.0).sum())
            met = short <= cfg.EPS * len(g)
            key = (0, -logprob) if met else (1, short)
            if best is None or key < best[0]:
                best = (key, action, dict(b=b, short=short, met=met, logprob=logprob))
            if met:                                         # proposals are in order of planner probability
                break
        if best is None:
            return list(state.base_action())
        if info is not None:
            info.update(best[2])
        return best[1]


# ------------------------------------------------------------------------------------- fitting
def fit_decoder(decoder, data, norm, cfg, rng, steps, lr=1e-3, batch=16, say=None):
    opt = torch.optim.Adam(decoder.parameters(), lr=lr)
    items = [(s, i) for s in data for i, c in enumerate(s['cands']) if c['b'] > 0]
    pairs = [(s, i, j) for s in data for i, j in s['pairs']]
    if not items:
        return {}
    zero = np.zeros(len(norm.std))
    hist, t0 = dict(inverse=[], contrast=[], hit=[]), time.perf_counter()

    def step_logp(s, enc, prefix, g, b):
        state = s['state']
        effect_now = np.asarray(state.effect(prefix), float) if prefix else zero
        feat, valid = step_features(state, prefix, effect_now, g, b, norm)
        return torch.log_softmax(decoder.logits(enc[0], enc[1], feat, valid), dim=0), valid

    def set_logp(s, enc, action, g, b):
        """Mean log-probability of the next element of `action` at two random prefixes of a random order."""
        order = [action[i] for i in rng.permutation(len(action))]
        out = []
        for j in sorted(set(int(v) for v in rng.integers(0, len(order), size=2))):
            lp, _ = step_logp(s, enc, order[:j], g, b)
            out.append(lp[order[j]])
        return torch.stack(out).mean()

    for it in range(steps):
        loss, n_inv = 0.0, 0
        for _ in range(batch):
            s, i = items[int(rng.integers(len(items)))]
            c = s['cands'][i]
            enc = decoder.enc(*s['t'])
            pos = c['pos']
            action = pos[int(rng.integers(len(pos)))]
            order = [action[k] for k in rng.permutation(len(action))]
            j = int(rng.integers(len(order)))
            prefix = order[:j]
            good = set()
            for a in pos:                                   # every element that still leads to a realisation
                if set(prefix) <= set(a):
                    good |= set(a) - set(prefix)
            lp, valid = step_logp(s, enc, prefix, c['g'], c['b'])
            good = [v for v in good if bool(valid[v])]
            if not good:
                continue
            term = -torch.logsumexp(lp[good], dim=0)
            loss = loss + term
            n_inv += 1
            hist['inverse'].append(float(term.detach()))
            hist['hit'].append(float(int(lp.argmax()) in good))
        if pairs and cfg.LAMBDA_CTR > 0:
            for _ in range(max(1, batch // 4)):
                s, i, j = pairs[int(rng.integers(len(pairs)))]
                a, b = s['cands'][i], s['cands'][j]
                enc = decoder.enc(*s['t'])
                f_aa, f_ba = set_logp(s, enc, a['action'], a['g'], a['b']), set_logp(s, enc, b['action'], a['g'], a['b'])
                f_bb, f_ab = set_logp(s, enc, b['action'], b['g'], b['b']), set_logp(s, enc, a['action'], b['g'], b['b'])
                term = torch.relu(cfg.MARGIN - f_aa + f_ba) + torch.relu(cfg.MARGIN - f_bb + f_ab)
                loss = loss + cfg.LAMBDA_CTR * term
                hist['contrast'].append(float(term.detach()))
        if n_inv == 0:
            continue
        opt.zero_grad()
        (loss / n_inv).backward()
        nn.utils.clip_grad_norm_(decoder.parameters(), 5.0)
        opt.step()
        if say and (it + 1) % max(1, steps // 4) == 0:
            say(f'decoder step {it + 1}/{steps} ({time.perf_counter() - t0:.0f}s): inverse {np.mean(hist["inverse"][-400:]):.3f} '
                f'top-1 in a realisation {np.mean(hist["hit"][-400:]):.3f} '
                f'contrast {np.mean(hist["contrast"][-100:]) if hist["contrast"] else float("nan"):.3f}')
    return {k: float(np.mean(v[-400:])) if v else float('nan') for k, v in hist.items()}


def fit_planner(planner, data, norm, cfg, rng, steps, scale, lr=1e-3, batch=16, say=None):
    opt = torch.optim.Adam(planner.parameters(), lr=lr)
    data = [s for s in data if s['q'] is not None]
    if not data:
        return {}
    hist, t0 = [], time.perf_counter()
    for it in range(steps):
        loss = 0.0
        for _ in range(batch):
            s = data[int(rng.integers(len(data)))]
            state = s['state']
            _, hg = planner.enc(*s['t'])
            logp = planner.budget_logp(hg, s['mask'])
            term = 0.0
            for c, q in zip(s['cands'], s['q']):
                if q < 1e-4:
                    continue
                target = torch.as_tensor(norm.z(c['g']), dtype=torch.float32)
                term = term - float(q) * (logp[b_class(c['b'], state.hi)]
                                          + planner.intent_logp(hg, c['b'], state.hi, scale, target, s['anchor']))
            loss = loss + term
        opt.zero_grad()
        (loss / batch).backward()
        nn.utils.clip_grad_norm_(planner.parameters(), 5.0)
        opt.step()
        hist.append(float(loss.detach()) / batch)
        if say and (it + 1) % max(1, steps // 4) == 0:
            say(f'planner step {it + 1}/{steps} ({time.perf_counter() - t0:.0f}s): loss {np.mean(hist[-200:]):.3f}')
    return dict(planner=float(np.mean(hist[-200:])))


# ------------------------------------------------------------------------------------- training
def teacher_action(state, rng, cfg, norm):
    """The teacher used online: Prophet candidates valued on fresh futures, best one played.  Samples futures."""
    if state.hi == 0:
        return []
    s = propose(state, rng, cfg, norm, stats=False)
    returns = value(state, [c['action'] for c in s['cands']], rng, cfg)
    return s['cands'][int(returns.mean(axis=1).argmax())]['action']


def calibrate(problem, worlds, rng, cfg, episodes=2):
    """Scale of the effect coordinates: Prophet candidates at the states of a few base-policy episodes."""
    ident, gs = Norm(np.zeros(problem.d), np.ones(problem.d)), []
    for _ in range(episodes):
        world = next(worlds)
        world.reset()
        while not world.done():
            state = world.state()
            if state.hi > 0:
                s = propose(state, rng, Cfg(SWAPS=0, M=max(2, cfg.M // 2)), ident, stats=False)
                gs += [c['g'] for c in s['cands'] if c['b'] > 0]
            world.play(state.base_action())
    g = np.array(gs) if gs else np.zeros((1, problem.d))
    return Norm(g.mean(axis=0), g.std(axis=0) + 1e-6 * (1 + np.abs(g).mean(axis=0)))


def train(problem, seed, episodes, cfg, say=print, plan=(0.5, 0.25, 0.25), decoder_steps=600, planner_steps=600):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    worlds = problem.train_worlds(rng, episodes)
    norm = calibrate(problem, worlds, rng, cfg)
    say(f'effect scale: mean {np.round(norm.mean, 3).tolist()} sd {np.round(norm.std, 3).tolist()}')
    decoder = Decoder(problem.n_feat, problem.n_glob, problem.d, cfg.HIDDEN)
    planner = Planner(problem.n_feat, problem.n_glob, problem.d, cfg.HIDDEN, cfg.MIX)
    policy = Policy(planner, decoder, norm, cfg, problem.scale)
    data, log, used, start = [], [], 2, time.perf_counter()
    counts = [max(1, int(round(episodes * p))) for p in plan]
    counts[0] = max(1, counts[0] - 2)                      # the two calibration episodes
    for it, n_ep in enumerate(counts):
        new, scores = [], []
        for _ in range(n_ep):
            world = next(worlds, None)
            if world is None:
                break
            used += 1
            world.reset()
            while not world.done():
                state = world.state()
                if state.hi == 0:
                    world.play([])
                    continue
                s = propose(state, rng, cfg, norm)
                s['t'], s['mask'], s['anchor'] = tensors(state, norm), budget_mask(state), anchors(state, norm)
                new.append(s)
                u = rng.random()
                if it == 0:                                 # base policy half the time, else a random candidate
                    action = state.base_action() if u < 0.5 else s['cands'][int(rng.integers(len(s['cands'])))]['action']
                else:                                       # the current policy, with some candidates mixed in
                    action = policy.act(state) if u < 0.8 else s['cands'][int(rng.integers(len(s['cands'])))]['action']
                world.play(action)
            scores.append(world.report()['score'])
        data += new
        say(f'[{time.perf_counter() - start:7.1f}s] iteration {it}: {len(new)} states from {n_ep} episodes '
            f'(mean score while collecting {np.mean(scores):.3f}), {len(data)} in all')
        dec = fit_decoder(decoder, data, norm, cfg, rng, decoder_steps if it == 0 else decoder_steps // 2, say=say)
        met = []
        for s in new:                                       # Stage 3: value of each intent as this decoder realises it
            state = s['state']
            enc = decoder.enc(*s['t'])
            actions = []
            for c in s['cands']:
                a = decode(state, c['b'], c['g'], decoder, norm, cfg, enc) if c['b'] else []
                if len(a) != c['b']:
                    a = c['action']
                actions.append(a)
                got = np.asarray(state.effect(a), float) if a else np.zeros(problem.d)
                met.append(satisfies(got, c['g'], norm, cfg.EPS))
            returns = value(state, actions, rng, cfg)
            s['q'], s['Q'] = teacher_distribution(returns, [c['C'] for c in s['cands']], cfg)
            s['decoded'] = actions
        pl = fit_planner(planner, data, norm, cfg, rng, planner_steps if it == 0 else planner_steps // 2,
                         problem.scale, say=say)
        row = dict(iteration=it, states=len(new), episodes=n_ep, collect_score=float(np.mean(scores)),
                   intents_met_by_decoder=float(np.mean(met)) if met else float('nan'),
                   seconds=time.perf_counter() - start, **dec, **pl)
        log.append(row)
        say(f'[{time.perf_counter() - start:7.1f}s] iteration {it} done: decoder meets '
            f'{row["intents_met_by_decoder"]:.3f} of the candidate intents')
    rq1 = [s['rq1'] for s in data if 'rq1' in s]
    summary = {k: float(np.mean([r[k] for r in rq1])) for k in ('action', 'action_rand', 'effect', 'effect_rand')} if rq1 else {}
    summary['states'] = len(rq1)
    return policy, dict(iterations=log, rq1=summary, episodes_used=used, states=len(data),
                        norm=dict(mean=norm.mean.tolist(), std=norm.std.tolist()))
