"""World model for hidden AIM: a few kinds of groups, learned from played episodes.

Every group is of one hidden kind k. A kind is two learned curves over the number e of active
neighbors: p_k(e), the chance to adopt today, and q_k(e), the chance that a bought report says
"ready". Given the curves, the belief over the kind of a group follows from Bayes' rule.

The model is told the structure (people of a group share one law, which depends on e) and
nothing else: no thresholds, no chances, no number of laws, no report error.
"""
import numpy as np

BINS = 10                                   # exposures 0..8 and "9 or more"


def bins(e):
    return np.minimum(e, BINS-1)


def counts(group, groups, rec):
    """Public evidence of one day per group and exposure: trials, adoptions, reports, yes-reports."""
    out, b, w = np.zeros((4, groups, BINS)), bins(rec.exposure), rec.waiting
    np.add.at(out[0], (group[w], b[w]), 1)
    hit = w & rec.adopted
    np.add.at(out[1], (group[hit], b[hit]), 1)
    if rec.report:
        ids, z = np.array(list(rec.report)), np.array(list(rec.report.values()))
        np.add.at(out[2], (group[ids], b[ids]), 1)
        np.add.at(out[3], (group[ids], b[ids]), z)
    return out


class WorldModel:
    def __init__(self, kinds=12):
        self.kinds = kinds
        self.prior = np.full(kinds, 1/kinds)
        self.p = np.full((kinds, BINS), .1)
        self.q = np.full((kinds, BINS), .5)
        self._logs()

    def _logs(self):
        p, q = self.p.clip(1e-5, 1-1e-5), self.q.clip(1e-3, 1-1e-3)
        self.lp, self.l1p, self.lq, self.l1q = np.log(p), np.log(1-p), np.log(q), np.log(1-q)

    def loglik(self, c):
        """Evidence of each kind, for counts of shape (4, groups, BINS)."""
        n, h, m, y = c
        return h @ self.lp.T+(n-h) @ self.l1p.T+y @ self.lq.T+(m-y) @ self.l1q.T

    def belief(self, c):
        s = np.log(self.prior+1e-12)+self.loglik(c)
        s = np.exp(s-s.max(1, keepdims=True))
        return s/s.sum(1, keepdims=True)

    def fit(self, data, seed=0, starts=6, rounds=150, strength=2.):
        """EM on the counts of whole episodes. data has shape (4, samples, BINS), one sample a group."""
        rng, best = np.random.default_rng(seed), None
        n, h, m, y = data
        # Curves that were never tried shrink to the average group, not to a constant.
        p0, q0 = (h.sum(0)+.1)/(n.sum(0)+1), (y.sum(0)+.5)/(m.sum(0)+1)
        rate = (h+strength*p0)/(n+strength)
        for _ in range(starts):
            # Start from groups that differ from the ones already picked.
            pick = [int(rng.integers(len(rate)))]
            far = np.full(len(rate), np.inf)
            for _ in range(self.kinds-1):
                far = np.minimum(far, ((np.sqrt(rate)-np.sqrt(rate[pick[-1]]))**2).sum(1))
                pick.append(int(rng.choice(len(rate), p=far/far.sum())))
            self.p, self.prior = rate[pick].copy(), np.full(self.kinds, 1/self.kinds)
            self.q = np.tile(q0, (self.kinds, 1))
            self._logs()
            old = -np.inf
            for _ in range(rounds):
                s = np.log(self.prior+1e-12)+self.loglik(data)
                top = s.max(1, keepdims=True)
                total = float((top[:, 0]+np.log(np.exp(s-top).sum(1))).sum())
                r = np.exp(s-top)
                r /= r.sum(1, keepdims=True)
                self.prior = (r.sum(0)+.1)/(len(r)+.1*self.kinds)
                self.p = (r.T @ h+strength*p0)/(r.T @ n+strength)
                self.q = (r.T @ y+strength*q0)/(r.T @ m+strength)
                self._logs()
                if total-old < 1e-3:
                    break
                old = total
            if best is None or total > best[0]:
                best = total, self.prior, self.p, self.q
        _, self.prior, self.p, self.q = best
        self._logs()
        return best[0]/max(1, n.sum())

    def state(self):
        return dict(prior=self.prior.tolist(), p=self.p.tolist(), q=self.q.tolist())

    @classmethod
    def load(cls, state):
        out = cls(len(state["prior"]))
        out.prior, out.p, out.q = (np.array(state[k]) for k in ("prior", "p", "q"))
        out._logs()
        return out
