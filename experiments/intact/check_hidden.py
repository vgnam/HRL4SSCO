"""Checks of hidden.py: same episodes as foresight.py when nothing is hidden; exact posterior; likelihood against simulation."""
import numpy as np
import foresight as F
import hidden as H

a = dict(graphs='test', n_test=15, n=200)
for sched in ('even', 'static:2', 'nonad') if __name__ == '__main__' else ():
    for i, (_, g, live) in enumerate(F.worlds(a)):
        seed = 1 + 10_000_000 * i
        old = F.episode(F.Net(200, list(g.edges())), live, F.Policy(sched), 10, 20, seed)['score']
        net = H.Net(200, list(g.edges()))
        p = (1 / net.indeg[net.dst])[None].astype(np.float64)
        on = np.array([v in set(live[u]) for u, v in zip(net.src, net.dst)])
        new = H.episode(net, p[0], np.where(on, -1.0, 2.0), 'truth', sched, 10, 20, seed, p)
        assert old == new, (sched, i, old, new)
print('same scores as foresight.py on 45 episodes')

# likelihood of a round = frequency in simulation (tiny graph, two sender groups)
rng = np.random.default_rng(0)
net = H.Net(4, [(0, 2), (1, 2), (1, 3), (0, 3)])
grp = net.src.copy()
z = np.array([-.3, .4])
p = H.all_probs(1, z[None], grp, np.zeros((4, 1)))[0]
before, now = np.zeros(4, int), np.array([True, True, False, False])
for want in ((0, 0), (1, 0), (0, 1), (1, 1)):
    c = rng.random((400000, 4)) < p
    hit = np.stack([(c & (net.dst == v)).any(1) for v in (2, 3)], 1)
    freq = (hit == np.array(want)).all(1).mean()
    ll = np.exp(H.history_loglik(1, z, grp, np.zeros((4, 1)), np.arange(4), np.array([0, 2, 4]), np.array(want) == 1, np.empty(4)))
    assert abs(freq - ll) < .004, (want, freq, ll)
print('likelihood matches simulation')

# the posterior is calibrated: the rank of the truth among the posterior draws is uniform, for the mean edge probability and one edge
def job(args):
    dyn, i = args
    net, truth, coins, P, seen = H.world(dyn, 9_000_000, i, 200, 2)
    post = H.Posterior(dyn, net, seen, i)
    H.episode(net, truth[0], coins, 'bayes', 'even', 10, 20, 5 + i, post=post, per=10)
    Q, e = post.probs(), i % len(net.src)
    r = np.random.default_rng(i)
    rank = lambda q, t: ((q < t).sum() + r.random() * (q == t).sum()) / len(q)
    prior = H.draw(dyn, net, seen, r, 256)
    err = lambda q: np.abs(q.mean(0) - truth[0]).mean()
    return dyn, rank(Q.mean(1), truth.mean()), rank(Q[:, e], truth[0, e]), err(Q), err(prior)

if __name__ == '__main__':
    from multiprocessing import Pool
    N = 300
    with Pool(8) as pool:
        res = pool.map(job, [(d, i) for d in H.DIM for i in range(N)], chunksize=10)
    for d in H.DIM:
        x = np.array([r[1:] for r in res if r[0] == d])
        ks = [np.abs(np.sort(x[:, j]) - (np.arange(N) + .5) / N).max() for j in (0, 1)]
        print(f'{d:9s} KS mean {ks[0]:.3f} one edge {ks[1]:.3f} (5% limit {1.36 / N ** .5:.3f}); mean error of p: prior {x[:, 3].mean():.3f} -> after the episode {x[:, 2].mean():.3f}')
