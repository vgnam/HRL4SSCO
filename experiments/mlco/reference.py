#!/usr/bin/env python
"""Cost of the anticipative policy (all 10 test demands known) on the generated DSIRP instances: python reference.py <out.csv> <workers>"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import mlco


def one(a):
    n, i, seed = a
    env = mlco.environments(n)[i]
    inst = mlco.Instance(env.d)
    plan, cost = inst.irp(env.inv, env.real, 1500, seed)
    for t in range(10):                                    # the price the environment gives to the plan
        env.observe()
    days = [env.step(plan[:, t]) for t in range(10)]
    return n, i, inst.name, seed, cost, sum(d['cost'] for d in days)


if __name__ == '__main__':
    jobs = [(n, i, s) for n in (20, 50) for s in (1, 2, 3) for i in range(30)]
    with ProcessPoolExecutor(int(sys.argv[2])) as ex, open(sys.argv[1], 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['n', 'index', 'instance', 'search_seed', 'cost', 'env_cost'])
        rows = []
        for r in ex.map(one, jobs):
            w.writerow(r), f.flush(), rows.append(r)
    for n in (20, 50):
        c = np.array([[min(r[5] for r in rows if r[:2] == (n, i))] + [r[5] for r in rows if r[:2] == (n, i)] for i in range(30)])
        print(n, 'customers: anticipative', c[:, 0].mean().round(1), 'single searches', c[:, 1:].mean(0).round(1), 'by family', c[:, 0].reshape(3, 10).mean(1).round(0))
