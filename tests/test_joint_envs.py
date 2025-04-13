"""Joint contract, paired physics and exact filters of the two joint environments."""
from dataclasses import replace
from itertools import product
from fractions import Fraction
import unittest

import numpy as np

from JointEnvs.base import binomial_table, poisson_table
from JointEnvs.check import BASE, decide, make, play
from JointEnvs.stock import StockConfig, StockEnv, StockFilter
from JointEnvs.treatment import TreatmentConfig, TreatmentEnv, TreatmentFilter, coverage


def act(task, nodes, load=1):
    return {i: load for i in nodes} if task == "stock" else list(nodes)


class ContractTests(unittest.TestCase):
    def test_monitoring_never_changes_physics(self):
        for task, cfg in BASE.items():
            cfg = replace(cfg, budget=500)
            envs = [make(task, cfg, 5)[0] for _ in range(3)]
            for day in range(cfg.days):
                nodes = [day, day+3, day+7]
                a = envs[0].step(act(task, nodes))
                b = envs[1].step(act(task, nodes), nodes[:2])
                c = envs[2].step(act(task, nodes), nodes[:2], reveal=False)
                self.assertTrue(a[1] == b[1] == c[1])
                public = "sales" if task == "stock" else "cases"
                for x in (b, c):
                    np.testing.assert_array_equal(getattr(a[0], public), getattr(x[0], public))
                np.testing.assert_array_equal(envs[0]._level, envs[1]._level)
                self.assertEqual((a[0].report, c[0].report), ({}, {}))
                self.assertTrue(set(nodes[:2]) <= set(b[0].report))
                self.assertEqual(envs[1].remaining, envs[2].remaining)
                self.assertEqual(envs[0].remaining-envs[1].remaining,
                                 2*(day+1)*Fraction(str(cfg.price)))
            self.assertTrue(a[2])
            with self.assertRaises(RuntimeError):
                envs[0].step(act(task, []))

    def test_rejection_leaves_state_untouched(self):
        for task, cfg in BASE.items():
            env = make(task, replace(cfg, budget=3, price=.5), 1)[0]
            bad = [(act(task, [0]), [1]), (act(task, [0]), [0, 0]), (act(task, [True]), []),
                   (act(task, [-1]), []), (act(task, range(6)), [])]
            if task == "stock":
                bad += [({0: 0}, []), ({0: 5}, []), ({0: 1.5}, [])]
            else:
                bad += [([0, 0], []), ([0, 1, 2], [0])]
            for action, monitors in bad:
                with self.assertRaises(ValueError):
                    env.step(action, monitors)
                self.assertEqual((env.day, env.remaining), (0, 3))
            env.step(act(task, []))
            self.assertEqual((env.day, env.remaining), (1, 3))

    def test_policies_respect_budget(self):
        for task, cfg in BASE.items():
            for arm in ("keep", "rush", "seen", "withheld", "free", "oracle"):
                self.assertTrue(np.isfinite(play(task, cfg, 3, arm)[0]))

    def test_same_first_intervention_in_paid_arms(self):
        for task, cfg in BASE.items():
            env, filt = make(task, cfg, 9)
            first = decide(task, env, filt, 6, False)
            env, filt = make(task, cfg, 9)
            self.assertEqual(first, decide(task, env, filt, 6, False))


class StockTests(unittest.TestCase):
    def test_cost_and_censoring(self):
        cfg = StockConfig(n=6, zones=2, budget=100)
        env = StockEnv(cfg, 4)
        same = np.flatnonzero(env.zone == 0)[:2].tolist()
        other = int(np.flatnonzero(env.zone == 1)[0])
        self.assertEqual(env.cost({same[0]: 1, same[1]: 3}), 4)
        self.assertEqual(env.cost({same[0]: 1, other: 3}), 5)
        env._level[:] = 2
        rec, reward, _ = env.step({same[0]: 1, other: 4}, [same[0]])
        self.assertLessEqual(rec.sales[same[0]], 4)
        self.assertGreaterEqual(rec.report[same[0]], rec.sales[same[0]])
        self.assertEqual(rec.sales[same[1]], -1)
        self.assertEqual(reward, rec.sales[[same[0], other]].sum())

    def test_filter_matches_enumeration(self):
        cfg = StockConfig(n=4, zones=2, groups=2, budget=100, scope="store")
        env = StockEnv(cfg, 12)
        env.group = np.array([0, 0, 1, 0])
        filt, seen = StockFilter(cfg, env.group), []
        for action, monitors in (({0: 1, 1: 2}, [0]), ({0: 1, 2: 1}, []), ({1: 1}, [1])):
            seen.append(env.step(action, monitors)[0])
            filt.update(seen[-1])
        pmf = poisson_table(cfg.rates)
        law, level = np.zeros((2, 3)), np.zeros((4, 3))
        for ks in product(range(3), repeat=2):
            for zs in product(range(3), repeat=4):
                p = np.prod([cfg.mixes[ks[env.group[i]]][zs[i]] for i in range(4)])
                for rec in seen:
                    for i in np.flatnonzero(rec.crates):
                        if i in rec.report:
                            p *= pmf[zs[i], rec.report[i]]
                        elif rec.sales[i] < 4*rec.crates[i]:
                            p *= pmf[zs[i], rec.sales[i]]
                        else:
                            p *= pmf[zs[i], rec.sales[i]:].sum()
                for g in range(2):
                    law[g, ks[g]] += p
                for i in range(4):
                    level[i, zs[i]] += p
        got = filt.posterior()
        np.testing.assert_allclose(got[0], law/law.sum(1, keepdims=True), atol=1e-10)
        np.testing.assert_allclose(got[1], level/level.sum(1, keepdims=True), atol=1e-10)


    def test_zone_scope_covers_unvisited_stores(self):
        cfg = StockConfig(n=6, zones=2, budget=100, scope="zone")
        env = StockEnv(cfg, 4)
        site = 0
        rec, _, _ = env.step({site: 1}, [site])
        zone = set(np.flatnonzero(env.zone == env.zone[site]).tolist())
        self.assertEqual(set(rec.report), zone)
        filt = StockFilter(cfg, env.group)
        filt.update(rec)
        pmf = poisson_table(cfg.rates)
        for i in zone:
            np.testing.assert_allclose(filt.loglik[i], np.log(pmf[:, rec.report[i]]))
        self.assertEqual(StockEnv(cfg, 4).step({site: 1}, [site], reveal=False)[0].report, {})


class TreatmentTests(unittest.TestCase):
    def test_overlapping_teams_share_one_record(self):
        cfg = replace(TreatmentConfig(), budget=100)
        both, one = TreatmentEnv(cfg, 8), TreatmentEnv(cfg, 8)
        u = 0
        v = int(np.flatnonzero(both.adj[u])[0])
        b, o = both.step([u, v], [u, v])[0].report, one.step([u, v], [u])[0].report
        self.assertEqual(set(b), {u, v} | set(np.flatnonzero(both.adj[u] | both.adj[v])))
        self.assertTrue(set(o) < set(b))
        self.assertTrue(all(b[i] == o[i] for i in o))

    def test_filter_matches_enumeration(self):
        cfg = TreatmentConfig(n=3, days=3, groups=2, neighbors=1, budget=20)
        env = TreatmentEnv(cfg, 21)
        env.group = np.array([0, 1, 0])
        filt, seen = TreatmentFilter(cfg, env.group, env.adj), []
        for action, monitors in (([0], [0]), ([], []), ([2, 1], [2])):
            seen.append(env.step(action, monitors)[0])
            filt.update(seen[-1])
        cases = poisson_table(np.asarray(cfg.burden)*cfg.reporting)
        tests = binomial_table(cfg.survey, cfg.prevalence)
        law, joint = np.zeros((2, 3)), np.zeros((3, 3, 4))
        for ks in product(range(3), repeat=2):
            tables = []
            for i in range(3):
                k, end = ks[env.group[i]], np.zeros(4)
                for path in product(range(4), repeat=4):         # full hidden path
                    p = cfg.start[path[0]]
                    for t, rec in enumerate(seen):
                        rise = cfg.rises[k]*(1-cfg.protection*coverage(env.adj, rec.treated)[i])
                        q = 0.
                        for mid, w in (((0, cfg.cure), (path[t], 1-cfg.cure))
                                       if rec.treated[i] else ((path[t], 1.),)):
                            q += w*((path[t+1] == min(mid+1, 3))*rise+(path[t+1] == mid)*(1-rise))
                        p *= q*cases[path[t+1], rec.cases[i]]
                        if i in rec.report:
                            p *= tests[path[t+1], rec.report[i]]
                    end[path[-1]] += p
                tables.append(end)
            mass = [t.sum() for t in tables]
            for g in range(2):
                law[g, ks[g]] += np.prod(mass)
            for i in range(3):
                joint[i, ks[env.group[i]]] = tables[i]/mass[i]
        got = filt.posterior()
        np.testing.assert_allclose(got[0], law/law.sum(1, keepdims=True), atol=1e-10)
        np.testing.assert_allclose(got[1], joint, atol=1e-10)

    def test_untreated_burden_rises(self):
        cfg = TreatmentConfig()
        env = TreatmentEnv(cfg, 2)
        before = env._level.copy()
        for _ in range(cfg.days):
            env.step([])
        self.assertTrue((env._level >= before).all())
        self.assertGreater(env._level.sum(), before.sum())


if __name__ == "__main__":
    unittest.main()
