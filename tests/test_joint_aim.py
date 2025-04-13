"""Joint contract, exact filter and arms of the AIM variant with personal thresholds."""
from dataclasses import replace
from itertools import product
import unittest

import numpy as np

from JointEnvs.aim import AimConfig, AimEnv, AimFilter, PERSONAL, SHARED
from JointEnvs.aim_check import Planner, play

SMALL = AimConfig(n=60, days=5, budget=30)


class ContractTests(unittest.TestCase):
    def test_monitoring_never_changes_physics(self):
        for report in ("bit", "level"):
            envs = [AimEnv(replace(SMALL, report=report), 3) for _ in range(3)]
            for day in range(5):
                ids = [int(i) for i in np.flatnonzero(~envs[0].active)[:3]]
                a, b, c = (envs[0].step(ids), envs[1].step(ids, ids[:2]),
                           envs[2].step(ids, ids[:2], reveal=False))
                self.assertTrue(a[1] == b[1] == c[1])
                for x in (b, c):
                    for name in ("seeds", "adopted", "exposure", "waiting"):
                        np.testing.assert_array_equal(getattr(a[0], name), getattr(x[0], name))
                self.assertEqual((a[0].report, c[0].report), ({}, {}))
                # One record for the union of the inactive neighborhoods.
                zone = envs[1].adj[ids[:2]].any(0) & a[0].waiting
                self.assertEqual(set(b[0].report), set(np.flatnonzero(zone)))
                self.assertEqual(envs[1].remaining, envs[2].remaining)
                self.assertEqual(float(envs[0].remaining-envs[1].remaining), day+1.)
                # Reward splits over people and adds up to the public outcome.
                self.assertEqual(a[1], (a[0].seeds | a[0].adopted).sum())

    def test_invalid_decisions_change_nothing(self):
        env = AimEnv(SMALL, 1)
        for seeds, monitors in (([0], [1]), ([0, 0], []), ([60], []), (range(31), []), (range(30), [0])):
            with self.assertRaises(ValueError):
                env.step(list(seeds), monitors)
        self.assertEqual((env.day, float(env.remaining), env.active.sum()), (0, 30., 0))
        env.step([0])
        with self.assertRaises(ValueError):
            env.step([0])

    def test_shared_thresholds_and_law_frequencies(self):
        env = AimEnv(replace(SMALL, mixes=SHARED), 4)
        np.testing.assert_array_equal(env._level, env._mix[env.group])
        env = AimEnv(replace(SMALL, n=6000, groups=3, budget=1), 4)
        for g in range(3):
            share = np.bincount(env._level[env.group == g], minlength=3)/(env.group == g).sum()
            np.testing.assert_allclose(share, PERSONAL[env._mix[g]], atol=.04)

    def test_report_error_rates(self):
        for report, errors in (("bit", .1), ("level", .2)):
            wrong = total = 0
            for seed in range(60):
                env = AimEnv(replace(SMALL, report=report, budget=60), seed)
                rec = env.step(range(20), range(20))[0]
                for i, z in rec.report.items():
                    met = rec.exposure[i] >= SMALL.thresholds[env._level[i]]
                    wrong += z != (met if report == "bit" else env._level[i])
                    total += 1
            self.assertAlmostEqual(wrong/total, errors, delta=.025)


class FilterTests(unittest.TestCase):
    def test_posterior_matches_enumeration(self):
        for mixes, report in product((PERSONAL, SHARED), ("bit", "level")):
            cfg = AimConfig(n=6, days=3, budget=12, groups=2, degree=4, mixes=mixes, report=report,
                            thresholds=(1, 2, 3))
            env = AimEnv(cfg, 8)
            filt, recs = AimFilter(cfg, env.group), []
            for _ in range(3):
                free = np.flatnonzero(~env.active)[:1]
                recs.append(env.step(free, free)[0])
                filt.update(recs[-1])
            law, level = filt.posterior()
            weight = np.zeros((2, 3, 3))
            people = np.zeros((6, 3))
            for laws in product(product(range(3), range(3)), repeat=2):
                for lv in product(range(3), repeat=6):
                    p = 1.
                    for v in range(6):
                        m, c = laws[env.group[v]]
                        p *= mixes[m][lv[v]]
                        for r in recs:
                            if not r.waiting[v]:
                                continue
                            met = r.exposure[v] >= cfg.thresholds[lv[v]]
                            q = cfg.chances[c]*met
                            p *= q if r.adopted[v] else 1-q
                            if v in r.report:
                                z = r.report[v]
                                p *= ((.9 if z == met else .1) if report == "bit"
                                      else (.8 if z == lv[v] else .1))
                    for g in range(2):
                        weight[(g, *laws[g])] += p
                    for v in range(6):
                        people[v, lv[v]] += p
            np.testing.assert_allclose(law, weight/weight.sum((1, 2), keepdims=True), atol=1e-9)
            got = (law[env.group][..., None]*level).sum((1, 2))
            np.testing.assert_allclose(got, people/people.sum(1, keepdims=True), atol=1e-9)

    def test_policy_input_ignores_hidden_state(self):
        a, b = AimEnv(SMALL, 5), AimEnv(SMALL, 5)
        b._mix, b._level = 2-b._mix, 2-b._level
        for env in (a, b):
            env._noise[:] = 1.                                     # nobody adopts in either world
        fa, fb = AimFilter(SMALL, a.group), AimFilter(SMALL, b.group)
        fa.update(a.step([1, 2], [1], reveal=False)[0])
        fb.update(b.step([1, 2], [1], reveal=False)[0])
        for x, y in zip(fa.posterior(), fb.posterior()):
            np.testing.assert_array_equal(x, y)


class PlannerTests(unittest.TestCase):
    def test_greedy_matches_a_full_recount(self):
        env = AimEnv(SMALL, 2)
        plan, value = Planner(env, 2), np.random.default_rng(0).random((60, 14)).cumsum(1)
        active = np.zeros(60, bool)
        active[:5] = True
        on = active.copy()
        for _ in range(6):
            def worth(x):
                e = env.adj @ x.astype(int)
                return x.sum()+value[np.arange(60), e][~x].sum()
            gains = [-np.inf if on[v] else worth(on | (np.arange(60) == v)) for v in range(60)]
            on[int(np.argmax(gains))] = True
        np.testing.assert_array_equal(plan.greedy(active, 6, value), np.flatnonzero(on & ~active))

    def test_arms_spend_within_budget_and_share_day_one(self):
        cfg = replace(SMALL, days=4, budget=10)
        for arm in ("now", "h-now", "keep", "hidden", "seen", "free", "oracle", "h-seen"):
            plan = (1.,) if "now" in arm else (.6, .4)
            score, bought = play(cfg, 3, arm, plan)
            self.assertGreater(score, 0)
            self.assertEqual(bought > 0, arm in ("hidden", "seen", "free", "h-seen"))


if __name__ == "__main__":
    unittest.main()
