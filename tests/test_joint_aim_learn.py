"""The learned (A, M) method on hidden AIM: legality, information use, labels and the split."""
from dataclasses import replace
import unittest

import numpy as np
import torch

from JointEnvs.aim import AimEnv
from JointEnvs.aim_check import Planner, play
from JointEnvs.aim_learn import (CONDITIONS, DEFAULT, Data, History, MENU, Pair, Policy, State, day_size, fit_split,
                                 make, pick, rollout, run, train)


class Ready(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cfg = replace(make("E"), n=120, budget=12)
        cls.policy, cls.fit = train(cls.cfg, 3, 50)

    def state(self, seed=5, days=2, spend=4):
        env = AimEnv(self.cfg, seed)
        hist, active = History(self.cfg, env.group), np.zeros(self.cfg.n, bool)
        for _ in range(days):
            hist.update(env.step(np.flatnonzero(~active)[:spend])[0])
            active = env.active.copy()
        return env, State(env, Planner(env, 0), active, hist)

    def test_untrained_policy_is_the_heuristic(self):
        for seed in range(5):
            self.assertEqual(rollout(self.cfg, seed, Policy())[0], play(self.cfg, seed, "h-now")[0])

    def test_every_condition_is_legal_and_spends_as_planned(self):
        self.policy.schedule = (.6, 2)
        for c in CONDITIONS:
            for seed in range(3):
                total, bought, spent = rollout(self.cfg, seed, self.policy, c)
                self.assertEqual(spent[0], 12 if c == "day-one" else 7)
                self.assertLessEqual(sum(spent)+self.cfg.price*bought, 12)
                self.assertGreaterEqual(total, sum(spent))
                if c in ("no-buy", "day-one", "rank", "blind"):
                    self.assertEqual((bought, sum(spent)), (0, 12))
            self.assertEqual(bought > 0, c == "buy-half" or (c in ("joint", "masked") and bought > 0))

    def test_policy_never_reads_the_hidden_law(self):
        env, s = self.state()
        self.policy.schedule = (.6, 4)
        a = pick(s, self.policy, 2)
        env._level, env._chance, env._mix = 2-env._level, 2-env._chance, 2-env._mix
        env._noise[:] = .5
        self.assertEqual(a, pick(State(env, Planner(env, 0), s.active, s.hist), self.policy, 2))

    def test_blind_ignores_the_group_response(self):
        env, s = self.state()
        empty = State(env, s.planner, s.active, History(self.cfg, env.group))
        self.assertFalse(np.array_equal(s.x(s.active, 3), empty.x(s.active, 3)))

    def test_table_matches_direct_evaluation(self):
        _, s = self.state()
        near = np.flatnonzero(~s.active)[:3]
        after = s.active.copy()
        after[near] = True
        value, e = self.policy.table(s, near, 2.), s.planner.exposure(after)
        self.assertLess(e.max(), 9)
        np.testing.assert_allclose(value[np.arange(120), e], self.policy.f(s.x(after, 2.)), atol=1e-5)

    def test_labels_are_the_public_outcome(self):
        data = Data(np.random.default_rng(0))
        env = AimEnv(self.cfg, 9)

        def act(s, t):
            return Pair(tuple(np.flatnonzero(~s.active)[:6].tolist())) if t < 2 else Pair(())
        total, _, _ = run(self.cfg, 9, act, data=data, schedule=(1., 0), env=env)
        self.assertEqual(total, env.active.sum())
        self.assertEqual(data.runs[0][0], total)
        self.assertEqual([len(v) for v in data.x], [114, len(data.y[1])])
        # On day one everyone but the six seeds has a row: seeds plus outcomes give the return.
        self.assertEqual(6+data.y[0].sum(), total)
        self.assertEqual(data.later[0].sum(), 6)

    def test_reports_reach_only_the_report_columns(self):
        env, s = self.state(days=1)
        ids = np.flatnonzero(~s.active)[:4]
        rec = env.step(ids, ids[:2])[0]
        a, b = s.hist.copy(), s.hist.copy()
        a.update(rec)
        b.update(rec, reports=False)
        self.assertEqual((a.yes+a.no).sum(), len(rec.report))
        self.assertEqual((b.yes+b.no).sum(), 0)
        for k in ("risk", "hits", "wait"):
            np.testing.assert_array_equal(getattr(a, k), getattr(b, k))


class SplitTests(unittest.TestCase):
    def test_day_sizes(self):
        for budget, days in ((10, 20), (25, 20), (50, 10), (75, 20)):
            for schedule in MENU:
                left, sizes = budget, []
                for t in range(days):
                    sizes.append(day_size(schedule, t, left, days-t) if left else 0)
                    left -= sizes[-1]
                self.assertEqual(left, 0)
                self.assertEqual(sizes[0], budget if schedule[0] == 1 else round(schedule[0]*budget))
                self.assertLessEqual(np.count_nonzero(sizes), 1+schedule[1])

    def runs(self, gain, noise, count=1500, tag=0):
        rng, out = np.random.default_rng(0), []
        for _ in range(count):
            m = MENU[rng.integers(len(MENU))]
            out.append((300+gain(1-m[0])+rng.normal(0, noise), m, tag))
        return out

    def test_clear_evidence_changes_the_split(self):
        choice, effect, _, noise = fit_split(self.runs(lambda q: -150*q*q, 20), 50)
        self.assertEqual(choice, (1., 0))
        self.assertAlmostEqual(noise, 20, delta=3)
        self.assertEqual(effect[MENU.index(DEFAULT)], 0)

    def test_weak_evidence_keeps_the_default(self):
        self.assertEqual(fit_split(self.runs(lambda q: 0, 120, 300), 50)[0], DEFAULT)

    def test_only_the_final_phase_counts(self):
        early = self.runs(lambda q: -150*q*q, 20)
        self.assertEqual(fit_split(early+self.runs(lambda q: 0, 120, 300, tag=2), 50)[0], DEFAULT)


if __name__ == "__main__":
    unittest.main()
