"""The learned value of kept money on hidden AIM: legality, labels, the shape of G and its use."""
from dataclasses import replace
import unittest

import numpy as np
import torch

from JointEnvs.aim import AimEnv
from JointEnvs.aim_check import Planner, play
from JointEnvs.aim_learn import MENU, Pair, State, make
from JointEnvs.aim_reserve import (BASELINES, CONDITIONS, Data, Policy, Reserve, decide, fit_g, baseline, random_plan, rollout, run,
                                   sizes, train)


class Fixed(torch.nn.Module):
    """G that is worth `rate` seeds per seed kept."""
    def __init__(self, rate, budget):
        super().__init__()
        self.rate, self.budget = rate, budget

    def forward(self, z, share):
        return self.rate*share


class ReserveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cfg = replace(make("E"), n=120, budget=12)
        cls.policy, cls.fit = train(cls.cfg, 3, 50)

    def state(self, seed=5, spend=3):
        steps, _, _ = run(self.cfg, seed, lambda s, t: Pair(tuple(np.flatnonzero(~s.active)[:spend].tolist())
                                                            if t < 2 else ()))
        return steps[2].s

    def test_every_condition_is_legal(self):
        for c in CONDITIONS:
            for seed in range(3):
                total, bought, spent = rollout(self.cfg, seed, self.policy, c, schedule=(.6, 2))
                self.assertLessEqual(sum(spent)+self.cfg.price*bought, 12)
                self.assertGreaterEqual(total, sum(spent))
                if c == "same-split":
                    self.assertEqual(spent[:4], [7, 3, 2, 0])
                if c == "day-one":
                    self.assertEqual(spent[0], 12)
                if c not in ("reserve", "masked"):
                    self.assertEqual(bought, 0)

    def test_baselines_spend_as_in_the_original_agent(self):
        cfg = replace(self.cfg, days=20, budget=50)
        for (rule, node), want in zip(BASELINES[::2], ([50]+[0]*19, [2]*19+[12],
                                                       [12, 0, 0, 0, 0]*3+[12, 0, 0, 0, 2])):
            self.assertEqual(baseline(cfg, 1, rule, node)[2], want)
        for seed in range(3):
            self.assertEqual(baseline(self.cfg, seed, "normal", "score")[0], play(self.cfg, seed, "h-now")[0])

    def test_reserve_is_zero_without_cash_and_never_decreases(self):
        g = Reserve()
        torch.nn.init.normal_(g.body[4].weight)
        z = torch.randn(50, 27)
        values = torch.stack([g(z, torch.full((50,), b/20)) for b in range(21)])
        self.assertEqual(float(values[0].detach().abs().sum()), 0)
        self.assertTrue((values.diff(dim=0) >= 0).all())

    def test_reserve_is_zero_after_the_last_day_and_for_fractions(self):
        z = np.ones((2, 27), np.float32)
        z[0, 0] = 0
        self.assertEqual(self.policy.reserve(z, 5, 12)[:, 0].tolist(), [0, 0])
        self.assertEqual(self.policy.reserve(z, .5, 12)[:, 1].tolist(), [0, 0])

    def test_value_of_money_decides_how_much_is_spent(self):
        s, p = self.state(), Policy()
        p.f, p.trained = self.policy.f, True
        p.g = [Fixed(0, 12)]*2
        self.assertEqual(len(decide(s, p).nodes), int(s.cash))     # money kept is worthless
        p.g = [Fixed(100, 12)]*2
        self.assertEqual(decide(s, p).nodes, ())                   # money kept is worth 100 people a seed
        s.days = 1                                                 # but not on the last day
        self.assertEqual(len(decide(s, p).nodes), int(s.cash))

    def test_choice_never_reads_the_hidden_law(self):
        env = AimEnv(self.cfg, 5)
        s = self.state()
        a = decide(s, self.policy)
        env._level, env._chance = 2-env._level, 2-env._chance
        t = State(env, Planner(env, 0), s.active, s.hist)
        t.cash, t.days = s.cash, s.days
        self.assertEqual(a, decide(t, self.policy))

    def test_labels_are_passive_outcomes(self):
        data = Data(np.random.default_rng(0))
        plan = {0: 4, 3: 4}
        steps, final, reports = run(self.cfg, 9, lambda s, t: Pair(
            tuple(np.flatnonzero(~s.active)[:plan.get(t, 0)].tolist())))
        data.add(steps, final, reports)
        first, second = data.rows[:2]
        # Money is spent again on day 3, so the first row only knows who was active before that.
        self.assertEqual(first[1].sum(), steps[3].s.active.sum()-4)
        np.testing.assert_array_equal(first[1], first[3])
        self.assertTrue(second[3].all())                           # nothing spent later: the real outcome
        self.assertEqual(second[1].sum(), final.sum()-steps[3].s.active.sum()-4)

    def test_plans_and_sizes_fit_the_budget(self):
        rng = np.random.default_rng(0)
        for budget, days in ((10, 20), (50, 10), (75, 20)):
            cfg = replace(self.cfg, budget=budget, days=days)
            totals = [random_plan(cfg, rng).sum() for _ in range(300)]
            self.assertLessEqual(max(totals), budget)
            self.assertGreater(np.mean(np.array(totals) == budget), .5)
            self.assertGreater(np.mean(np.array(totals) < budget), .2)
        for k in range(80):
            self.assertEqual((sizes(k)[0], sizes(k)[-1]), (0, k))

    def test_reserve_follows_the_real_returns(self):
        """With the passive outcome as return, money spent later is worth nothing and G shrinks."""
        data, p = Data(np.random.default_rng(0)), Policy()
        p.f, p.trained = self.policy.f, True
        rng = np.random.default_rng(1)
        for seed in range(40):
            plan = random_plan(self.cfg, rng)
            steps, final, _ = run(self.cfg, seed, lambda s, t: Pair(
                tuple(np.flatnonzero(~s.active)[:plan[t]].tolist())))
            data.episodes.append((steps, final))
        true = fit_g(p, data, self.cfg, 0, np.ones(40))
        data.episodes = [(steps, np.zeros(1)) for steps, _ in data.episodes]
        low = fit_g(p, data, self.cfg, 0, np.ones(40))
        self.assertEqual(true["guess"], low["guess"])
        self.assertLess(low["fix"][0], true["fix"][0])


if __name__ == "__main__":
    unittest.main()
