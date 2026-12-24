"""World model and imagined actor-critic on hidden AIM."""
from dataclasses import replace
import unittest

import numpy as np
import torch

from JointEnvs.aim import AimEnv
from JointEnvs.aim_dream import (CONDITIONS, INTENTS, Actor, Base, Dream, PPO, View, choose, play, train)
from JointEnvs.aim_learn import make
from JointEnvs.aim_world import BINS, WorldModel, counts


def true_model(cfg):
    """The nine real laws, for tests only."""
    m = WorldModel(9)
    m.prior = np.full(9, 1/9)
    m.p = np.array([[c*(e >= t) for e in range(BINS)] for t in cfg.thresholds for c in cfg.chances])
    m.q = np.array([[(1-cfg.error if e >= t else cfg.error) for e in range(BINS)] for t in cfg.thresholds for _ in cfg.chances])
    m._logs()
    return m


class DreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cfg = replace(make("E"), n=120, budget=12)
        cls.model, cls.actor, cls.info = train(cls.cfg, 3, 30, 6, 2)

    def view(self, seed=5):
        env = AimEnv(self.cfg, seed)
        base, c = Base(env), 0
        for _ in range(2):
            rec = env.step(np.flatnonzero(~env.active)[:3])[0]
            c = c+counts(base.group, 4, rec)
        return env, View(self.cfg, base.planner, base.group, self.model, c, env.active.copy(), 6., env.days_left, 0)

    def test_every_condition_is_legal(self):
        for mode in CONDITIONS:
            for seed in range(3):
                env = AimEnv(self.cfg, seed)
                r = play(self.cfg, env, Base(env), self.model, self.actor, mode=mode)
                self.assertLessEqual(sum(r["spent"])+self.cfg.price*r["bought"], 12)
                self.assertEqual(r["total"], env.active.sum())
                if mode == "day-one":
                    self.assertEqual(r["spent"][0], 12)
                if mode in ("no-buy", "day-one"):
                    self.assertEqual(r["bought"], 0)

    def test_imagined_episode_follows_the_real_rules(self):
        """With the real laws and the real noise, the dream repeats the environment."""
        model = true_model(self.cfg)
        for seed in range(5):
            env = AimEnv(self.cfg, seed)
            dream = Dream(self.cfg, Base(env), model, 0)
            dream.kind = env._mix*3+env._chance
            dream.noise[:, 0] = env._noise[:, 0]
            for t in range(self.cfg.days):
                a = np.flatnonzero(~env.active)[:2] if t < 4 else []
                x, y = env.step(a), dream.step(a)
                np.testing.assert_array_equal(x[0].adopted, y[0].adopted)
                np.testing.assert_array_equal(x[0].waiting, y[0].waiting)
                self.assertEqual(x[1:], y[1:])

    def test_world_model_recovers_known_laws(self):
        truth, rng = true_model(self.cfg), np.random.default_rng(0)
        kind = rng.integers(9, size=1500)
        n = rng.integers(20, 80, size=(1500, BINS))
        h = rng.binomial(n, truth.p[kind])
        zero = np.zeros_like(n)
        m = WorldModel()
        m.fit(np.array([n, h, zero, zero], float))
        for law in truth.p:
            self.assertLess(np.abs(m.p[m.prior > .02]-law).max(1).min(), .05)          # a law may be split over two kinds
        belief = m.belief(np.array([n, h, zero, zero], float))
        self.assertLess(np.abs(belief @ m.p-truth.p[kind]).mean(), .01)

    def test_reports_move_the_belief(self):
        m, c = true_model(self.cfg), np.zeros((4, 1, BINS))
        c[2, 0, 2], c[3, 0, 2] = 10, 9
        b = m.belief(c)[0]
        self.assertGreater(b[:3].sum(), .99)                     # "ready" with two active neighbors: threshold 2

    def test_choice_never_reads_the_hidden_law(self):
        env, v = self.view()
        a = choose(v, self.actor, False)[0]
        env._level, env._chance = 2-env._level, 2-env._chance
        self.assertEqual(a, choose(v, self.actor, False)[0])

    def test_decoder_gives_legal_sets_of_the_asked_size(self):
        _, v = self.view()
        for z in range(len(INTENTS)):
            a = v.decode(5, z)
            self.assertEqual(len(set(a)), 5)
            self.assertFalse(v.active[list(a)].any())
            m = v.watch(a, 2)
            self.assertTrue(len(m) == 2 and set(m) <= set(a))

    def test_ppo_learns_to_spend_when_only_early_seeds_spread(self):
        """Laws where one neighbor is enough and adoption is slow: early money is worth more."""
        cfg = replace(self.cfg, days=5)
        m = WorldModel(1)
        m.p = np.array([[0]+[.3]*(BINS-1)], float)
        m.prior = np.ones(1)
        m._logs()
        ppo = PPO(0, 40)
        bases = [Base(AimEnv(cfg, s)) for s in range(4)]
        r = [ppo.update(cfg, bases, m) for _ in range(40)]
        self.assertGreater(np.mean(r[-5:]), np.mean(r[:5])+3)

    def test_actor_input_has_no_law(self):
        self.assertEqual(Actor().body[0].in_features, len(self.view()[1].features()))


if __name__ == "__main__":
    unittest.main()
