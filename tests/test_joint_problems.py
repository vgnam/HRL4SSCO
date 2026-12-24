"""Routing environment, the public side of the four problems, WS-Option and the learned worlds."""
from dataclasses import replace
import unittest

import numpy as np
import torch

from JointEnvs import ws_option
from JointEnvs.dream import CONDITIONS, nets, play, random_episode, sample
from JointEnvs.problems import TASKS, rule_episode, start
from JointEnvs.rpp import RppConfig, RppEnv
from JointEnvs.worlds import WORLDS

ONE = ("aim-A", "rpp-20", "stock-40", "treatment-72")


class RppTests(unittest.TestCase):
    def test_monitoring_changes_only_cash_and_reports(self):
        envs = [RppEnv(RppConfig(), 3) for _ in range(3)]
        for day in range(4):
            route = [5+day, 40+day]
            a, b, c = envs[0].step(route), envs[1].step(route, route[:1]), envs[2].step(route, route[:1], reveal=False)
            self.assertTrue(a[1] == b[1] == c[1])
            self.assertEqual(a[0].seen, b[0].seen)
            self.assertEqual((a[0].report, c[0].report), ({}, {}))
            np.testing.assert_array_equal(envs[0]._price, envs[1]._price)
            self.assertEqual(set(b[0].report), set(np.flatnonzero(envs[1].near[route[0]] & envs[1].open)))
            self.assertEqual(envs[1].remaining, envs[2].remaining)
        self.assertEqual(envs[0].remaining-envs[1].remaining, 2)

    def test_reward_follows_the_original_formula(self):
        env = RppEnv(RppConfig(days=2), 1)
        price, route = env._price.copy(), [3, 50, 7, 90]
        length = env.dist[0, 3]+env.dist[3, 50]+env.dist[50, 7]+env.dist[7, 90]
        rec, reward, _ = env.step(route)
        self.assertAlmostEqual(reward, price[route].sum()-.1*9-5*max(0, length-1.5))
        self.assertAlmostEqual(rec.gains.sum()-rec.fee, reward)
        price = env._price.copy()
        length = env.dist[90, 8]+env.dist[8, 0]                      # the last day returns to the start
        self.assertAlmostEqual(env.step([8])[1], price[8]-5*max(0, length-1.5))

    def test_rejection_leaves_state_untouched(self):
        env = RppEnv(RppConfig(budget=3), 1)
        for route, monitors in (([0], []), ([1, 1], []), ([1, 2, 3, 4], []), ([1, 2, 3], [1]), ([1], [2])):
            with self.assertRaises(ValueError):
                env.step(route, monitors)
        self.assertEqual((env.day, env.remaining, env.open.sum()), (0, 3, 99))

    def test_full_scope_already_holds_every_report(self):
        env = RppEnv(RppConfig(scope="full"), 2)
        rec = env.step([4, 9], [4, 9])[0]
        self.assertTrue(rec.report.items() <= rec.seen.items())


class ProblemTests(unittest.TestCase):
    def test_parts_never_exceed_the_reward(self):
        rng = np.random.default_rng(0)
        for task in ONE:
            for seed in range(3):
                p = start(task, seed)
                while p.env.days_left:
                    picks = p.rule(min(3, int(p.env.remaining)), None)
                    rng.shuffle(picks)
                    _, reward, parts = p.step(picks)
                    self.assertEqual(len(parts), len(picks))
                    if task[0] in "ars":                             # all of the reward comes from the elements
                        self.assertAlmostEqual(parts.sum(), reward if picks else 0, delta=reward if task[0] == "a" else 1e-9)

    def test_observation_never_reads_hidden_state(self):
        for task in ONE:
            p = start(task, 4)
            p.step(p.rule(4, None))
            before = p.observe()
            for name in ("_law", "_level", "_price", "_mix", "_chance"):
                if hasattr(p.env, name):
                    setattr(p.env, name, np.zeros_like(getattr(p.env, name)))
            np.testing.assert_array_equal(before, p.observe())

    def test_element_costs_add_up(self):
        p, picks, total = start("stock-40", 0), [], 0.
        for v in np.random.default_rng(1).integers(40, size=12):
            total += p.costs(picks)[v]
            picks.append(int(v))
        self.assertAlmostEqual(total, float(p.env.cost(p.action(picks))))

    def test_rules_play_legal_episodes(self):
        for task in ONE[1:]:
            for rule in ("normal", "average", "static"):
                self.assertTrue(np.isfinite(rule_episode(task, 1, rule, None)[0]))


class WsTests(unittest.TestCase):
    def test_learning_step_and_legal_play(self):
        torch.set_num_threads(1)
        for task in ONE:
            for recurrent in (False, True):
                agent = ws_option.WS(task, recurrent, 0)
                for s in range(8):
                    agent.add(agent.play(s, "sleep" if s % 2 else "wake", keep=True)[2])
                old = [q.clone() for q in agent.net.parameters()]
                agent.learn()
                self.assertTrue(any((a != b).any() for a, b in zip(old, agent.net.parameters())))
                self.assertLessEqual(sum(agent.play(9)[1]), TASKS[task].budget)

    def test_element_rewards_add_up_to_the_episode(self):
        agent = ws_option.WS("rpp-20", True, 0)
        total, _, e = agent.play(3, "sleep", keep=True)
        self.assertAlmostEqual(sum(r[4] for r in e.rows), total, places=6)       # it spends every day

    def test_only_the_recurrent_agent_remembers(self):
        for recurrent in (False, True):
            agent = ws_option.WS("stock-40", recurrent, 0)
            x, g = torch.randn(40, len(start("stock-40", 0).observe()[0])), torch.zeros(40, dtype=torch.long)
            a, b = (agent.net.remember(x, g, h) for h in (torch.zeros(40, 64), torch.ones(40, 64)))
            self.assertEqual(bool((a != b).any()), recurrent)


class WorldTests(unittest.TestCase):
    def test_dream_with_the_real_numbers_repeats_the_rules(self):
        for task in ONE[1:]:
            cfg, World = TASKS[task], WORLDS[task.split("-")[0]]
            env, base = World.Env(cfg, 5), World.Env(cfg, 5)
            dream = World.dream(cfg, base, np.random.default_rng(0))
            for name in ("_law", "_level", "_noise", "_measure"):
                if hasattr(env, name):
                    setattr(dream, name, getattr(env, name).copy())
            for _ in range(cfg.days):
                a = {1: 2} if task[0] == "s" else [int(np.flatnonzero(env.open)[0])] if task[0] == "r" else [2, 3]
                x, y = env.step(a, [next(iter(a))]), dream.step(a, [next(iter(a))])
                self.assertEqual(x[1:], y[1:])
                self.assertEqual(x[0].report, y[0].report)
            self.assertEqual(base.day, 0)

    def test_models_learn_the_numbers(self):
        rng = np.random.default_rng(0)
        for task in ONE[1:]:
            cfg, World = TASKS[task], WORLDS[task.split("-")[0]]
            data = [sample(task, World, cfg, World.Env(cfg, s), random_episode(task, s, rng)) for s in range(40)]
            m = World.fit(cfg, data, 0)
            if task[0] == "r":
                for law in cfg.laws:
                    self.assertLess(np.abs(np.array(m.laws)-law).max(1).min(), .012)
            elif task[0] == "s":
                # Five model levels share three real ones, so compare what the belief predicts.
                for seed in range(100, 105):
                    env = World.Env(cfg, seed)
                    ours, exact = World(m, env), World(cfg, env)
                    for r in random_episode(task, seed, rng):
                        ours.update(r)
                        exact.update(r)
                    self.assertLess(np.abs(ours.mean-exact.mean).mean(), .8)
            else:
                self.assertLess(abs(m.cure-cfg.cure), .06)
                np.testing.assert_allclose(m.burden, cfg.burden, atol=.8)

    def test_every_condition_is_legal(self):
        for task in ONE[1:]:
            cfg, World = TASKS[task], WORLDS[task.split("-")[0]]
            actor = nets(World)()[0]
            for mode in CONDITIONS:
                for rng in (None, np.random.default_rng(0)):
                    r = play(World, cfg, World.Env(cfg, 2), actor, rng, mode)
                    self.assertLessEqual(sum(r["spent"]), cfg.budget+1e-9)
                    self.assertTrue(mode == "dream" or not r["bought"])

    def test_belief_ignores_the_hidden_law(self):
        for task in ONE[1:]:
            cfg, World = TASKS[task], WORLDS[task.split("-")[0]]
            env = World.Env(cfg, 3)
            w = World(cfg, env)
            before = w.decode(6, 0)
            for name in ("_law", "_level", "_price"):
                if hasattr(env, name):
                    setattr(env, name, np.zeros_like(getattr(env, name)))
            self.assertEqual(before, World(cfg, env).decode(6, 0))


if __name__ == "__main__":
    unittest.main()
