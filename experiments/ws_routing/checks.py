"""Checks on the policy adapter only. No training or evaluation of other policies."""
from itertools import combinations, permutations
import unittest

import numpy as np
import torch
from agent import Decision, WS, high_values, low_values, pack
import inventory_task as inv
import wave_task as wave


class Tests(unittest.TestCase):
    def test_masks_equal_enumeration(self):
        rng = np.random.default_rng(91)
        for n in range(1, 8):
            q = rng.integers(0, 20, n)
            for cap in (0, 8, 30):
                d = Decision(np.ones((n, 1)), np.zeros((n, n)), 1., loads=q, cap=cap)
                feasible = [set(s) for i in range(n+1) for s in combinations(range(n), i)
                            if q[list(s)].sum() <= cap]
                self.assertEqual(d.limit, max(map(len, feasible)))
                for target in feasible:
                    for j in range(len(target)+1):
                        selected = set(sorted(target)[:j])
                        d.selected[:] = False
                        d.selected[list(selected)] = True
                        expected = set().union(*(s-selected for s in feasible
                                                 if len(s) == len(target) and selected <= s))
                        actual = set(np.flatnonzero(d.state(len(target)-j).allowed))
                        self.assertEqual(expected, actual)

    def test_tsp(self):
        path = inv.FILES[0]
        dist = inv.instance(path)["dist"]
        for ids in ([], [2], [4, 6], [1, 2, 6, 8, 9, 10]):
            cost, route = inv.tsp(path)(frozenset(ids))
            brute = min(sum(dist[i,j] for i,j in zip((0,)+r, r+(0,))) for r in permutations(ids))
            self.assertAlmostEqual(cost, brute)
            self.assertEqual(set(route), set(ids))

    def test_no_demand_lookahead(self):
        for pattern in ["normal", "contextual", "bimodal"]:
            env = inv.DSIRP(next(inv.DATA.glob(pattern + "*.json")))
            before = env.observe().x
            env.real = np.zeros_like(env.real)
            np.testing.assert_array_equal(env.observe().x, before)
            env.step(np.zeros(10, bool))
            np.testing.assert_array_equal(env.inv, env.d["initial"])

    def test_dsirp_realized_demand_changes_next_observation(self):
        # Two histories from the same instance have the same initial inventories.
        path = next(inv.DATA.glob("normal*.json"))
        first, second = inv.DSIRP(path), inv.DSIRP(path)
        second.real = second.d["hist"][:, :10]
        np.testing.assert_array_equal(first.observe().x, second.observe().x)
        first.step(np.zeros(10, bool))
        second.step(np.zeros(10, bool))
        self.assertFalse(np.array_equal(first.inv, second.inv))
        self.assertFalse(np.array_equal(first.observe().x, second.observe().x))

    def test_ddwp_observation_only_sees_current_requests(self):
        env = wave.DDWP(wave.MAPS[0], 812)
        now = env.state.epoch_instance
        revealed = env.env.req_idx[env.env.req_epoch == 0]
        np.testing.assert_array_equal(now.request_idx, revealed)
        self.assertEqual(env.observe().n, len(revealed)-1)
        self.assertLess(len(revealed), len(env.env.req_idx))
        self.assertEqual(env.observe().limit + now.must_dispatch.sum(), now.num_requests)

    def test_batch_equivalence(self):
        agent = WS(wave.FEATURES, 19)
        decisions = [wave.DDWP(path, 901).observe() for path in wave.MAPS[:2]]
        # Add an artificial smaller graph so this also exercises padding.
        decisions.append(Decision(np.zeros((2, wave.FEATURES-2)), np.eye(2), 1.))
        states = [d.state(min(i, d.limit)) for i,d in enumerate(decisions)]
        opts = np.stack([d.options()[0] for d in decisions])
        batch = pack(states)
        q1 = high_values(agent.high, batch, opts)
        q2 = low_values(agent.low, batch)
        for i, s in enumerate(states):
            x, adj, _, mask = pack([s])
            a = agent.high(x, torch.from_numpy(opts[i:i+1]), adj)
            b = agent.low(x, adj, mask)
            torch.testing.assert_close(q1[i], a[0])
            torch.testing.assert_close(q2[i,:len(s.x)], b[0,:-1])
            torch.testing.assert_close(q2[i,-1], b[0,-1])
            self.assertTrue((q2[i,len(s.x):-1] == -1e9).all())

    def test_ddwp_native_deadline_guard(self):
        env = wave.DDWP(wave.MAPS[0], 1)
        d = env.observe()
        self.assertTrue(d.selected.any())
        self.assertFalse(d.state(1).allowed[d.selected].any())
        with self.assertRaises(RuntimeError):
            env.env.step([])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
