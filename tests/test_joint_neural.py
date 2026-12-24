"""Neural world model: declared signals, hidden information, symmetry, likelihood and learning."""
import unittest

import numpy as np
import torch

from JointEnvs.neural import SIGNALS, Batch, Grid, Neural, explorer, features, fit, kind, record
from JointEnvs.problems import TASKS, start

ONE = ("aim-A", "rpp-20", "stock-40", "treatment-72")


def episodes(task, count, root=0):
    return [record(task, root+s, explorer(np.random.default_rng([root, s]))) for s in range(count)]


class NeuralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.data = {t: episodes(t, 6) for t in ONE}

    def test_classes_are_on_the_grid_and_hidden_when_unseen(self):
        for task in ONE:
            for _, _, days in self.data[task]:
                self.assertEqual(len(days), TASKS[task].days)
                for d in days:
                    self.assertTrue((d.y >= -1).all() and (d.y < SIGNALS[kind(task)]).all())
                    if task == "stock-40":
                        np.testing.assert_array_equal(d.y[:, 0] >= 0, d.amount > 0)
                    if task == "rpp-20":
                        self.assertFalse(((d.y[:, 0] >= 0) & (d.amount == 0)).any())

    def test_input_never_reads_hidden_state(self):
        for task in ONE:
            p = start(task, 4)
            before = features(p)
            for name in ("_law", "_level", "_price", "_mix", "_chance"):
                if hasattr(p.env, name):
                    setattr(p.env, name, np.zeros_like(getattr(p.env, name)))
            np.testing.assert_array_equal(before, features(p))

    def test_scores_are_probabilities(self):
        for k in (2, 17):
            q = Grid(8, k)(torch.randn(5, 8)).log_softmax(1).exp()
            self.assertEqual(q.shape, (5, k))
            self.assertTrue(torch.allclose(q.sum(1), torch.ones(5)))

    def test_group_names_do_not_matter(self):
        torch.manual_seed(0)
        for task in ONE:
            (g, e, days), G = self.data[task][0], TASKS[task].groups
            net = Neural(days[0].x.shape[1], SIGNALS[kind(task)]).eval()
            out = []
            for names in (g, G-1-g):
                b = Batch([(names, e, days)], G)
                state = net.begin(b)
                for x, a, y in zip(b.x[:3], b.amount, b.y):
                    state = net.advance(b, state, net.told(net.see(b, x, a), y))
                out.append(state)
            torch.testing.assert_close(out[0][0], out[1][0], atol=1e-4, rtol=1e-3)
            torch.testing.assert_close(out[0][1], out[1][1].flip(0), atol=1e-4, rtol=1e-3)

    def test_episodes_in_a_batch_do_not_mix(self):
        torch.manual_seed(0)
        task = "treatment-72"
        a, c = self.data[task][:2]
        net = Neural(a[2][0].x.shape[1], SIGNALS[kind(task)]).eval()

        def end(eps):
            b = Batch(eps, 4)
            state = net.begin(b)
            for x, m, y in zip(b.x, b.amount, b.y):
                state = net.advance(b, state, net.told(net.see(b, x, m), y))
            return state[0][:40]
        torch.testing.assert_close(end([a]), end([a, c]), atol=1e-4, rtol=1e-3)

    def test_memory_pays_on_a_problem_with_hidden_laws(self):
        task, test = "treatment-72", None
        data = episodes(task, 60)
        test = Batch(episodes(task, 10, 500), 4)
        full, blind = (fit(task, data, 4, 0, steps=250, remember=r).evidence(test, 16) for r in (True, False))
        self.assertGreater(full, blind)


if __name__ == "__main__":
    unittest.main()
