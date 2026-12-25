"""Neural world model: declared signals, hidden information, symmetry, likelihood and learning."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from JointEnvs.neural import SIGNALS, Batch, Grid, Neural, classes, explorer, features, fit, kind, record
from JointEnvs.neural_dream import Learner, Store, compact, ghost, play, train
from JointEnvs.problems import KINDS, TASKS, start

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

    def test_labels_are_never_read(self):
        """Another labelling of the same instance changes neither the input nor the data kept for the model."""
        for task in ONE:
            p = start(task, 4)
            x = features(p)
            p.group = np.roll(p.group, 7)
            np.testing.assert_array_equal(x, features(p))
            self.assertEqual(self.data[task][0][0], TASKS[task].n)

    def test_episodes_in_a_batch_do_not_mix(self):
        torch.manual_seed(0)
        task = "treatment-72"
        a, c = self.data[task][:2]
        net = Neural(a[2][0].x.shape[1], SIGNALS[kind(task)]).eval()

        def end(eps):
            b = Batch(eps)
            state = net.begin(b)
            for x, m, y in zip(b.x, b.amount, b.y):
                state = net.learn(b, x, m, state, y)
            return state[:40]
        torch.testing.assert_close(end([a]), end([a, c]), atol=1e-4, rtol=1e-3)

    def test_memory_pays_on_a_problem_with_hidden_laws(self):
        task, test = "treatment-72", None
        data = episodes(task, 60)
        test = Batch(episodes(task, 10, 500))
        full, blind = (fit(task, data, 0, steps=250, remember=r).evidence(test, 16) for r in (True, False))
        self.assertGreater(full, blind)


class DreamTests(unittest.TestCase):
    """Imagined days follow the public rules, and the actor never touches hidden state."""
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(0)
        cls.parts = {}
        for task in ONE:
            net = Neural(features(start(task, 0)).shape[1], SIGNALS[kind(task)]).eval().requires_grad_(False)
            cls.parts[task] = net, Learner(net.mean.shape[0]+4*net.width, 0, 10)

    def test_ghost_has_no_hidden_state(self):
        for task in ONE:
            env = start(task, 3).env
            kept = set(ghost(task, env).__dict__)
            self.assertFalse(kept & {"_law", "_level", "_price", "_mix", "_chance", "_noise", "_measure", "_law_rng", "_rng",
                                     "_pmf", "_cases", "_positives"})
            extra = {k for k in kept if k.startswith("_")}
            self.assertLessEqual(extra, {"_cash", "_links"}, task)   # _links is the public graph

    def test_ghost_repeats_the_real_day_when_fed_the_real_outcome(self):
        """Same decision and same outcome classes give the same record, reward and next observation."""
        for task in ONE:
            for seed in range(3):
                p = start(task, seed)
                q = KINDS[kind(task)](p.cfg, ghost(task, p.env))
                act = explorer(np.random.default_rng(seed))
                while p.env.days_left:
                    picks, monitors = act(p)
                    before = (p.last.copy(), p.age.copy()) if kind(task) == "rpp" else None
                    rec, reward, _ = p.step(picks, monitors)
                    y = classes(task, p, rec, before)
                    amount = np.bincount(np.asarray(picks, int), minlength=p.cfg.n)
                    np.testing.assert_array_equal(q.env.telling(amount), y[:, 0] >= 0)
                    q.env.fate = (np.maximum(y[:, 0], 0), np.maximum(y[:, 1], 0)), np.full(p.cfg.n, .5)
                    fake, gain, _ = q.step(picks, monitors)
                    self.assertEqual(p.env.remaining, q.env.remaining)
                    if kind(task) == "rpp":          # prices are only known up to the class width, and errors add up
                        self.assertEqual(set(rec.seen), set(fake.seen))
                        self.assertEqual(set(rec.report), set(fake.report))
                        q.last[:], q.env.known[:] = p.last, p.last
                    else:
                        self.assertAlmostEqual(reward, gain)
                        np.testing.assert_allclose(features(p), features(q), atol=1e-5)

    def test_policy_respects_the_budget_and_updates(self):
        for task in ONE:
            net, agent = self.parts[task]
            K, cfg, store = KINDS[kind(task)], TASKS[task], Store()
            out = play(task, net, [K(cfg, ghost(task, K.Env(cfg, s))) for s in (1, 1, 2)], agent.actor, "sample", store)
            self.assertTrue((np.sum(out["spent"], 1) <= cfg.budget+1e-6).all())
            self.assertEqual(len(store.reward), 3*cfg.days)
            old = [v.clone() for v in agent.actor.parameters()]
            agent.update(store, 3, cfg.price/cfg.budget*10)
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(old, agent.actor.parameters())))

    def test_a_copy_of_the_model_imagines_the_same_episode(self):
        """The model that draws the outcomes keeps its own memory up to date."""
        for task in ONE:
            net, agent = self.parts[task]
            K, cfg = KINDS[kind(task)], TASKS[task]
            a, b = (play(task, net, [K(cfg, ghost(task, K.Env(cfg, 1)))], agent.actor, "sample", None,
                         torch.Generator().manual_seed(2), True, w) for w in (None, copy.deepcopy(net)))
            for x, y in zip(a["data"][0][2], b["data"][0][2]):
                np.testing.assert_array_equal(x.y, y.y)

    def test_cutting_the_batch_changes_nothing(self):
        task = "treatment-72"
        net, agent = self.parts[task]
        K, cfg, store = KINDS[kind(task)], TASKS[task], Store()
        play(task, net, [K(cfg, ghost(task, K.Env(cfg, s))) for s in (1, 1, 2, 2)], agent.actor, "sample", store)
        out, whole = [], Learner.pieces
        for limit in (1e9, 3000):
            other = copy.deepcopy(agent)
            other.pieces = lambda d, limit=limit: whole(d, limit)
            other.update(store, 4, cfg.price/cfg.budget*10)
            out.append(torch.cat([p.detach().ravel() for p in [*other.actor.parameters(), *other.critic.parameters()]]))
        old = torch.cat([p.detach().ravel() for p in [*agent.actor.parameters(), *agent.critic.parameters()]])
        self.assertLess((out[0]-out[1]).norm(), .01*(out[0]-old).norm())     # rounding only
        self.assertGreater(len(list(whole(Learner.pack(store), 3000))), 3)

    def test_compact_episodes_give_the_same_batch(self):
        episode = record("aim-B", 3, explorer(np.random.default_rng(0)))
        few, many = Batch([episode]*100), Batch([compact(episode)]*100)      # 50000 objects: more than int16 counts
        self.assertTrue(torch.equal(few.edges, many.edges))
        for a, b in ((few.x, many.x), (few.amount, many.amount), (few.y, many.y)):
            self.assertTrue(all(p.dtype == q.dtype and torch.equal(p, q) for p, q in zip(a, b)))

    def test_a_stopped_run_goes_on_to_the_same_result(self):
        task, kw = "treatment-72", dict(episodes=18, updates=6, steps=20, refit=.5)
        whole = train(task, 3, **kw)
        with tempfile.TemporaryDirectory() as d:
            file = Path(d)/"partial.pt"

            def stop(*a):
                if a[0] == "model" and a[1] == 1:
                    raise KeyboardInterrupt
            with self.assertRaises(KeyboardInterrupt):
                train(task, 3, save=file, log=stop, **kw)
            again = train(task, 3, save=file, **kw)
        self.assertEqual(whole[2], again[2])
        for a, b in zip(whole[1].parameters(), again[1].parameters()):
            torch.testing.assert_close(a, b)

    def test_real_play_ignores_hidden_state_and_reports_can_be_banned(self):
        for task in ONE:
            net, agent = self.parts[task]
            a, b = (play(task, net, [start(task, 5)], agent.actor, m) for m in ("greedy", "no-buy"))
            self.assertEqual(b["bought"][0], 0)
            self.assertEqual(a["total"][0], play(task, net, [start(task, 5)], agent.actor, "greedy")["total"][0])


if __name__ == "__main__":
    unittest.main()
