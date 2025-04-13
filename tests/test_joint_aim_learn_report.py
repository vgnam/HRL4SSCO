"""The summary pairs instances correctly and refuses incomplete runs."""
import unittest

import numpy as np

from JointEnvs.aim_learn_report import interval, matrix


class ReportTests(unittest.TestCase):
    rows = [dict(set="new", episode=str(i), method="joint", reward=str(10.*i)) for i in (2, 0, 1)]

    def test_rows_are_ordered_by_instance(self):
        np.testing.assert_array_equal(matrix(self.rows, "joint", "new", 3), [0, 10, 20])

    def test_missing_or_repeated_rows_are_refused(self):
        for rows, count in ((self.rows, 4), (self.rows+self.rows[:1], 3), (self.rows[:2]+self.rows[:1], 3)):
            with self.assertRaises(ValueError):
                matrix(rows, "joint", "new", count)

    def test_interval_covers_seed_noise(self):
        rng = np.random.default_rng(0)
        same = rng.normal(0, 1, (1, 200)).repeat(5, 0)
        shifted = same+np.array([-9, -4, 0, 4, 9])[:, None]
        a, b = interval(same, rng), interval(shifted, rng)
        self.assertGreater(b[1]-b[0], 5*(a[1]-a[0]))


if __name__ == "__main__":
    unittest.main()
