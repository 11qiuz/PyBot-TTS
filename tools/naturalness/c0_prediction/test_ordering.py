"""Check marginal preservation and timing interventions on synthetic data."""

from __future__ import annotations
import unittest
import numpy as np
from .ordering import transport, swap_runs
from .order_study import effects


class OrderingTests(unittest.TestCase):
    def test_histogram(self):
        mask = np.array([0, 1, 1, 1, 0, 1, 1, 0], bool)
        timing = np.array([0.0, -1.0, -2.0, 3.0, 0.0, 4.0, 2.0, 0.0])
        q = np.array([0.0, 5.0, 4.0, 2.0, 0.0, 3.0, 1.0, 0.0])
        y = transport(timing, q, mask)
        np.testing.assert_array_equal(y, [0, 2, 1, 4, 0, 5, 3, 0])
        np.testing.assert_array_equal(transport(y, timing, mask), timing)
        np.testing.assert_array_equal(swap_runs(timing, q, mask), [0, 4, 2, 5, 0, 3, 1, 0])

    def test_ties(self):
        v = np.ones(4, bool)
        y = transport(np.ones(4), np.array([1.0, 2.0, 0.0, 3.0]), v)
        np.testing.assert_array_equal(y, [0.0, 1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            transport(np.ones(3), y, v)

    def test_effects(self):
        cases = {
            "aa": {"error": 0.0},
            "ap": {"error": 2.0},
            "pa": {"error": 0.5},
            "pp": {"error": 3.0},
        }
        r = effects(cases, True)
        self.assertAlmostEqual(r["ap_time"]["error"], 0.75)
        self.assertAlmostEqual(r["ap_values"]["error"], 2.25)
        self.assertAlmostEqual(r["ap_interaction"]["error"], 0.5)
