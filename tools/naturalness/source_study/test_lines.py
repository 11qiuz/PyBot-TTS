"""Analytic invariants on synthetic signals plus a small end-to-end C0 check."""

import unittest
import numpy as np
from ..c0_dynamics.control import DB
from ..c0_dynamics.excitation import prepare, HZ
from ..register_study import open_controls, pressure, channels
from . import study as st, peaks, pulse, repair


def example():
    f = np.array([52.02, 70.3125, 81.88, 125.3, 168.00, 246.75, 351.5, 406.0])
    data = np.random.default_rng(20261217).uniform(-66, -9, (len(f), 12))
    grid = np.stack([np.interp(HZ, pitch * np.arange(12), row) for pitch, row in zip(f, data)])
    return f, data, grid * DB


class Lines(unittest.TestCase):
    def test_exact(self):
        f, data, grid = example()
        a = peaks.recover(grid, f, 10)
        np.testing.assert_allclose(a.exact, data[:, 1:-1], atol=1e-10)
        np.testing.assert_allclose(
            peaks.formula(a, data[:, 0]), (a.log_read - a.exact)[:, :-1], atol=1e-10
        )
        self.assertGreater(np.max(abs(a.linear_read - a.exact)), 1.0)
        self.assertTrue(np.all(a.linear_read >= a.log_read - 1e-11))

    def test_invalid_inputs(self):
        f, _, grid = example()
        with self.assertRaises(ValueError):
            peaks.recover(grid, f - 10, 10)
        with self.assertRaises(ValueError):
            peaks.recover(grid + np.sin(HZ / 25.0), f, 10)
        with self.assertRaises(ValueError):
            repair.plateaus(f * 3, np.zeros((len(f), 10)))
        with self.assertRaises(ValueError):
            peaks.linear_sample(grid, -np.ones((len(f), 10)))

    def test_gain_field(self):
        f, data, grid = example()
        edits = data[:, 1:-1] * 0.13
        d = repair.plateaus(f, edits)
        position = f[:, None] * np.arange(1, 11) / peaks.STEP
        x = peaks.linear_sample(np.exp(grid), position)
        y = peaks.linear_sample(np.exp(grid + DB * d), position)
        np.testing.assert_allclose(np.log(y / x) / DB, edits, atol=1e-11)
        np.testing.assert_array_equal(d[:, 0], 0.0)
        np.testing.assert_array_equal(d[:, -1], 0.0)

    def test_reversal_and_mean(self):
        v = np.array([False, True, True, False, True, True, True, False])
        idx = np.flatnonzero(v)
        b = np.random.default_rng(13).uniform(-1, 1, (3, len(idx), 10))
        r = repair.Corrections(idx, v, None, b, None)
        raw = r.request("111")
        np.testing.assert_allclose(r.request("backward"), raw[[1, 0, 4, 3, 2]])
        np.testing.assert_allclose(r.request("mean").mean(0), raw.mean(0))
        np.testing.assert_allclose(r.request("010"), b[1])
        np.testing.assert_allclose(r.request("inverted"), -raw)
        np.testing.assert_array_equal(r.request("pair")[:, 2:], 0.0)
        np.testing.assert_array_equal(r.request("bass")[:, 1:], 0.0)

    def test_power_and_stationary(self):
        r = st.panel()[0]
        ctl = open_controls.load(r)
        s = prepare(ctl, r["seed"])
        q = repair.plan(ctl, s)
        self.assertGreater(len(q.index), 5)
        self.assertIs(s, repair.apply(s, q.index, q.request("000"), q.want))
        alt = repair.apply(s, q.index, q.request("111"), q.want)
        np.testing.assert_allclose(q.want, pressure.predict(alt)["comb"], atol=1e-15)
        np.testing.assert_array_equal(
            s.magnitude_n[~s.control.voiced], alt.magnitude_n[~s.control.voiced]
        )
        y = pulse.measure(s, q.index[:5], 3)
        np.testing.assert_allclose(
            y["stationary"] - y["filtered"], channels.loss(s, q.hz[:5, :3]), atol=1e-10
        )
