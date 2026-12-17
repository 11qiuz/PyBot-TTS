"""Table structure and confusion accounting must be checked independently of the plots."""

from unittest import TestCase

import numpy as np

from . import audit, diagnostics, study


class Accounting(TestCase):
    def test_crossing_point(self):
        known = {"loss": 0.0, "regular": 2.0}
        fitted = {"loss": 1.0, "regular": 1.0}
        d = diagnostics.tie(known, fitted)
        self.assertEqual(d["critical_multiplier"], 0.25)
        self.assertEqual(d["total_change"], -3.0)
        self.assertEqual(d["penalty_saved"], 4.0)
        self.assertIsNone(diagnostics.tie(fitted, known)["critical_multiplier"])
        self.assertIsNone(diagnostics.tie(known, known)["critical_multiplier"])

    def test_speaker_leverage(self):
        x = np.full((6, 12), -1.0)
        x[5] = 7
        d = diagnostics.deletion(x)
        self.assertEqual(d["negative"], 60)
        self.assertEqual(d["lower_speakers"], 5)
        self.assertGreater(d["mean"], 0)
        self.assertEqual(d["median"], -1.0)
        self.assertEqual(d["omit_one_low"], -1.0)
        self.assertGreater(d["omit_one_high"], 0)
        with self.assertRaises(ValueError):
            diagnostics.deletion(x[:5])

    def test_inventory(self):
        self.assertEqual((len(audit.POSITIVE), len(audit.REAL)), (11, 22))
        for panel, main, count in [
            (audit.POSITIVE, study.PLANTED, 8),
            (audit.REAL, study.REAL, 20),
        ]:
            self.assertEqual(len(set(main)), count)
            for a, b, k in main:
                self.assertIn(a, panel)
                self.assertIn(b, panel)
                self.assertNotEqual(a, b)
                self.assertTrue(k)

    def test_nonfinite(self):
        for x in (np.inf, -np.inf, np.nan):
            with self.assertRaises(ValueError):
                audit.near(x, x)
            with self.assertRaises(ValueError):
                audit.near(0, x)
            with self.assertRaises(ValueError):
                audit.near(x, 0)

    def test_witness_and_steps(self):
        row = dict(steps=0, q_raw=0.0, r=0.0, s=0.0, power=0.0, m=0.0, loss=1e-8, regular=0.01)
        audit.check_case("witness", row)
        for k in ("q_raw", "r", "s", "power", "m"):
            with self.assertRaises(ValueError):
                audit.check_case("witness", {**row, k: 1e-10})
        for n in (0, -1, 22.5, 23):
            with self.assertRaises(ValueError):
                audit.check_case("full_plain22", {**row, "steps": n})
        with self.assertRaises(ValueError):
            audit.check_case("full_plain66", {**row, "steps": 66, "loss": 0.012})

    def test_disjoint_confusions(self):
        row = dict(
            steps=66,
            q_raw=0.02,
            r=0.05,
            s=0.06,
            power=1,
            m=0.04,
            loss=0.03,
            regular=0.05,
            cm_lost=0.01,
            cm_extra=0.025,
            cm_gross=0.015,
            cm_mismatch=0.05,
        )
        audit.check_case("full_rank66", row)
        for change in (
            dict(cm_mismatch=0.035),
            dict(cm_lost=-0.01, cm_mismatch=0.03),
            dict(cm_gross=np.nan),
        ):
            with self.assertRaises(ValueError):
                audit.check_case("full_rank66", {**row, **change})
