"""Polarity and time controls, calibration, file integrity and refusal to overwrite."""

from __future__ import annotations
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
import numpy as np
from . import calibration as cal, facets as fc, bias_audit, say, verify_bundle as vb


class StageTests(unittest.TestCase):
    def test_partition(self):
        q = {"system": np.linspace(-2.0, 4.0, fc.COUNT)}
        self.assertTrue(
            np.allclose(sum(cal.part(q, k) for k in ("bass", "rest", "high")), q["system"])
        )
        self.assertTrue(np.allclose(cal.part(q, "opposite"), -q["system"]))
        self.assertTrue(np.all(cal.BASS * cal.HIGH == 0))
        with self.assertRaises(ValueError):
            cal.part(q, "unknown")

    def test_cost(self):
        x = np.arange(13.0).reshape((13, 1))
        w = np.arange(13.0)
        a = bias_audit.cost(x, x, w)
        b = bias_audit.cost(x, -x, w)
        self.assertEqual(a["after"], 0.0)
        self.assertAlmostEqual(b["cost"], -3.0 * a["cost"])
        self.assertTrue(b["gain"] < 0 < a["gain"])
        with self.assertRaises(ValueError):
            bias_audit.cost(x, x, np.zeros(13))

    def test_no_overwrite(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "test.wav"
            samples = 0.53 * np.sin(np.arange(753))
            hello = say.publish(samples, p)
            self.assertEqual(say.publish(samples, p), hello)
            with self.assertRaises(FileExistsError):
                say.publish(-samples, p)
            self.assertEqual(say.encode(samples), p.read_bytes())
            with self.assertRaises(ValueError):
                say.publish(samples, p.with_suffix(".tmp"))
            with self.assertRaises(ValueError):
                say.encode(np.array([np.nan]))

    def test_manifest(self):
        prefix = "a" * 64 + "  "
        for name in ("../x", "a/b/../c", "C:/x", "a\\b", "/x", "x:stream", "sha256.txt", "x."):
            with self.assertRaises(ValueError):
                vb.manifest((prefix + name + "\n").encode("utf8"))
        one = prefix + "a/b.wav\n"
        self.assertEqual(vb.manifest(one.encode("utf8")), {"a/b.wav": "a" * 64})
        with self.assertRaises(ValueError):
            vb.manifest((one + one.upper()).encode("utf8"))
