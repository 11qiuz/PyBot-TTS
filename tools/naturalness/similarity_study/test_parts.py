"""Independent polynomial cases for the SV8 inference layer."""

from __future__ import annotations
from math import comb
import unittest
import numpy as np
from . import part_results as part, part_check as pc, observations as ob


class Exchange(unittest.TestCase):
    def test_factorial_weights(self):
        a, p = part.coefficients()
        self.assertEqual(len(p), 10)
        for i, axis in enumerate(pc.AXES):
            for j, arm in enumerate(pc.ARMS):
                cardinality = arm.count("1") - int(arm[i])
                sign = 1 if arm[i] == "1" else -1
                self.assertAlmostEqual(
                    a[axis]["average"][j], sign / (5 * comb(4, cardinality)), places=14
                )

    def test_known_nonlinear_contributions(self):
        bits = np.asarray([[int(u) for u in k] for k in pc.ARMS], float)
        clock, pitch, power, spectrum, mix = bits.T
        # Individual effects, a two-way interaction and a three-way interaction.
        score = 1 + clock - 0.5 * pitch + 2 * power * spectrum - 3 * clock * pitch * mix
        v = np.arange(1, 6)
        parts, pairs, err = part.measure(score[:, None] * v, len(v))
        self.assertLess(err, 1e-12)
        for name, coefficient in zip(pc.AXES, [0, -1.5, 1, 1, -1], strict=True):
            np.testing.assert_allclose(parts[name]["average"], coefficient * v, atol=1e-12)
        np.testing.assert_allclose(parts["power"]["first"], 0, atol=1e-12)
        np.testing.assert_allclose(parts["power"]["last"], 2 * v)
        np.testing.assert_allclose(pairs["power_spectrum"], 2 * v)
        np.testing.assert_allclose(pairs["clock_pitch"], -1.5 * v)
        np.testing.assert_allclose(pairs["pitch_power"], 0, atol=1e-12)
        with self.assertRaises(ValueError):
            part.measure(np.zeros((31, 5)), 5)

    def test_offline_dry_grid(self):
        data = []
        vectors = {}
        rng = np.random.default_rng(201)
        counts = [14] * 14 + [13] * 8
        self.assertEqual(sum(counts), 300)
        for k in (*pc.ARMS, *pc.PITCH):
            clock = int(k[0]) if k in pc.ARMS else pc.PITCH.index(k)
            pitch = int(k[1]) if k in pc.ARMS else 1 - clock
            for j, n in enumerate(counts):
                h = f"{k}_{j}"
                cmd = 100 + pitch * 10 + j
                r = dict(
                    cell=k,
                    clock=clock,
                    arm="s" + k,
                    uid=f"u{j:02d}",
                    seed=2026,
                    sp="welt",
                    text=f"句{j}",
                    n=n,
                    edits=int(rng.integers(0, 5)),
                    frames=2000 + clock,
                    voiced=str(clock),
                    target="welt",
                    command=cmd,
                    sha256=h,
                    f50=cmd + 0.1,
                    guarded=0,
                    offset=0,
                    seconds=1 + clock,
                    range_st=5,
                    rms_db=-20,
                    at_limit=0,
                    voiced_s=0.9,
                )
                vectors[h] = {}
                for m in ob.MODELS:
                    x = rng.normal(size=12)
                    x /= np.linalg.norm(x)
                    vectors[h][m] = x
                    for i, f in enumerate(("prompt", "ind", "f5ref")):
                        r[m + "_" + f] = x[i]
                data.append(r)
        out, rows, eff = part.analyze(data, vectors)
        self.assertEqual(len(out["groups"]), 34)
        self.assertEqual(len(rows), 22 * 13)
        self.assertEqual(len(eff), 26 * 13)
        self.assertLess(max(x["max_sum_error"] for x in out["contributions"].values()), 1e-10)
        for field in ("text", "n", "frames", "uid", "command", "voiced"):
            with self.assertRaises(ValueError):
                part.grid([{**data[0], field: 9999}, *data[1:]])
        with self.assertRaises(ValueError):
            part.grid(data[:-1])


if __name__ == "__main__":
    unittest.main()
