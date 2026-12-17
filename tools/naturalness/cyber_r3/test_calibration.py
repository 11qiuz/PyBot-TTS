"""Small synthetic regression tests. No audio corpus, models, GPU or network required."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from .analyse import F5, REAL, V2, V3, V4, crossed_delta, screen
from .ballot import draw
from .checks import summarize
from .collect import VERSION, active, entry_path, load_entry
from .common import GROUPS, PAIRED, SPEAKERS, TRAPS, check_manifest, save
from .distribution import SPLITS, fad, gaussian, indices, psd_root, transform
from .evidence import compare
from .physics import runs
from .probe import TEXTS
from .robustness import balanced
from .trial import timing_positions


def manifest():
    data = {}
    for g in GROUPS:
        rows = []
        for i, sp in enumerate(SPEAKERS):
            n = 10 if g in PAIRED else 9 - int(i == 3 and g != "Real_Ref")
            for j in range(n):
                uid = ("ref" if g == "Real_Ref" else "item") + str(j)
                rows.append(
                    dict(
                        sp=sp,
                        uid=uid,
                        wav=f"wavs/{g}/{sp}_{uid}.wav",
                        text=uid,
                        frames=2000,
                        sha256=g + sp + uid,
                        input_sha256=sp + uid,
                    )
                )
        data[g] = rows
    return data


class ContractTest(TestCase):
    def setUp(self):
        self.mf = manifest()

    def test_manifest(self):
        check_manifest(self.mf)

    def test_disjoint_reference_sources(self):
        self.mf[REAL][0]["input_sha256"] = self.mf["Real_Ref"][0]["input_sha256"]
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            check_manifest(self.mf)

    def test_disordered_speaker(self):
        for g in PAIRED:
            r = self.mf[g]
            r[10], r[11] = r[11], r[10]
        with self.assertRaisesRegex(ValueError, "same 10 prompts"):
            check_manifest(self.mf)

    def test_wrong_utterance(self):
        self.mf[V4][-1]["text"] = "different"
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            check_manifest(self.mf)

    def test_filter_timing(self):
        self.mf[TRAPS[0]][-1]["frames"] -= 1
        with self.assertRaisesRegex(ValueError, "Duration"):
            check_manifest(self.mf)

    def test_wrong_path(self):
        self.mf[V2][0]["wav"] = "../input.wav"
        with self.assertRaisesRegex(ValueError, "Invalid manifest path"):
            check_manifest(self.mf)

    def test_invalidate_score(self):
        r = self.mf[V4][0]
        with TemporaryDirectory() as temp:
            out = Path(temp)
            path = entry_path(out, "mos", r)
            save(path, dict(schema=VERSION, sha256=r["sha256"], a=1.0))
            self.assertEqual(load_entry(out, "mos", r), {"a": 1.0})
            with self.assertRaisesRegex(ValueError, "Stale score"):
                load_entry(out, "mos", dict(r, sha256="changed"))

    def test_cer_and_independent_denominators(self):
        rows = [dict(n=1, edits=1, ecapa=0.2, ind_ecapa=0.7), dict(n=9, edits=2, ecapa=0.8)]
        self.assertEqual(summarize(rows)["cer"], 30.0)
        self.assertEqual(summarize(rows)["ind_ecapa"], 0.7)
        with self.assertRaises(ValueError):
            summarize([])


class FramesTest(TestCase):
    def test_timing_keeps_protected_frames(self):
        core = np.zeros(80, dtype=bool)
        pause = np.zeros_like(core)
        core[9:29] = True
        pause[40:60] = True
        core[66:70] = True
        x = timing_positions(core, pause, 85, 1.15, 1.10)
        self.assertEqual(len(x), 85)
        self.assertTrue(np.all(np.diff(x) > 0))
        np.testing.assert_array_equal(x[:9], np.arange(9))
        np.testing.assert_array_equal(x[32:43], np.arange(29, 40))
        np.testing.assert_array_equal(x[-20:], np.arange(60, 80))
        np.testing.assert_array_equal(timing_positions(core, pause, 80, 1.0, 1.0), np.arange(80))

    def test_no_safe_region(self):
        small = np.ones(9, dtype=bool)
        with self.assertRaises(ValueError):
            timing_positions(small, ~small, 10, 1.11, 1.0)
        with self.assertRaises(ValueError):
            timing_positions(small, small, 9, 1.0, 1.0)

    def test_no_difference_over_inactive_gap(self):
        x = np.array([[0.0, 1.0, 3.0, 0.0, 22.0, 24.0, 28.0]]).T
        mask = np.array([True, True, True, False, True, True, True])
        np.testing.assert_array_equal(transform(x, mask, "d1")[:, 0], [1.0, 2.0, 2.0, 4.0])
        np.testing.assert_array_equal(transform(x, mask, "d2")[:, 0], [1.0, 2.0])
        np.testing.assert_allclose(transform(x, mask, "cmn").mean(), 0.0, atol=1e-10)

    def test_mask_and_true_runs(self):
        x = np.repeat([1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0], 320)
        m = active(x, np.zeros((9, 5)))
        self.assertEqual(list(runs(m, 3)), [slice(0, 3), slice(4, 8)])
        with self.assertRaises(ValueError):
            active(np.zeros_like(x), m)

    def test_psd_distance(self):
        x = np.random.default_rng(42).normal(size=(15, 6))
        x[:, 0] = x[:, 1]
        mu, c = gaussian(x)
        root = psd_root(c)
        np.testing.assert_allclose(root @ root, c, atol=1e-10)
        self.assertAlmostEqual(fad(mu, c, mu, c, root), 0.0, places=8)
        self.assertAlmostEqual(fad(mu + 1.0, c, mu, c, root), 6.0, places=8)

    def test_split_resets_with_speaker(self):
        rows = [dict(sp=s) for s in SPEAKERS[:2] for _ in range(3)]
        self.assertEqual(indices(rows, "odd"), [0, 2, 3, 5])
        self.assertEqual(indices(rows, "even"), [1, 4])

    def test_balanced_matching(self):
        r = "Real_Ref"
        x = [np.random.default_rng(i).normal(size=(7 + i, 4)) for i in range(4)]
        rows = [dict(sp=s) for s in SPEAKERS]
        res = balanced({r: x, V4: x}, {r: rows, V4: rows}, repeats=2)
        self.assertEqual(res["frames_per_voice"], 7)
        for arm in res["scores"]:
            self.assertAlmostEqual(arm[V4], 0.0, places=8)


class ScreenTest(TestCase):
    def setUp(self):
        self.q = {V2: 0.0, V3: 1.0, V4: 2.0, F5: 6.0, REAL: 7.0, **dict.fromkeys(TRAPS, 0.3)}
        self.s = {g: dict.fromkeys(SPLITS, v) for g, v in self.q.items()}

    def test_sign_and_ratio(self):
        a = screen(self.q, self.s, 1)
        b = screen(
            {k: -x for k, x in self.q.items()},
            {k: {s: -x for s, x in v.items()} for k, v in self.s.items()},
            -1,
        )
        self.assertEqual(a.pop("direction"), 1)
        self.assertEqual(b.pop("direction"), -1)
        self.assertEqual(a, b)
        self.assertEqual(a["status"], "STRONG")
        self.assertAlmostEqual(a["max_filter_fraction"], 0.05)

    def test_filter_gain_vs_damage(self):
        self.q[TRAPS[1]] = -6.0
        self.q[TRAPS[2]] = 1.4
        r = screen(self.q, self.s, 1)
        self.assertTrue(r["passes_original"])
        self.assertFalse(r["passes_strict"])
        self.assertEqual(r["status"], "FILTER_SENSITIVE")
        self.assertAlmostEqual(r["max_absolute_fraction"], 1.0)

    def test_cannot_rank_missing_or_zero_gap(self):
        self.assertEqual(screen(self.q, self.s, 1, False)["status"], "INCOMPLETE")
        self.q[F5] = self.q[REAL]
        self.assertIsNone(screen(self.q, self.s, 1)["gap_ratio"])
        self.q[F5] = self.q[V2]
        self.assertIsNone(screen(self.q, self.s, 1)["max_filter_fraction"])

    def test_unstable_split_excluded(self):
        self.s[V4]["even"] = self.q[F5] + 0.1
        self.assertEqual(screen(self.q, self.s, 1)["status"], "UNSTABLE_SPLITS")

    def test_crossed_pairing(self):
        mf = manifest()
        mf[V4].reverse()
        scores = {V4: np.arange(40)[::-1] + 1.0, V3: np.arange(40, dtype=float)}
        r = crossed_delta(scores, mf, V4, V3, repeats=100)
        self.assertEqual(r["ci95"], [1.0, 1.0])
        self.assertEqual(r["positive"], 40)
        scores[V4][2] = np.nan
        self.assertIsNone(crossed_delta(scores, mf, V4, V3))


class ListeningTest(TestCase):
    def test_new_prompts_and_paired_cer(self):
        self.assertEqual(len(set(TEXTS)), 24)
        rows = [
            dict(sp=sp, uid=str(i), text=t, n=len(t), edits=1)
            for sp in SPEAKERS
            for i, t in enumerate(TEXTS)
        ]
        copies = [dict(r, edits=0) for r in rows]
        diff = compare({"new24": copies}, {"new24": rows}, repeats=250)
        self.assertEqual(diff["delta_edits"], -96)
        self.assertLess(diff["ci95_pp"][1], 0.0)
        self.assertAlmostEqual(diff["delta_cer_pp"], -2400.0 / sum(map(len, TEXTS)))
        copies[0]["uid"] = "wrong"
        with self.assertRaises(ValueError):
            compare({"new24": copies}, {"new24": rows})

    def test_balanced_blind_pairs(self):
        for seed in (1, 20261214, 42):
            trials = draw(manifest(), "Joint", seed)
            self.assertEqual(len(trials), 20)
            self.assertEqual(len({(t["sp"], t["uid"]) for t in trials[:16]}), 16)
            for i in range(4):
                group = [r for r in trials[:16] if r["pair"] == i]
                self.assertEqual({r["sp"] for r in group}, set(SPEAKERS))
                self.assertEqual(sum(r["a"] == group[0]["a"] for r in group), 2)
            self.assertEqual({t["sp"] for t in trials[16:]}, set(SPEAKERS))
            for r in trials[16:]:
                prev = trials[r["repeat"]]
                self.assertEqual((r["a"], r["b"], r["uid"]), (prev["b"], prev["a"], prev["uid"]))
