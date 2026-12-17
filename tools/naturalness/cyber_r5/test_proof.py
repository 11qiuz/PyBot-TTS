"""Evidence tests with synthetic rows and tiny temporary files only."""

from __future__ import annotations

import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import wave

from tools.naturalness.cyber_r3.common import SPEAKERS, save, sha

from .corpus import FRESH
from .release_data import VARIANTS, grid
from .report import paired, sentence_type
from .run import CORPORA, batches, jobs, pending, run


def rows(n=3, **values):
    return [
        dict(sp=sp, uid=f"x{i}", text=f"例句{i}", n=i + 1, **values) for sp in SPEAKERS for i in range(n)
    ]


class PairTests(TestCase):
    def test_count_weighting_and_sign(self):
        a = rows(edits=2, DNSMOS=4.1)
        b = rows(edits=1, DNSMOS=3.8)
        for x in (a, b):
            for item in x:
                item["ind_ecapa"] = 0.5 if item["sp"] != "sparkle" else None
        one = paired({"set": a}, {"set": b}, repeats=100)
        self.assertEqual(one["more_errors"], 12)
        self.assertEqual(one["delta_edits"], 12)
        self.assertEqual(one["cer"]["delta"], 50)
        self.assertAlmostEqual(one["DNSMOS"]["delta"], 0.3)
        self.assertEqual(one["ind_ecapa"]["speakers"], list(SPEAKERS[:3]))
        self.assertEqual(one["ind_ecapa"]["ci95"], [0, 0])
        self.assertEqual(one, paired({"set": a}, {"set": b}, repeats=100))

    def test_incomplete_or_stale_rows_are_rejected(self):
        a = rows(edits=0, DistillMOS=4)
        for altered in (a[:-1], a[:1] + a[:-1], a[::-1]):
            with self.assertRaises(ValueError):
                paired({"set": a}, {"set": altered})
        with self.assertRaises(ValueError):
            paired({"set": a[:-1]}, {"set": a[:-1]})
        for value in (None, math.nan):
            b = [dict(x) for x in a]
            b[2]["DistillMOS"] = value
            with self.assertRaises(ValueError):
                paired({"set": b}, {"set": b})

    def test_no_partial_mos_in_a_pooled_result(self):
        short = rows(edits=0, UTMOSv2=3)
        other = rows(edits=0)
        data = {"a": short, "b": other}
        summary = paired(data, data, repeats=25)
        self.assertNotIn("UTMOSv2", summary)
        self.assertEqual(summary["cer"]["ci95"], [0, 0])
        self.assertEqual(summary["tied"], 24)

    def test_sentence_types(self):
        for text, expected in (
            ("到了吗。", "questions"),
            ("你也去？", "questions"),
            ("十七点整。", "numbers"),
            ("三号门见。", "short"),
            ("今天回家的时候顺手给我买两个苹果吧。", "long"),
        ):
            self.assertEqual(sentence_type(dict(text=text, n=len(text) - 1)), expected)


class GridTests(TestCase):
    def test_earlier_controls_and_resume(self):
        plan = jobs(CORPORA, VARIANTS)
        self.assertNotIn(("dev10", "Clear"), plan)
        self.assertIn((FRESH, "Clear"), plan)
        self.assertEqual(len(plan), 6 * 7 + 10)
        self.assertEqual(
            sum(len(names) * len(arms) for (_, names), arms in batches(plan).items()), len(plan)
        )
        with self.assertRaises(ValueError):
            run("report", sets=["dev10"])

    def test_changed_recording_or_manifest_cannot_be_reused(self):
        row = dict(sp="studio", text="等一下。", uid="a", corpus="dev10", seed=2026, frames=60)
        group = "dev10_Casual"
        with TemporaryDirectory() as folder, patch(
            "tools.naturalness.cyber_r5.release_data.lines", return_value=[row]
        ):
            root = Path(folder)
            item = ("dev10", "Casual")
            wav = root / "wavs" / group / "studio_a.wav"
            wav.parent.mkdir(parents=True)
            with wave.open(str(wav), "wb") as w:
                w.setparams((1, 3, 24000, 0, "NONE", "not compressed"))
                w.writeframes(bytes(180))
            row.update(wav=wav.relative_to(root).as_posix(), sha256=sha(wav))
            mf = root / "mf" / (group + ".json")
            save(mf, [row])
            self.assertFalse(list(pending(root, root, root, [item])))
            for key, invalid in dict(seed=3, frames=59, sp="welt", sha256="0" * 64).items():
                save(mf, [{**row, key: invalid}])
                with self.assertRaises(ValueError):
                    grid(root, root, root, *item)
                self.assertEqual(list(pending(root, root, root, [item])), [item])
            save(mf, [row])
            wav.write_bytes(b"different audio")
            self.assertEqual(list(pending(root, root, root, [item])), [item])

    def test_cpu_and_gpu_phases_are_disjoint(self):
        with patch("tools.naturalness.cyber_r5.run.invoke") as invoke, patch(
            "tools.naturalness.cyber_r5.run.grid"
        ):
            run("score", sets=("dev10",), variants=("Connected", "Casual"))
        calls = [call.args for call in invoke.call_args_list]
        self.assertEqual([x[0] for x in calls], ["check", "quality", "check", "quality", "quality"])
        self.assertEqual(calls[-1][2:4], ("w2v", "dev10_Connected"))
        self.assertNotIn("dev10_Casual", calls[-1])
