"""Small, synthetic data only. No speech models or offline evaluators."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import numpy as np

from tools.naturalness.cyber_r3.common import SPEAKERS, read, sha
from tools.naturalness.cyber_r4.say import write_wave
from tools.naturalness.cyber_r5.listening import payload
from .corpus import ARMS, CLONE, DETAILED, FRESH, NEURAL, SETS
from .diagnostics import align, base, classify, diagnose
from .listening import active_level, pack, page, portable
from .reels import PAUSE, join
from .report import aggregate, load_grid


class TestEdits(unittest.TestCase):
    def test_positions_and_ties(self):
        self.assertEqual(align("我听见了", "我听了"), [(3, None, "见", "")])
        self.assertEqual(align("", "哎"), [(None, 1, "", "哎")])
        self.assertEqual(align("好好", "好"), [(1, None, "好", "")])
        self.assertEqual(align("外头", "外头"), [])
        self.assertEqual(align("已经给了", "以经给了"), [(1, 1, "已", "以")])

    def test_lexical_not_acoustic(self):
        self.assertEqual(base("lǚ"), "lu\u0308")
        self.assertNotEqual(base("lǚ"), base("lù"))
        self.assertEqual(classify("林", "临"), "single_same")
        self.assertEqual(classify("已", "以"), "first_same")
        self.assertEqual(classify("1", "一"), "unlisted")
        self.assertEqual(classify("", "儿"), "insertion")
        self.assertEqual(classify("猫", ""), "deletion")

    def test_cer_is_preserved(self):
        row = dict(
            corpus=FRESH,
            variant="Narration",
            sp="studio",
            uid="a",
            sha256="abc",
            text="戴上。",
            prediction="带上。",
            n=2,
            edits=1,
        )
        counts, details = diagnose([row], [("戴上", "带上")])
        self.assertEqual(counts["groups"][FRESH + "_Narration"]["single_same"], 1)
        self.assertEqual(details[0]["target"], "戴")
        self.assertEqual(row["edits"], 1)
        with self.assertRaises(ValueError):
            diagnose([row], [("戴上", "戴上")])


class TestReport(unittest.TestCase):
    @staticmethod
    def fake_scores():
        outputs = {}
        for a in [*ARMS, NEURAL]:
            data = outputs[a] = {}
            for n in SETS if a != NEURAL else ["dev10"]:
                data[n] = []
                cloned = a in CLONE or a == NEURAL
                for sp in SPEAKERS if cloned else ("studio",):
                    for i in range(2):
                        independent = cloned and sp != "sparkle"
                        row = dict(
                            uid=f"{n}_{i}",
                            sp=sp,
                            n=10,
                            text="某句话",
                            edits=int(a == "Connected"),
                            DistillMOS=4.0,
                            DNSMOS=3.0,
                            ind_ecapa=0.5 if independent else None,
                            ind_campp=0.45 if independent else None,
                        )
                        if n in DETAILED:
                            row["UTMOSv2"] = 2.5
                        data[n].append(row)
        return outputs

    def test_coverage_and_missing_fields(self):
        scripts = [dict(uid=f"{FRESH}_{i}", category=f"cut{i}") for i in range(2)]
        with mock.patch(__package__ + ".report.lines", return_value=scripts):
            result = aggregate(self.fake_scores(), repeats=10)
        self.assertNotIn("UTMOSv2", result["pooled"]["all"]["Narration"])
        self.assertEqual(result["pooled"]["development"]["Calibrated"]["UTMOSv2"], 2.5)
        self.assertEqual(result["by_category"]["Connected"]["cut0"]["count"], 4)
        pair = result["pair"][FRESH]["Calibrated_vs_Connected"]
        self.assertEqual(pair["cer"]["delta"], -10)
        self.assertEqual(pair["delta_edits"], -8)
        self.assertNotIn("sparkle", pair["ind_campp"]["speakers"])
        self.assertIn("Calibrated_vs_F5_Direct", result["pair"]["dev10"])
        self.assertNotIn(NEURAL, result["pooled"]["all"])
        with self.assertRaises(ValueError):
            load_grid(None, FRESH, NEURAL, "unused")


class TestOffline(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name)

    def test_active_level_and_silence(self):
        path = self.dest / "foo.wav"
        write_wave(path, np.r_[np.zeros(4800), np.tile([0.25, -0.25], 4800)], 24000)
        self.assertEqual(active_level(payload(path)), 0.25)
        with self.assertRaises(ValueError):
            active_level(bytes(480 * 3))

    def test_comparisons_preserve_odd_lengths(self):
        inputs = []
        for j in (1, 2):
            path = self.dest / f"{j}.wav"
            write_wave(path, np.full(100 + j, 0.05 * j), 24000)
            inputs.append((str(j), path, dict(sha256=sha(path), frames=100 + j)))
        join(self.dest, "test", "一二", inputs, check=False)
        join(self.dest, "test", "一二", inputs, check=True)
        x = payload(self.dest / "compare/test.wav")
        self.assertEqual(x, payload(inputs[0][1]) + bytes(3 * PAUSE) + payload(inputs[1][1]))
        path = self.dest / "compare/test.json"
        self.assertEqual(read(path)["takes"][1]["offset"], 101 + PAUSE)
        write_wave(self.dest / "compare/test.wav", np.zeros(203 + PAUSE), 24000)
        with self.assertRaises(ValueError):
            join(self.dest, "test", "一二", inputs, check=True)

    def test_media_identity_portability_and_escaping(self):
        file = self.dest / "a.wav"
        write_wave(file, np.ones(241) * 0.03, 24000)
        record = dict(file="a.wav", sha256=sha(file))
        tables = {"a": [dict(text="</script>&", voices={"studio": {"Narration": record}})]}
        data = pack(dict(tables=tables, stories=[], checksum="abc"), ["a"])
        self.assertEqual(data["count"], 1)
        home = page(data)
        self.assertNotIn(b"</script>&", home)
        self.assertIn(b"\\u003c/script\\u003e\\u0026", home)
        portable(self.dest, data, home, check=False)
        portable(self.dest, data, home, check=True)
        with self.assertRaises(ValueError):
            portable(self.dest, data, home + b"?", check=True)
        record["sha256"] = "other"
        self.assertNotEqual(data["id"], pack(data, ["a"])["id"])
