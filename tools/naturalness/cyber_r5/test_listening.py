"""Test the listening package with tiny synthetic WAVs and no enrollment assets."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import wave
from zipfile import ZipFile

from tools.naturalness.cyber_r3.common import save, sha

from . import listening as lib
from .stories import Line


def emit(file, frames, width=3):
    file.parent.mkdir(exist_ok=True, parents=True)
    with wave.open(str(file), "wb") as out:
        out.setparams((1, width, 24000, 0, "NONE", "not compressed"))
        out.writeframes(frames)


class ListeningTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "takes").mkdir()

    def sample(self, integer):
        raw = integer.to_bytes(3, "little", signed=True) * 200
        source = self.root / f"{integer}.wav"
        emit(source, raw)
        row = dict(sha256=sha(source), frames=200, seed=101)
        return lib.take(self.root, source, row), source, row

    def test_signed_pcm24_and_rejected_truncation(self):
        item, source, row = self.sample(-(2**23))
        self.assertEqual(lib.payload(source), b"\x00\x00\x80" * 200)
        self.assertEqual(item["wave"], [89] * 140)
        self.assertEqual(lib.envelope(bytes(3)), [0] * 140)
        with self.assertRaises(ValueError):
            lib.take(self.root, source, {**row, "frames": 201})
        source.write_bytes(source.read_bytes()[:-2])
        with self.assertRaisesRegex(ValueError, "Short read"):
            lib.payload(source)
        emit(source, bytes(300), 2)
        with self.assertRaisesRegex(ValueError, "PCM24"):
            lib.payload(source)

    def test_read_only_check_cannot_repair_tampering(self):
        item, source, row = self.sample(7)
        dest = self.root / item["file"]
        dest.write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "changed take"):
            lib.take(self.root, source, row, check=True)
        self.assertEqual(dest.read_bytes(), b"invalid")
        self.assertEqual(lib.take(self.root, source, row), item)
        self.assertEqual(lib.take(self.root, source, row, check=True), item)

    def test_caption_and_gap_must_match(self):
        path = self.root / "stories" / "Demo.wav"
        raw = bytes(24 * 3) + b"\x04\x01\x00" * 240
        emit(path, raw)
        entry = dict(
            text="落",
            script="落[la4]",
            frames=240,
            seed=8120,
            speaker="studio",
            rate=1.0,
            engine="spoken_r5_1",
            mode="casual",
            gap_ms=1,
            offset=24,
        )
        meta = dict(
            title="试读",
            kind="台词",
            file="stories/Demo.wav",
            frames=264,
            sha256=sha(path),
            sample_rate=24000,
            cues=[entry],
        )

        def check():
            save(path.with_suffix(".json"), meta)
            return lib.check_story(self.root, "Demo", "试读", "台词", [Line("落[la4]", 1)], number=0)

        self.assertEqual(check()["cues"][0]["text"], "落")
        for key, bad in [("offset", 29), ("seed", 8121), ("text", "错"), ("engine", "other")]:
            with patch.dict(entry, {key: bad}), self.assertRaises(ValueError):
                check()
        emit(path, b"\x01" + raw[1:])
        meta["sha256"] = sha(path)
        with self.assertRaisesRegex(ValueError, "join"):
            check()

    def test_two_original_pcm_segments_with_a_silent_gap(self):
        x, f1, _ = self.sample(40)
        y, f2, _ = self.sample(-4001)
        row = dict(id="u", text="同一句", voices={"welt": {"Natural": x, "Connected": y}})
        data = dict(tables={"dev10": [row]})
        config = [("One", "dev10", "u", "welt", ("Natural", "Connected"))]
        with patch.object(lib, "REELS", config):
            lib.make_reels(self.root, data)
            file = self.root / "compare" / "One.wav"
            raw = lib.payload(f1) + bytes(3 * 14400) + lib.payload(f2)
            self.assertEqual(lib.payload(file), raw)
            lib.make_reels(self.root, data, check=True)
            emit(file, raw[:-3] + bytes(3))
            with self.assertRaisesRegex(ValueError, "comparison"):
                lib.make_reels(self.root, data, check=True)

    def test_portable_archive_is_self_contained_and_safe_for_script_text(self):
        x, _, _ = self.sample(2)
        y, _, _ = self.sample(3)
        z, _, _ = self.sample(4)

        def table(item):
            return [dict(id="u", text="</script>&一", voices={"studio": {"Casual": item}})]

        tables = dict(dev10=table(x), scenes=table(y), room24=table(z))
        data = dict(stories=[], tables=tables, count=3)
        lib.portable(self.root, data)
        archive = self.root / lib.PORTABLE
        lib.portable(self.root, data, check=True)
        with ZipFile(archive) as packed:
            self.assertNotIn(z["file"], packed.namelist())
            self.assertEqual(packed.testzip(), None)
            for item in packed.read("SHA256.txt").decode().splitlines():
                hashcode, filename = item.split("  ")
                self.assertEqual(sha256(packed.read(filename)).hexdigest(), hashcode)
            html = packed.read("Start.html").decode("utf-8")
            body = html.split('id="samples">')[1].split("</script>")[0]
            self.assertNotIn("<", body)
            parsed = json.loads(body)
            self.assertEqual(parsed["count"], 2)
            self.assertEqual(parsed["tables"]["scenes"][0]["text"], "</script>&一")
            self.assertEqual([s["file"] for s in lib.all_takes(parsed)], [x["file"], y["file"]])
        with ZipFile(archive, "a") as packed:
            packed.writestr("other.txt", b"unexpected")
        with self.assertRaisesRegex(ValueError, "archive"):
            lib.portable(self.root, data, check=True)
