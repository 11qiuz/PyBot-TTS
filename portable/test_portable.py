"""Lightweight release smoke tests. No research environment or browser required."""
from __future__ import annotations

import base64
import hashlib
from http.client import HTTPConnection
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
import wave

import numpy as np

from portable.build import allowed
from portable.desktop import Studio, encode, make_server


class DemoEngine:
    def render(self, text, key, seed, gap, reference):
        return np.array([0, 0.125, -0.125, 0]), {"engine": "Demo", "speaker": key}


class PortableTests(unittest.TestCase):
    def test_inventory(self):
        files = set(allowed())
        self.assertTrue({Path("portable") / s for s in ("desktop.py", "reader.py", "studio.html")} <= files)
        self.assertFalse(any("voices" in p.parts or "samples" in p.parts
                             for p in files))

    def test_audio_guard(self):
        for data in ([], [0], [float("nan")], [1.1], [[0.1]]):
            with self.assertRaises(ValueError):
                encode(data)

    def test_render_and_invalid_controls(self):
        with TemporaryDirectory() as tmp:
            studio = Studio(Path(tmp) / "输出 01")
            studio.engine = DemoEngine()
            for opts in ({"seed": -1}, {"seed": True}, {"gap": 7}, {"gap": 0}, {"reference": b"X"}):
                with self.assertRaises(ValueError):
                    studio.run("雨停了。", "female", **opts)
            with self.assertRaises(ValueError):
                studio.run("雨停了。", "../x")
            meta, data = studio.run("雨停了。", "female")
            repeat, again = studio.run("雨停了。", "female")
            self.assertNotEqual(meta["file"], repeat["file"])
            self.assertEqual(data, again)
            target = studio.folder / meta["file"]
            self.assertEqual(target.read_bytes(), data)
            self.assertEqual(json.loads(target.with_suffix(".json").read_text(encoding="utf-8")), meta)
            self.assertEqual(hashlib.sha256(data).hexdigest(), meta["sha256"])
            with wave.open(io.BytesIO(data)) as stream:
                self.assertEqual(stream.getparams()[:4], (1, 3, 24000, 4))

    def test_same_origin(self):
        with TemporaryDirectory() as tmp:
            studio = Studio(tmp)
            studio.engine = DemoEngine()
            with make_server(studio) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    def call(method, path, headers, body=None):
                        conn = HTTPConnection(*server.server_address, timeout=10)
                        try:
                            conn.request(method, path, body, headers)
                            r = conn.getresponse()
                            return r.status, r.read().decode("utf-8")
                        finally:
                            conn.close()
                    self.assertEqual(call("GET", "/", {"Host": "invalid.invalid"})[0], 403)
                    status, page = call("GET", "/", {})
                    self.assertEqual(status, 200)
                    config = json.loads(re.search(r"const config = (.+);", page).group(1))
                    body = json.dumps(dict(text="你好", voice="male", seed=14401))
                    h = {"Content-Type": "application/json"}
                    self.assertEqual(call("POST", "/render", h, body)[0], 403)
                    h["X-Studio"] = config["ticket"]
                    foreign = dict(h, Origin="https://invalid.invalid")
                    self.assertEqual(call("POST", "/render", foreign, body)[0], 403)
                    status, result = call("POST", "/render", h, body)
                    self.assertEqual(status, 200)
                    obj = json.loads(result)
                    self.assertEqual((Path(tmp) / obj["file"]).read_bytes(), base64.b64decode(obj["audio"]))
                finally:
                    server.shutdown()
                    thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
