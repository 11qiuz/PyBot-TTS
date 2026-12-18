"""Exercise the public entry point without private voice resources."""

import base64
import http.client
import io
import json
import threading
import unittest
from http.server import HTTPServer
from unittest.mock import patch
import wave

from . import __main__ as app


def wav(seconds=3):
    out = io.BytesIO()
    with wave.open(out, "wb") as track:
        track.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        track.writeframes(bytes(seconds * 8000 * 2))
    return out.getvalue()


class Quickstart(unittest.TestCase):
    def test_input(self):
        app.validate(wav(), "雨停了。")
        for audio, text in (
            (b"invalid", "雨停了。"), (wav(1), "雨停了。"), (wav()[:-2], "雨停了。"),
            (wav(), "[字调 3]雨"), (wav(), " "), (wav(), "雨" * 141),
        ):
            with self.subTest(text=text[:10], size=len(audio)), self.assertRaises(ValueError):
                app.validate(audio, text)

    def test_no_stock_voice(self):
        with patch.object(app, "preflight") as probe:
            with self.assertRaises(ValueError):
                app.render(b"", "雨停了。")
            probe.assert_not_called()

    def test_local_http(self):
        with HTTPServer(("127.0.0.1", 0), app.Handler) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            host = f"127.0.0.1:{server.server_port}"

            def request(method, path, *, data=None, **headers):
                with_client = http.client.HTTPConnection(host, timeout=3)
                try:
                    with_client.request(method, path, data, headers)
                    response = with_client.getresponse()
                    return response.status, response.read(), response.getheader("Content-Type")

                finally:
                    with_client.close()

            try:
                status, html, mime = request("GET", "/")
                self.assertEqual(status, 200)
                self.assertIn(b'type="file"', html)
                self.assertIn("text/html", mime)
                audio = wav()
                body = json.dumps({"text": "雨停了。", "wav": base64.b64encode(audio).decode()})
                with patch.object(app, "render", return_value=audio) as render:
                    headers = {"Content-Type": "application/json", "Origin": f"http://{host}"}
                    self.assertEqual(request("POST", "/synthesize", data=body, **headers),
                                     (200, audio, "audio/wav"))
                    render.assert_called_once_with(audio, "雨停了。")
                    headers["Origin"] = "https://untrusted.example"
                    self.assertEqual(request("POST", "/synthesize", data=body, **headers)[0], 403)
                    self.assertEqual(render.call_count, 1)

                with patch.object(app, "render", side_effect=app.MissingAssets("缺少测试资源")):
                    code, doc, _ = request("POST", "/synthesize", data=body, **{"Content-Type": "application/json"})
                    self.assertEqual(code, 503)
                    self.assertEqual(json.loads(doc)["error"], "缺少测试资源")
            finally:
                server.shutdown()
                worker.join()


if __name__ == "__main__":
    unittest.main()
