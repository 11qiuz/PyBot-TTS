"""Offline verification must reject damaged, incomplete, or conflicting snapshots."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from . import recovery


def register(items):
    return "".join(f"{sha256(v).hexdigest()}  {k}\n" for k, v in sorted(items.items())).encode()


class Recovery(TestCase):
    def test_names(self):
        raw = register({"folder/a": b"1"})
        self.assertEqual(list(recovery.parse(raw)), ["folder/a"])
        for name in ("../a", "//host/name", "C:/x", "x:y", "a/b/../c", "x\\y", "SHA256.txt"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                recovery.parse(register({name: b"1"}))
        for content in [raw * 2, register({"A": b"1", "a": b"2"}), b""]:
            with self.assertRaises(ValueError):
                recovery.parse(content)

    @patch.object(recovery, "STAGES", (("C0", "earlier.txt", 2),))
    def test_independent_digests(self):
        stage = register({"恢复说明.txt": b"note", "sub/a": b"A"})
        baseline = {"earlier.txt": b"note", "sub/a": b"A", "snapshots/C0.sha256": stage}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bundle.zip"

            def emit(record, written):
                with ZipFile(path, "w") as z:
                    for k in sorted(written):
                        z.writestr(k, written[k])
                    z.writestr("SHA256.txt", register(record))
                value = sha256(path.read_bytes()).hexdigest()
                path.with_suffix(".zip.sha256").write_text(
                    f"{value}  {path.name}\n", encoding="ascii"
                )
                return value

            digest = emit(baseline, baseline)
            self.assertEqual(recovery.validate(path), (digest, 3))
            self.assertEqual(recovery.validate(path, digest.upper()), (digest, 3))
            with self.assertRaises(ValueError):
                recovery.validate(path, "0" * 64)
            wrong = {**baseline, "sub/a": b"B"}
            for content, actual in (
                (baseline, wrong),
                (wrong, wrong),
                (baseline, {**baseline, "hidden": b"unlisted"}),
            ):
                emit(content, actual)
                with self.assertRaises(ValueError):
                    recovery.validate(path)
