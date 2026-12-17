"""Exercise integrity checks without reading or changing saved releases."""

from __future__ import annotations
from hashlib import sha256
from io import BytesIO
from unittest import TestCase
from zipfile import ZipFile
from . import verify_bundle as verify


def listing(name="test", body=b"abc"):
    return f"{sha256(body).hexdigest()}  {name}\n".encode("utf8")


def bundle(actual, index):
    s = BytesIO()
    with ZipFile(s, "w") as z:
        for k, x in actual:
            z.writestr(k, x)
        z.writestr("SHA256.txt", index)
    s.seek(0)
    return ZipFile(s)


class Verification(TestCase):
    def test_valid(self):
        data = [("A", b"123"), ("B/file.txt", b"234")]
        with bundle(data, b"".join(listing(*t) for t in data)) as z:
            self.assertEqual(list(verify.contents(z)), ["A", "B/file.txt"])

    def test_invalid_paths(self):
        for name in (
            "a/../x",
            "./p",
            "f//p",
            "/z",
            "C:/local",
            "stream:foo",
            "ZIP. ",
            "a\\b",
            "SHA256.txt",
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                verify.parse(listing(name))

    def test_duplicates(self):
        for b in (
            listing("p") + listing("p"),
            listing("A1") + listing("a1"),
            listing("B") + listing("A"),
        ):
            with self.assertRaises(ValueError):
                verify.parse(b)

    def test_altered_or_missing(self):
        for data in ([("test", b"bad")], [], [("test", b"abc"), ("extra", b"xyz")]):
            with bundle(data, listing()) as z, self.assertRaises(ValueError):
                verify.contents(z)
