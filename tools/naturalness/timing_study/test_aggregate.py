"""Ensure the order adapter preserves records and rejects schema drift."""

from unittest import TestCase
from unittest.mock import patch
from . import aggregate as agg


class Columns(TestCase):
    def setUp(self):
        self.first = {"uid": "u0", "sha256": "a"}
        self.sources = {
            agg.b.MANIFEST: {"rows": [self.first]},
            agg.b.SIGNAL: {"signals": {"a": {"rms_db": -28.0}}},
        }
        self.order = ["uid", "sha256", "prediction", "edits", "n", "rms_db"]
        self.order.extend(m + "_" + k for m in agg.ob.MODELS for k in ("ind", "prompt"))
        self.rows = [
            dict(zip(sorted(self.order), range(j, j + len(self.order)), strict=True))
            for j in (9, 2)
        ]

    def restore(self, rows):
        with patch.object(agg.st, "read", self.sources.__getitem__), patch.object(
            agg.b, "CELL_COUNT", 2
        ):
            return agg.original_order(rows)

    def test_only_reorder_columns(self):
        expected = [r.copy() for r in self.rows]
        out = self.restore(self.rows)
        self.assertEqual(out, expected)
        self.assertTrue(all(list(v) == self.order for v in out))
        self.assertTrue(all(list(v) == sorted(self.order) for v in self.rows))
        self.assertEqual(self.restore(out), expected)

    def test_missing_or_spurious_column_or_row(self):
        with self.assertRaises(ValueError):
            self.restore(self.rows[:1])
        for key in ("missing", "extra"):
            altered = [r.copy() for r in self.rows]
            if key == "missing":
                del altered[1]["edits"]
            else:
                altered[1]["unexpected_value"] = 0.0
            with self.assertRaises(ValueError):
                self.restore(altered)

    def test_duplicate_columns(self):
        self.sources[agg.b.SIGNAL]["signals"]["a"]["uid"] = 0
        with self.assertRaises(ValueError):
            self.restore(self.rows)
