"""Alignment coverage for compressed phones, new pauses and long text."""

from unittest import TestCase

import numpy as np

from pybot_cyber_larynx.mandarin._timing import map_spans


class TimingTests(TestCase):
    def test_preserve_edges_and_pause(self):
        source = np.repeat([0, 1, 0, 1, 0], [4, 7, 3, 6, 4])
        target = np.repeat([0, 1, 0, 1, 0], [5, 9, 3, 8, 4])
        spans = [[0, 4, 11], [14, 14, 20]]
        actual = map_spans(spans, source, target)
        np.testing.assert_array_equal(actual, [[0, 5, 14], [17, 17, 25]])

    def test_ignore_small_interruption(self):
        source = np.repeat([0, 1, 0], [4, 15, 4])
        target = np.repeat([0, 1, 0, 1, 0], [4, 6, 2, 7, 4])
        for a, b in ((source, target), (target, source)):
            result = map_spans([[0, 4, 19]], a, b)
            np.testing.assert_array_equal(result, [[0, 4, 19]])

    def test_missing_or_many_edges_are_bounded(self):
        source = [0, 1] * 2048
        for target in ([0] * 2048, [1, 0] * 1024):
            result = map_spans([[0, 200, 4096]], source, target)
            np.testing.assert_array_equal(result, [[0, 100, 2048]])

    def test_invalid_order_and_shape(self):
        for spans in ([], [[1, 2]], [[-1, 1, 2]], [[2, 1, 2]], [[0, 1, 3]], [[0, np.nan, 2]]):
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                map_spans(spans, [0, 1], [0, 1])
        with self.assertRaises(ValueError):
            map_spans([[0, 1, 2]], [0, 1], [])
