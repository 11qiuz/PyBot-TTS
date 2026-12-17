"""W60. Integer allocation and command isolation, including multi-voice controls."""

from itertools import product
import unittest
import numpy as np
from . import timed, articulation as ar, focus_test as ft, repertoire as rep, delivery, direct
from . import parts, texts


class Length(unittest.TestCase):
    def test_discrete_optimum(self):
        for x in ([3, 4], [7, 8, 5], [1, 18, 3], [10, 4, 2]):
            n = np.array(x, int)
            options = [
                range(max(min(7, i), (i + 1) // 2), 2 * i + 1 if i >= 3 else i + 1) for i in x
            ]
            table = {}
            for v in product(*options):
                cost = np.sum((np.array(v) - n) ** 2 / n)
                table[sum(v)] = min(table.get(sum(v), np.inf), cost)
            for k, cost in table.items():
                t = ar.distribute(n, k, 2.0)
                self.assertAlmostEqual(float(np.sum((t - n) ** 2 / n)), cost, 10)
                self.assertEqual(sum(t), k)
            for k in (min(table) - 1, max(table) + 1):
                with self.assertRaises(ValueError):
                    ar.distribute(n, k, 2.0)

    def test_order_and_edges(self):
        for n in (3, 7, 23, 62):
            for k in (n, max(n // 2, 7), 2 * n, 10 * n):
                x = ar.positions(10, 10 + n, k)
                self.assertEqual((len(x), x[0], x[-1]), (k, 10, 10 + n - 1))
                self.assertGreater(np.min(np.diff(x)), 0.0)

    def test_script(self):
        p, q = timed.parse(
            "[轻声]我还以为，[停顿 415ms][时长 .47s]**再也**[/时长][字长 185ms]见不[韵长 150ms]到你了。"
        )
        self.assertEqual(p.text, texts.LINES["miss"])
        self.assertEqual(q, (ar.Length(4, 6, 94), ar.Length(6, 7, 37), ar.Length(8, 9, 30, True)))
        self.assertEqual(p.rests[0].milliseconds, 415.0)
        for s in (
            "你[时长 .5s]听。",
            "你[/时长]听。",
            "你听。[字长 130ms]",
            "[字长 100ms][韵长 100ms]你听。",
            "[时长 500ms]我，[停顿 .3s]知道[/时长]。",
            "[时长 100ms][/时长]我知道。",
            "[字长 88ms]我。",
            "[韵长 0s]我。",
        ):
            with self.assertRaises(ValueError, msg=s):
                timed.parse(s)

    def test_control_isolation(self):
        for sp in rep.SP:
            a, _ = rep.material(sp, "miss")
            s = (
                ft.script("miss")
                .replace("，", "，[停顿 415ms]")
                .replace("再也", "[时长 470ms]再也[/时长]")
                .replace("见不到你了", "[时长 930ms]见不到你了[/时长]")
            )
            p, r = timed.parse(s)
            z, state, logs = timed.perform(a, p, r, accent="protected")
            self.assertEqual(delivery.verify_tone(a.plan, z, a.words)[0], 0)
            t = direct.finish(
                z,
                a,
                p,
                r,
                logs,
                text=s,
                accent="protected",
                strict=True,
                seed=int(a.plan.seed),
                amount=1.0,
                mode="auto",
                timing="shared",
                identity={"name": sp},
                state=state,
            )
            self.assertEqual(
                [e["end"] - e["start"] for e in t.receipt["lengths"]], [470 * 24, 930 * 24]
            )
            self.assertEqual(t.receipt["rests"][0]["milliseconds"], 415.0)

    def test_unchanged(self):
        a = texts.state("rain")
        sc, _ = timed.parse(parts.RAIN)
        z, _, _ = timed.perform(a, sc, amount=0.0)
        i = int(z.spans[0, 2] - z.spans[0, 0])
        g = ar.plan(z, iter([ar.Length(0, 1, i)]))
        self.assertIs(ar.warp(z, g), z)
        with self.assertRaises(ValueError):
            ar.plan(z, [ar.Length(0, 1, 1)])
        with self.assertRaises(ValueError):
            ar.plan(z, [ar.Length(0, 1, i)] * 2)
        with self.assertRaises(ValueError):
            ar.plan(z, [ar.Length(50, 51, i)])
