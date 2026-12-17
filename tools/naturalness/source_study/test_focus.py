import unittest
import numpy as np
from ..c0_dynamics.public import pcm_hash
from ..harmonic_study import examples as ex
from . import focus, parts, score, texts, repertoire as rep, delivery


class Focus(unittest.TestCase):
    def test_unmarked(self):
        a = texts.state("rain")
        data = focus.prepare(a, score.parse(parts.QUIET))
        self.assertEqual(data.changes, ())
        self.assertIs(focus.fields(a, data, "protected"), data.original)
        with self.assertRaises(ValueError):
            focus.fields(a, data, "bad")

    def test_explicit_and_neutral(self):
        a = texts.state("rain")
        marked = score.parse(parts.RAIN)
        self.assertEqual(focus.unmarked(marked), score.parse(parts.RAIN.replace("*", "")))
        r = focus.prepare(a, marked, amount=0.0)
        q = focus.render(a, r, "protected")
        self.assertEqual(pcm_hash(ex.render(q.src)), texts.PIN)
        self.assertEqual(sum(m.focus for p in marked for m in p.marks), 4)

    def test_transfer(self):
        for sp in rep.SP:
            a, _ = rep.material(sp, "rain")
            r = focus.prepare(a, score.parse(parts.RAIN))
            self.assertEqual([q.weak for q in r.changes], [False, True])
            self.assertGreater(r.changes[0].excess, 0.5)
            self.assertEqual(r.changes[1].held, 0.0)
            mask = np.zeros(len(a.want), bool)
            for i in r.changes:
                _, b, e = a.stage.t[i.index]
                mask[b:e] = True
            other = focus.fields(a, r, "protected")
            for k, x in vars(other).items():
                np.testing.assert_array_equal(x[~mask], getattr(r.original, k)[~mask])
            if sp == "welt":
                np.testing.assert_array_equal(other.clock[b:e], r.original.clock[b:e])
            item = focus.render(a, r, "protected")
            self.assertEqual(delivery.verify_tone(a.plan, item, a.words)[0], 0)
