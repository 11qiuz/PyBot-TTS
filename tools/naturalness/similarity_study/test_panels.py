"""Small, generated end-to-end fixtures. No access to synthesis, answers or judges."""

from __future__ import annotations
from itertools import product
import unittest
import numpy as np

from . import collect, observations as ob, phonetics as ph, registry as reg, study as st


def synthetic(i, sp, arm, corpus, v, *, train=False, merge=False):
    h = f"{i}-{sp}-{arm if arm!='read' or not merge else 'moving'}"
    v[h] = {m: ob.center([[i + 1.0, 2.0 * (sp == "welt"), 0.4]]) for m in ob.MODELS}
    target = sp
    if sp in ("one", "native12"):
        sp = "welt"
    t = dict(
        text="音" + str(i),
        sha256=h,
        target=target,
        sp=sp,
        uid="t" + str(i),
        n=len(str(i)) + 1,
        edits=0,
        corpus=corpus,
        arm=arm,
        seconds=1.0,
        range_st=6.0,
        f50=115.0,
        rms_db=-30.0,
        at_limit=0.0,
        voiced_s=0.85,
        train_id=train,
    )
    return dict(**t, **{m + "_" + k: 0.7 for k in collect.CHANNELS for m in ob.MODELS})


class Panels(unittest.TestCase):
    def test_main(self):
        rows = []
        v = {}
        for i, corpus in enumerate(reg.CORPORA * 3):
            if corpus == "dev10":
                rows.append(synthetic(i, "welt", "f5", corpus, v))
            for sp in reg.TARGETS:
                if sp not in st.SP and corpus != "dev10":
                    continue
                arms = reg.BASE
                if corpus in reg.FOCUS and sp in st.SP:
                    arms += reg.PITCH + reg.SEED + reg.ACT
                rows.extend(synthetic(i, sp, a, corpus, v, merge=i % 2 == 0) for a in arms)
        out = collect.measure_main(rows[::-1], v)
        st.serial(out)
        self.assertTrue(ob.table(list(collect.paired(out))))
        self.assertTrue(ob.table(list(collect.compact(out))))
        for sp in st.SP:
            self.assertEqual(out["groups"][sp + ".full.read"]["count"], 21)
            self.assertEqual(out["changes"][sp + ".full.read-moving"]["identical"], 11)
            self.assertEqual(out["changes"][sp + ".changed.read-moving"]["count"], 10)
            self.assertEqual(out["changes"][sp + ".act.call-contained"]["count"], 6)
            self.assertEqual(out["groups"][sp + ".full.stage"]["campp"]["pairs"]["count"], 210)
        self.assertEqual(out["across"]["welt.huo.call"]["count"], 6)
        self.assertEqual(out["changes"]["one.dev10.read-f5"]["count"], 3)
        self.assertEqual(out["changes"]["native12.dev10.read-one"]["count"], 3)
        self.assertEqual(out["changes"]["welt.dev10.read-native12"]["count"], 3)

    def test_paired_bank_excludes_any_failure(self):
        v = {}
        rows = [
            synthetic(i, s, a, "bank500", v, train=i < 4)
            for i in range(8)
            for s, a in (
                ("welt", "f5"),
                ("welt", "r52"),
                ("welt", "read"),
                ("one", "r52"),
                ("one", "read"),
            )
            if not (i == 7 and s == "one" and a == "read")
        ]
        for r in rows:
            if r["uid"] == "t7":
                r["edits"] = 2
        out = collect.measure_bank(rows, v)
        st.serial(out)
        self.assertEqual(out["groups"]["welt.all_unpaired.f5"]["count"], 8)
        self.assertEqual(out["groups"]["welt.all_unpaired.f5"]["cer"]["edits"], 2)
        self.assertEqual(out["groups"]["welt.outside_unpaired.f5"]["count"], 4)
        for k, q in out["groups"].items():
            if "unpaired" not in k:
                self.assertEqual(q["cer"]["edits"], 0)
                self.assertEqual(
                    q["count"], {"all": 7, "train": 4, "outside": 3}[k.split(".")[1]]
                )
        self.assertEqual(out["changes"]["welt.all.read-one"]["count"], 7)
        self.assertEqual(out["changes"]["welt.outside.read-f5"]["count"], 3)
        readings = [
            dict(
                r,
                literal=r["edits"],
                single=0,
                possible=0,
                without_tone=0,
                subs_min=r["edits"],
                subs_max=r["edits"],
                delta_n=0,
                missing=0,
            )
            for r in rows
        ]
        res = ph.compute("bank", readings)
        self.assertEqual(res["groups"]["one.all.f5"]["count"], 7)
        self.assertEqual(res["groups"]["one.all.f5"]["literal"], 0)

    def test_wrong_anchor(self):
        centers = {
            (s, "prompt", m): np.array([float(s == "welt"), float(s != "welt")])
            for s in reg.VOICES
            for m in ob.MODELS
        }
        v = {"test": {m: np.array([0.0, 1.0]) for m in ob.MODELS}}
        q = ob.identity(dict(sp="welt", sha256="test"), v, centers)
        for m in ob.MODELS:
            self.assertEqual(q[m + "_margin"], -1.0)
            self.assertEqual(q[m + "_own_first"], 0)
            self.assertNotIn(m + "_ind", q)


class Transcript(unittest.TestCase):
    def test_tone_diacritics(self):
        self.assertEqual(ph.bare("lüè"), "lüe")
        self.assertEqual(ph.bare("nǚ"), "nü")
        self.assertNotEqual(ph.bare("lǜ"), ph.bare("lù"))
        self.assertEqual(ph.cost("低", "滴"), (1, 0, 0, 0))
        self.assertEqual(ph.cost("天", "田"), (1, 1, 1, 0))
        self.assertEqual(ph.cost("雨", "玉"), (1, 1, 0, 0))
        self.assertEqual(ph.cost("天", "贴"), (1, 1, 1, 1))
        self.assertEqual(ph.cost("1", "2"), (1, 1, 1, 1))

    def test_ambiguous_alignment(self):
        self.assertEqual(ph.align("甲乙", "乙甲"), (2, 2, 2, 2, 0, 2))
        self.assertEqual(ph.align("", "天"), (1, 1, 1, 1, 0, 0))

    def test_brute_force(self):
        def possibilities(a, b):
            if not a or not b:
                return {(len(a) + len(b), 0)}
            s = int(a[-1] != b[-1])
            return {(e + s, t + s) for e, t in possibilities(a[:-1], b[:-1])} | {
                (e + 1, t) for e, t in possibilities(a[:-1], b) | possibilities(a, b[:-1])
            }

        texts = ["".join(seq) for n in range(4) for seq in product("甲乙", repeat=n)]
        for a, b in product(texts, repeat=2):
            seq = possibilities(a, b)
            best = min(seq)[0]
            sub = [t for e, t in seq if e == best]
            z = ph.align(a, b)
            self.assertEqual((z[0], z[4], z[5]), (best, min(sub), max(sub)))


if __name__ == "__main__":
    unittest.main()
