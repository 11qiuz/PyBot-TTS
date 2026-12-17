"""Planning and timeline regression tests for E16 semantic focus and conversational actions."""
from __future__ import annotations

from dataclasses import replace
import unittest

from exp_20_pybot_larynx.expressive.acting import Actor, Conversation, Options, Turn
from .action_delivery_probe import UNSEEN_CASES
from .focus_bench import CASES, E15B_OPTIONS, evaluate_plan, primary_focus_index, split_clauses


class TestActions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.actor = Actor()
        cls.opts = E15B_OPTIONS
        cls.scene = Conversation({"甲": cls.actor, "乙": cls.actor}, options=cls.opts)

    def test_e16_minimal_pair_benchmark_plan(self):
        report = evaluate_plan(self.actor, self.opts, CASES)
        ov = report["overall"]
        self.assertEqual(ov["false_triggers"], 0)
        self.assertEqual(ov["action_ok"], ov["action_total"])
        self.assertEqual(ov["avoid_hit"], 0)
        self.assertEqual(ov["focus_hit"], ov["focus_total"])
        self.assertEqual(ov["passed"], ov["total"])

    def test_e16_unseen_generalization_plan(self):
        report = evaluate_plan(self.actor, self.opts, UNSEEN_CASES)
        ov = report["overall"]
        self.assertEqual(ov["false_triggers"], 0)
        self.assertEqual(ov["action_ok"], ov["action_total"])
        self.assertEqual(ov["avoid_hit"], 0)
        self.assertEqual(ov["focus_hit"], ov["focus_total"])
        self.assertEqual(ov["passed"], ov["total"])

    def test_same_sentence_qa_flip_and_tag_coexistence(self):
        def focus_chars(prompt, answer):
            p0 = self.scene.plan_turn(Turn("甲", prompt))
            take = self.scene.plan_turn(Turn("乙", answer), p0.state)
            tl = take.performance.timeline()
            return [r["char"] for r in tl if r.get("focus")], [r["char"] for r in tl if r.get("nucleus")]

        f_loc, _ = focus_chars("我在哪儿等你？", "你在那边等我。")
        f_who, _ = focus_chars("我在那边等谁？", "你在那边等我。")
        self.assertIn(f_loc[0], ("那", "边"))
        self.assertEqual(f_who, ["我"])

        f_rem, n_rem = focus_chars("我在哪儿等你？", "[提醒]你在那边等我。")
        self.assertIn(f_rem[0], ("那", "边"))
        self.assertIn(n_rem[0], ("那", "边"))

        f_gen, _ = focus_chars("我在那边等谁？", "[温柔]你在那边等我。")
        self.assertEqual(f_gen, ["我"])

    def test_explicit_focus_stack_and_auto_reset(self):
        # Explicit **...** overrides both action nucleus and Q&A focus
        p = self.actor.plan("[命令]你在**那边**等我。", options=self.opts)
        nuclei = [r["char"] for r in p.timeline() if r.get("nucleus")]
        self.assertEqual(len(nuclei), 1)
        self.assertIn(nuclei[0], ("那", "边"))

        p0 = self.scene.plan_turn(Turn("甲", "我在哪儿等你？"))
        take = self.scene.plan_turn(Turn("乙", "你在那边**等**我。"), p0.state)
        self.assertEqual([r["char"] for r in take.performance.timeline() if r.get("focus")], ["等"])

        # [恢复] pops action while retaining background affect; [自动] clears both
        rec = self.actor.plan("[温柔][命令]站住。[恢复]你先坐下。", options=self.opts)
        c0, c1 = split_clauses(rec)
        self.assertEqual(c0[0][1].action.kind, "order")
        self.assertEqual(c1[0][1].action.kind, "")
        self.assertGreater(c1[0][1].weight("gentle"), 0.5)

        clr = self.actor.plan("[温柔，命令]别走。[自动]明天再说。", options=self.opts)
        _, c_after = split_clauses(clr)
        self.assertEqual(c_after[0][1].action.kind, "")
        self.assertFalse(c_after[0][1].mix)

    def test_actions_off_ablation(self):
        off = replace(self.opts, actions=False)
        for text in ("[命令]这件事不能告诉他。", "小心后面！", "记得把门关上。"):
            p = self.actor.plan(text, options=off)
            self.assertFalse(any(r.get("action") or r.get("nucleus") for r in p.timeline()))

    def test_timeline_structure_and_guards(self):
        for quoted in ("他说别动。", "妈妈说，记得带伞。", "他大喊着，快跑！",
                       "你别老跟我说，我没事……", "你在那边等我？", "你能不能快点？"):
            p = self.actor.plan(quoted, options=self.opts)
            tl = p.timeline()
            self.assertFalse(any(r.get("action") == "probe" for r in tl), quoted)
            if quoted != "你能不能快点？":
                self.assertFalse(any(r.get("action") for r in tl), quoted)
        # Ensure primary_focus_index agrees with action nucleus on explicit actions
        p = self.actor.plan("[提醒]你把那扇门关上。", options=self.opts)
        items = split_clauses(p)[0]
        idx, src = primary_focus_index(items)
        self.assertEqual(src, "action_nucleus")
        self.assertIn(items[idx][0].hanzi, ("门", "关"))

    def test_e17_multi_char_focus_head_and_delivery_separation(self):
        # Multi-character **那边** / **不能** puts action nucleus on prosodic head 那 / 不
        p = self.actor.plan("[命令]你在**那边**等我。", options=self.opts)
        self.assertEqual([r["char"] for r in p.timeline() if r.get("nucleus")], ["那"])
        p2 = self.actor.plan("[命令]这件事**不能**告诉他。", options=self.opts)
        self.assertEqual([r["char"] for r in p2.timeline() if r.get("nucleus")], ["不"])

        # Fixed-center order drops low at ending while warn stays higher and brighter
        po = self.actor.plan("[中性，命令]你把那扇门**关**上。", options=self.opts)
        pw = self.actor.plan("[中性，示警]你把那扇门**关**上。", options=self.opts)
        mo, mw = po.deliveries[0].motion, pw.deliveries[0].motion
        end_sl = slice(mo.spans[-1].split_fr, mo.spans[-1].end_fr)
        end_sl_w = slice(mw.spans[-1].split_fr, mw.spans[-1].end_fr)
        self.assertGreater(float(mw.pitch_st[end_sl_w].mean()), float(mo.pitch_st[end_sl].mean()) + 0.8)
        self.assertGreater(float(mw.projection.max()), float(mo.projection.max()) + 0.15)

        # Quiet modes keep soft cleaner (higher support, lower leak) than hush
        ps = self.actor.plan("[轻声]你在那边等我。", options=self.opts).deliveries[0].motion
        ph = self.actor.plan("[小声]你在那边等我。", options=self.opts).deliveries[0].motion
        self.assertGreater(float(ph.leak[ph.neutral.voiced].mean()), float(ps.leak[ps.neutral.voiced].mean()) + 0.15)

    def test_e17_smooth_catch_and_p10_events(self):
        # Choked crying catch has no abrupt >12 dB single-frame log_env cliff inside active frames
        p = self.actor.plan("[强忍哭声]我一直在等你回来。", options=self.opts)
        m = p.deliveries[0].motion
        catch_idx = [k for k in range(1, len(m.catch)) if m.catch[k] > 0.35 and m.active[k] and m.active[k - 1]]
        self.assertTrue(catch_idx)
        env = 20. / 2.302585093 * p.ctrl.log_env[:, :128].mean(axis=1)
        self.assertLess(max(abs(env[k] - env[k - 1]) for k in catch_idx), 12.0)

        # P10 sigh has expressive pitch descent (>3.5 st voiced span)
        psigh = self.actor.plan("[叹气]", options=self.opts)
        vf0 = psigh.ctrl.f0_hz[psigh.ctrl.voiced]
        self.assertGreater(len(vf0), 10)
        import numpy as np
        self.assertGreater(float(12. * np.log2(vf0.max() / vf0.min())), 3.5)

    def test_e19_order_chesty_and_p11_sob_descent(self):
        import numpy as np
        # Order stays heavier/lower in nucleus pitch and darker in projection than warn
        po = self.actor.plan("[中性，命令]你把那扇门**关**上。", options=self.opts)
        pw = self.actor.plan("[中性，示警]你把那扇门**关**上。", options=self.opts)
        mo, mw = po.deliveries[0].motion, pw.deliveries[0].motion
        nuc_o = slice(mo.spans[5].split_fr, mo.spans[5].end_fr)
        nuc_w = slice(mw.spans[5].split_fr, mw.spans[5].end_fr)
        self.assertLess(float(mo.pitch_st[nuc_o].mean()), float(mw.pitch_st[nuc_w].mean()) - 0.8)
        self.assertLess(float(mo.projection[nuc_o].mean()), float(mw.projection[nuc_w].mean()) - 0.30)

        # P11 sob & whimper descend naturally across the cry with expressive F0 span
        for tag in ("[抽泣]", "[呜咽]"):
            pe = self.actor.plan(tag, options=self.opts)
            vf0 = pe.ctrl.f0_hz[pe.ctrl.voiced]
            self.assertGreater(len(vf0), 20)
            span = float(12. * np.log2(vf0.max() / vf0.min()))
            self.assertGreater(span, 4.5, tag)
            third = max(3, len(vf0) // 3)
            drop = float(12. * np.log2(np.median(vf0[:third]) / np.median(vf0[-third:])))
            self.assertGreater(drop, 1.5, tag)

    def test_e24_scoff_exclamations_and_silky_air_events(self):
        import numpy as np
        from exp_20_pybot_larynx.expressive.acting.phonation import HZ
        # Disgust scoff on "哼" drops pitch and adds breathy release tail
        pscoff = self.actor.plan("[嫌弃]哼，我才不信呢！", options=self.opts)
        ms = pscoff.deliveries[0].motion
        s0 = ms.spans[0]
        sl0 = slice(s0.split_fr, s0.end_fr)
        self.assertTrue(bool(ms.let_go[sl0].any()))
        self.assertGreater(float(ms.pitch_st[sl0][:4].mean() - ms.pitch_st[sl0][-4:].mean()), 1.5)

        # 2-char conversational exclamations ("哎呀", "天哪") bind into one falling-tail arc
        pex = self.actor.plan("[开心]哎呀，原来是你啊！", options=self.opts)
        me = pex.deliveries[0].motion
        s2 = me.spans[1]
        sl2 = slice(s2.split_fr, s2.end_fr)
        self.assertGreater(float(me.pitch_st[sl2][:4].mean() - me.pitch_st[sl2][-4:].mean()), 1.0)

        # Gasp, pant, and sigh tails roll off above 4.5 kHz cleanly (silky, no blowtorch hiss)
        mid = (HZ >= 800.) & (HZ <= 2400.)
        hi = (HZ >= 4500.) & (HZ <= 9000.)
        for tag in ("[倒吸气]", "[喘气]", "[叹气]"):
            pe = self.actor.plan(tag, options=self.opts)
            env = pe.ctrl.log_env
            tail = env[len(env) // 2:] if tag == "[叹气]" else env
            self.assertGreater(float(tail[:, mid].mean() - tail[:, hi].mean()), 0.25, tag)

        # Everyday Chinese aliases resolve cleanly
        for tag in ("[认真]听清楚。", "[轻蔑]算了吧。", "[含泪]别走。", "[惊慌]快跑！"):
            self.assertGreater(len(self.actor.plan(tag, options=self.opts).deliveries), 0)

    def test_e25_aggrieved_register_and_male_tremor_control(self):
        from tools.expressive_research.identity import cast
        fem, male = cast()
        # Aggrieved stays warm/natural (not shrill squeak > +3 st above neutral)
        pa = fem.plan("[挽留，委屈]求求你别走。", options=self.opts).deliveries[0].motion
        self.assertLess(float(pa.pitch_st[pa.neutral.voiced].mean()), 2.4)

        # Low-F0 male fearful adds less shimmer increment from tremor than female in phonation.realize
        from exp_20_pybot_larynx.expressive.acting.phonation import realize
        pf_m = male.plan("[恐慌]外面好像有人来了！", options=self.opts).deliveries[0].motion
        pf_f = fem.plan("[恐慌]外面好像有人来了！", options=self.opts).deliveries[0].motion
        cm, cf = realize(pf_m), realize(pf_f)
        dm = float((cm.shimmer_frac - pf_m.neutral.shimmer_frac)[pf_m.neutral.voiced].mean())
        df = float((cf.shimmer_frac - pf_f.neutral.shimmer_frac)[pf_f.neutral.voiced].mean())
        self.assertLess(dm, df)


if __name__ == "__main__":
    unittest.main()
