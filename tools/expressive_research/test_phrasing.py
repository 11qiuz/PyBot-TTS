"""Regression guards for speech continuity, speaker-specific source and physiological budget."""
from __future__ import annotations

import unittest
from dataclasses import replace
import numpy as np

from exp_20_pybot_larynx.expressive.acting import Actor,Options,Stage7Voice
from exp_20_pybot_larynx.expressive.acting.flow import excess
from exp_20_pybot_larynx.expressive.acting.rhythm import bound_pair
from .texture import stats,FIELDS


class TestPhrasing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = Actor()
        cls.opts = Options(renderer="flow",inflection="context")

    def test_connected_syntax(self):
        cases = ("我已经告诉过你很多次了","你到底要不要跟我去一趟","我真的没有想要伤害你的意思",
                 "我知道你会来","我一直都不知道你会来")
        for text in cases:
            for mode in ("angry","surprised","restrained","fearful"):
                with self.subTest(text=text,mode=mode):
                    p = self.a.plan(text,mode=mode,options=self.opts)
                    self.assertFalse(any(s.pause_after_ms for s in p.spans[:-1]))
        self.assertTrue(bound_pair("要不要",1))
        self.assertTrue(bound_pair("你听见他了",3))

    def test_global_budget(self):
        cases = ("我就是没有想过你要是明天不来我们就要自己一个人把这些东西全都送回去了",
                 "我们现在可以先去楼下看看如果发现他们已经离开了那就回家等着明天早上再去找他们",
                 "后来我又想了想觉得这件事情还是亲自去一趟比较好所以我就赶紧下楼打了一辆车",
                 "我真的不知道我还能做些什么但是我不想等到最后才知道自己做错了什么")
        for text in cases:
            for mode in ("neutral","angry","fearful","restrained"):
                with self.subTest(text=text,mode=mode):
                    p = self.a.plan(text,mode=mode,options=self.opts)
                    delivery, = p.deliveries
                    beats = delivery.motion.beats
                    self.assertGreater(min(b.air for b in beats),0.)
                    sites = [j+1 for j,b in enumerate(beats) if b.breath]
                    self.assertEqual(len(sites),sum(e.kind in ("catch","refill") for e in p.events))
                    for j in sites:
                        self.assertNotIn(text[j-1:j+1],("下楼","过你","想要","知道","些东","哪儿","伤害","一直","一个"))
                        self.assertGreater(beats[j].air,beats[j-1].air)
                    self.assertEqual(p.state.air,beats[-1].air)
        disabled = self.a.plan(cases[1],mode="restrained",options=replace(self.opts,auto_breath=False))
        self.assertFalse(disabled.events)
        self.assertFalse(any(b.breath for b in disabled.deliveries[0].motion.beats))

    def test_sustained_vs_caught_cry(self):
        text = "我只是想再听你说一遍。"
        steady = self.a.plan(text,mode="委屈",options=self.opts)
        broken = self.a.plan(text,mode="强忍哭声",options=self.opts)
        low = self.a.plan(text,mode="低落",options=self.opts)
        self.assertFalse(np.any(steady.deliveries[0].motion.catch))
        self.assertGreater(np.max(broken.deliveries[0].motion.catch),.65)
        self.assertGreater(np.max(steady.deliveries[0].motion.support),.8)
        self.assertGreater(np.median(steady.ctrl.f0_hz[steady.ctrl.voiced]),
                           np.median(low.ctrl.f0_hz[low.ctrl.voiced])*1.18)
        self.assertEqual([s.tone for s in low.spans],[s.tone for s in steady.spans])

    def test_coordinated_support_ablation(self):
        text = "[开心]我知道你会来。"
        x = self.a.plan(text,options=self.opts)
        y = self.a.plan(text,options=replace(self.opts,coordination=False))
        np.testing.assert_array_equal(x.ctrl.f0_hz,y.ctrl.f0_hz)
        v = x.ctrl.voiced
        self.assertLess(np.median(x.ctrl.jitter_frac[v]),np.median(y.ctrl.jitter_frac[v]))
        self.assertLess(np.mean(x.ctrl.bap[v,1]),np.mean(y.ctrl.bap[v,1]))

    def test_flow_is_speaker_specific(self):
        alt = Actor(Stage7Voice(self.a.voice.kb,self.a.voice.phase,bz_reference=False))
        x,_ = alt.render("[紧张]你听到了吗？",options=self.opts)
        y,_ = alt.render("[紧张]你听到了吗？",options=replace(self.opts,renderer="pulse"))
        np.testing.assert_array_equal(x,y)
        h = np.linspace(0.,130.,256)
        self.assertTrue(np.isfinite(excess(h)).all())
        self.assertLess(np.max(abs(excess(h).real)),.15)

    def test_phase_diagnostic(self):
        t = np.arange(24000)/24000
        x = np.sin(2*np.pi*250*t)+.5*np.sin(2*np.pi*500*t+.47)
        result = stats(x,[75,100,140])
        self.assertTrue(np.allclose(result[:,FIELDS.index("f0")],250.,atol=1.))
        self.assertTrue(np.allclose(result[:,FIELDS.index("H1H2")],20*np.log10(2.),atol=.05))
        phi = .47 + .5*np.pi
        np.testing.assert_allclose(result[:,5],np.cos(phi),atol=.002)
        np.testing.assert_allclose(result[:,6],np.sin(phi),atol=.002)
        y = stats(-x,[75,100,140])
        np.testing.assert_allclose(y[:,5:7],-result[:,5:7],atol=1.e-7)
