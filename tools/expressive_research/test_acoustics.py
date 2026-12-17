"""Signal and voice-identity regression tests. No learned recognizer or rating proxy."""
from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from exp_20_pybot_larynx import HOP
from exp_20_pybot_larynx.acoustics.knowledge_stage7 import (
    AcousticKnowledgeStage7, STAGE7_MALE_KNOWLEDGE_PATH,
)
from exp_20_pybot_larynx.expressive.acting import Actor, Options, Stage7Voice
from exp_20_pybot_larynx.expressive.acting.calibration import calibrate
from exp_20_pybot_larynx.expressive.acting.pulse import glottal_spectrum, pulse_ratio
from .baseline import ANCHOR, STORY, Baseline
from .measure import period_track, rms, output_path
from . import OUT


class TestWave(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.actor = Actor()

    def assert_clean(self,y,p):
        self.assertEqual(len(y),HOP*len(p.ctrl.voiced))
        self.assertTrue(np.isfinite(y).all())
        self.assertGreater(rms(y),.00025)
        self.assertLessEqual(np.max(np.abs(y)),.970001)
        self.assertTrue(np.all((p.ctrl.f0_hz>0)==p.ctrl.voiced))
        self.assertTrue(np.all((p.ctrl.bap>=0.)&(p.ctrl.bap<=1.)))
        for k in ("f0_hz","log_env","bap","rd","jitter_frac","shimmer_frac"):
            self.assertTrue(np.isfinite(getattr(p.ctrl,k)).all(),k)

    def test_unmodified_reference(self):
        v = self.actor.voice
        ref = Baseline(v.kb,v.phase)
        old,_ = ref(ANCHOR,"neutral",800)
        y,p = self.actor.render(ANCHOR,mode="neutral",
               options=Options(intensity=.85,auto_breath=False,calibration=False))
        np.testing.assert_array_equal(old,y)
        self.assertEqual(len(y),117840)
        self.assert_clean(y,p)

    def test_true_whisper_contrast(self):
        for engine in ("v2","pulse","flow"):
            whisper,p = self.actor.render("[耳语]等等……你听到了吗？",options=Options(renderer=engine))
            hush,h = self.actor.render(STORY[0],options=Options(renderer=engine))
            self.assert_clean(whisper,p)
            self.assert_clean(hush,h)
            self.assertFalse(p.ctrl.voiced.any())
            self.assertGreater(h.ctrl.voiced.mean(),.4)
            core = p.deliveries[0].motion.neutral.voiced
            _,ac,_ = period_track(whisper)
            self.assertLess(np.median(ac[core]),.52)
            self.assertGreater(np.median(period_track(hush)[1][h.ctrl.voiced]),.77)
            self.assertGreater(rms(hush),rms(whisper))

    def test_pause_and_contact(self):
        y,p = self.actor.render("[停顿 125ms]")
        self.assertEqual(len(y),25*HOP)
        self.assertFalse(y.any())
        y,p = self.actor.render("[小声]嘘，听。[停顿 245ms][思考]嗯……我知道了。")
        self.assert_clean(y,p)
        shush,next_word,hum = p.spans[:3]
        self.assertFalse(p.ctrl.voiced[shush.start_fr:shush.end_fr].any())
        self.assertTrue(p.ctrl.voiced[next_word.split_fr:next_word.end_fr].any())
        self.assertTrue(p.ctrl.voiced[hum.split_fr:hum.end_fr].any())
        self.assertGreater(shush.end_fr-shush.start_fr,80)
        gap, = [e for e in p.events if e.kind=="pause" and not e.automatic]
        self.assertEqual(gap.end_fr-gap.start_fr,49)

    def test_glottal_arrest(self):
        y,p = self.actor.render(STORY[-1])
        self.assert_clean(y,p)
        m = p.deliveries[0].motion
        cut = m.neutral.voiced & ~p.ctrl.voiced
        self.assertGreater(cut.sum(),1)
        self.assertLess(cut.sum(),m.neutral.voiced.sum()*.12)
        self.assertTrue(any(e.kind=="catch" for e in p.events))
        self.assertTrue((m.catch[cut]>.63).all())

    def test_branch_reproducible_without_state_bleed(self):
        for renderer in ("v2","pulse","flow"):
            opt = Options(seed=188,renderer=renderer)
            x,p = self.actor.render("[忍笑]你怎么来了？",options=opt)
            self.actor.render("[愤怒]走！",options=opt)
            y,q = self.actor.render("[忍笑]你怎么来了？",options=opt)
            z,r = self.actor.render("[忍笑]你怎么来了？",options=replace(opt,seed=189))
            self.assert_clean(x,p)
            self.assert_clean(z,r)
            np.testing.assert_array_equal(x,y)
            self.assertEqual(p.timeline(),q.timeline())
            self.assertFalse(np.array_equal(y,z))

    def test_variation_in_events_and_episode(self):
        text = "[吸气][倒吸气][叹息][轻笑][大笑][抽泣][呜咽][呼气][喘气][换气]"
        for engine in ("v2","pulse","flow"):
            y,p = self.actor.render(text,options=Options(renderer=engine))
            self.assert_clean(y,p)
            self.assertEqual(len(p.events),10)
            self.assertEqual(len(p.deliveries),0)
            for e in p.events:
                v = p.ctrl.voiced[e.start_fr:e.end_fr]
                self.assertEqual(v.any(),e.kind in ("chuckle","laugh","sob","whimper","sigh"))
            y,p = self.actor.render("".join(STORY),options=Options(renderer=engine))
            self.assert_clean(y,p)
            self.assertEqual(len(p.deliveries),5)
            self.assertEqual(p.spans[-1].end_fr*HOP,len(y))

    def test_maximal_effort_headroom(self):
        for renderer in ("v2","pulse","flow"):
            y,p = self.actor.render("[强烈，喊叫，突然爆发]**不要**过来！[强忍哭声]拜托你了……",
                options=Options(renderer=renderer,intensity=1.5,stability=0.,seed=97))
            self.assert_clean(y,p)
            self.assertTrue(0<p.output_gain<=1.)
            self.assertAlmostEqual(p.raw_peak*p.output_gain,np.max(abs(y)),places=6)

    def test_articulatory_calibration_has_no_pitch_side_effect(self):
        p = self.actor.plan("我只是路过这里。",mode="neutral",options=Options(calibration=False))
        a = p.deliveries[0].base
        b = calibrate(a)
        self.assertFalse(np.shares_memory(a.ctrl.log_env,b.ctrl.log_env))
        self.assertFalse(np.array_equal(a.ctrl.log_env,b.ctrl.log_env))
        np.testing.assert_array_equal(a.ctrl.f0_hz,b.ctrl.f0_hz)
        np.testing.assert_array_equal(a.ctrl.bap,b.ctrl.bap)
        np.testing.assert_array_equal(a.ctrl.log_env[~a.ctrl.voiced],b.ctrl.log_env[~a.ctrl.voiced])

    def test_independent_low_register(self):
        male = Actor(Stage7Voice(AcousticKnowledgeStage7.load(STAGE7_MALE_KNOWLEDGE_PATH)))
        self.assertLess(male.voice.f0,self.actor.voice.f0*.84)
        self.assertIsNone(male.voice.phase)
        for engine in ("v2","pulse","flow"):
            y,p = male.render("[紧张]你听见了吗？[轻笑]没事了。",options=Options(renderer=engine))
            self.assert_clean(y,p)
            base = p.deliveries[0].base
            self.assertIs(calibrate(base),base)
            self.assertLess(np.median(p.ctrl.f0_hz[p.ctrl.voiced]),self.actor.voice.f0*.9)

    def test_event_randomness_and_repeat(self):
        a = self.actor.plan("[大笑][大笑]")
        b = self.actor.plan("[大笑]",options=Options(seed=801))
        x,y = a.events
        self.assertFalse(np.array_equal(a.ctrl.f0_hz[x.start_fr:x.end_fr],a.ctrl.f0_hz[y.start_fr:y.end_fr]))
        self.assertFalse(np.array_equal(a.ctrl.f0_hz[x.start_fr:x.end_fr],b.ctrl.f0_hz))

    def test_pulse_integral_and_ratio(self):
        h = np.linspace(0.,48.,180)
        self.assertAlmostEqual(glottal_spectrum(0.,.605,.024,.073),0.)
        np.testing.assert_allclose(pulse_ratio(h,0.,0.,0.),1.,atol=1e-8)
        self.assertLess(np.mean(abs(pulse_ratio(h,.0,.8,0.)[8:])),1.)
        self.assertGreater(np.mean(abs(pulse_ratio(h,.8,.0,0.)[8:])),1.)

    def test_report_containment(self):
        with self.assertRaises(ValueError):
            output_path(OUT/".."/"unrelated.json")
