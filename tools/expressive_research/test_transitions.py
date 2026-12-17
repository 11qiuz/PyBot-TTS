"""Regression tests for lexical curvature and transitions into speech."""
from __future__ import annotations

from dataclasses import replace
import unittest
import numpy as np

from exp_20_pybot_larynx import HOP
from exp_20_pybot_larynx.expressive.acting import Actor,Options,Stage7Voice
from exp_20_pybot_larynx.expressive.acting.events import event_control
from exp_20_pybot_larynx.expressive.acting.phonation import log_rms
from exp_20_pybot_larynx.expressive.acting.pulse import Excitation
from .tone_check import landmarks,trend
from .transitions import Interval,tracks


class TestTransitions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.actor = Actor()
        cls.opts = Options(renderer="flow",inflection="context",seed=191,auto_breath=False)

    def test_third_tone_with_no_terminal_rise(self):
        text = "我想把这封信亲手交给你。"
        def curve(mode,landmarks_on=True):
            p = self.actor.plan(text,mode=mode,options=replace(self.opts,landmarks=landmarks_on))
            s = p.spans[-1]
            self.assertEqual((s.hanzi,s.tone),("你",3))
            y = p.ctrl.f0_hz[landmarks(s.split_fr,s.end_fr)]
            self.assertTrue(np.all(y>0.))
            return np.asarray(trend(12.*np.log2(y[None,:]/200.))).ravel()
        base = curve("neutral")
        free = curve("fearful",False)
        protected = curve("fearful")
        self.assertLess(base[0],-1.)
        self.assertGreater(base[1],.9)
        self.assertGreater(protected[1],free[1]+.45)
        self.assertGreater(protected[1],base[1]*.5)
        self.assertLess(protected[0],-1.)

    def test_laugh_release(self):
        for tag in ("轻笑","大笑"):
            p = self.actor.plan(f"[{tag}]吓死我了。",options=self.opts)
            e, = p.events
            self.assertEqual(e.end_fr,p.spans[0].start_fr)
            self.assertGreater(log_rms(p.ctrl.log_env[e.end_fr-1:e.end_fr])[0],-9.)
            x = Excitation.from_performance(p)
            self.assertTrue(np.all(x.excess[:e.end_fr]==1.))
            other = self.actor.plan(f"[{tag}][停顿 145ms]吓死我了。",options=self.opts)
            gap, = [q for q in other.events if q.kind=="pause"]
            self.assertFalse(gap.automatic)
            self.assertEqual(gap.end_fr-gap.start_fr,29)
            self.assertTrue(np.all(other.ctrl.log_env[gap.start_fr:gap.end_fr]==-16.))

    def test_no_event_phase_leak(self):
        alt = Actor(Stage7Voice(self.actor.voice.kb,self.actor.voice.phase,bz_reference=False))
        x,p = alt.render("[轻笑][抽泣]",options=self.opts)
        y,_ = alt.render("[轻笑][抽泣]",options=replace(self.opts,renderer="pulse"))
        self.assertFalse(np.any(Excitation.from_performance(p).excess))
        np.testing.assert_array_equal(x,y)

    def test_breath_reserve_and_release_variation(self):
        for tag in ("chuckle","laugh"):
            events = [event_control(tag,self.actor.resonances,seed=i,intensity=.9) for i in range(16)]
            self.assertTrue(all(q.voiced.any() for q in events))
            self.assertGreater(np.ptp([q.voiced.mean() for q in events]),.22)
            for q in events:
                self.assertTrue(np.all(q.f0_hz[~q.voiced]==0.))
                self.assertTrue(np.all(np.isfinite(q.log_env)))
                self.assertTrue(np.all((0.<=q.bap)&(q.bap<=1.)))
            full = event_control(tag,self.actor.resonances,seed=3,intensity=.92,air=1.)
            low = event_control(tag,self.actor.resonances,seed=3,intensity=.92,air=.12)
            self.assertLess(np.median(log_rms(low.log_env)-log_rms(full.log_env)),0.)

    def test_interval_at_zero_onset(self):
        section = Interval(5,31,31,31,64)
        self.assertTrue(section.valid())
        self.assertFalse(Interval(5,31,42,42,64).valid())
        t = np.arange(70*HOP)/24000
        x = np.sin(2.*np.pi*200.*t)
        a,b = (section.read(tracks(wave)) for wave in (x,.13*x))
        self.assertEqual(a.shape,(20,9))
        self.assertTrue(np.isfinite(a).all())
        np.testing.assert_allclose(a,b,atol=.001)
        self.assertAlmostEqual(a[10,0],0.,places=3)
