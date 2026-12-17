"""Variation model and signal diagnostic regressions for the independent renderer."""
from __future__ import annotations

from dataclasses import replace
import unittest
import numpy as np

from exp_20_pybot_larynx.expressive.acting import Actor, Options, parse_script, perform_line, ActorState
from exp_20_pybot_larynx.expressive.acting.inflection import (
    _LIMIT, _groups, decode, encode, transform,
)
from .event_stats import features
from .measure import summary


class TestInflection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.actor = Actor()

    def test_orthogonal_shape(self):
        x = np.random.default_rng(44).normal(size=(43,3))
        y = encode(decode(x),np.full(len(x),28))
        np.testing.assert_allclose(y[:,:3],x,atol=1.e-12)
        np.testing.assert_array_equal(y[:,3],np.zeros(len(x)))
        self.assertTrue(all(str(k) in _groups() for k in range(1,6)))
        delta = transform(y*20.,"context",np.full(len(y),4),np.zeros(len(y)),
                          np.zeros(len(y)-1,bool))
        self.assertTrue((abs(delta)<=_LIMIT).all())
        with self.assertRaises(ValueError):
            Options(inflection="wrong")

    def test_non_default_voices_and_exact_reference(self):
        line, = parse_script("你一直在这里等我。",mode="neutral")
        base = self.actor.voice.plan(line)
        for use_bz,apply in ((True,False),(False,True)):
            other = replace(base,bz_reference=use_bz)
            p = Options(inflection="context",calibration=apply)
            x,_,_ = perform_line(line,other,ActorState(),p)
            y,_,_ = perform_line(line,other,ActorState(),replace(p,inflection="off"))
            for key in ("f0_hz","log_env","bap","voiced","rd"):
                np.testing.assert_array_equal(getattr(x,key),getattr(y,key))

    def test_timing_and_tone_protection(self):
        text = "外面的太阳已经出来了，你今天还想不想出去走走？"
        a = self.actor.plan(text,options=Options(inflection="off"))
        b = self.actor.plan(text,options=Options(inflection="context"))
        self.assertEqual([s.hanzi for s in a.spans],[s.hanzi for s in b.spans])
        self.assertTrue(any(s.end_fr-s.start_fr!=t.end_fr-t.start_fr for s,t in zip(a.spans,b.spans)))
        for s,t in zip(a.spans,b.spans):
            self.assertEqual(s.split_fr-s.start_fr,t.split_fr-t.start_fr)
            self.assertEqual(s.tone,t.tone)
            def trend(p,u):
                y = p.ctrl.f0_hz[u.split_fr:u.end_fr]
                f = np.log2(y[y>0.])*12.
                x = np.linspace(-.5,.5,len(f))
                return np.polyfit(x,f,1)[0]
            f = trend(a,s)
            if s.tone in (1,2,3,4) and abs(f)>1.2:
                self.assertGreater(trend(b,t)*np.sign(f),0.)

    def test_noise_is_not_a_pitched_voice(self):
        for engine in ("v2","pulse","flow"):
            y,p = self.actor.render("[耳语]我就在这里。",options=Options(renderer=engine,inflection="context"))
            m = summary(y,p.ctrl,mask=p.deliveries[0].motion.neutral.voiced)
            self.assertIsNone(m["wave_f0"])
            self.assertLess(m["core_periodic_ratio"],.25)
        for v in (np.zeros(120),np.zeros(2000),np.full(1000,np.nan)):
            with self.assertRaises(ValueError):
                features(v)
