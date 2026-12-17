"""Regression tests for Mandarin planning and gesture isolation, independent of MOS."""
from __future__ import annotations

from dataclasses import replace
import unittest

import numpy as np

from exp_20_pybot_larynx.expressive.acting import (
    Actor, ActorState, Event, Line, Options, parse_script, perform_line,
)
from exp_20_pybot_larynx.expressive.acting.intent import TARGETS
from exp_20_pybot_larynx.expressive.acting.script import _STYLES
from .baseline import STORY


def words(parts):
    return "".join(m.char for part in parts if isinstance(part,Line) for m in part.marks)


class TestDirections(unittest.TestCase):
    def test_spoken_content(self):
        parts = parse_script("".join(STORY))
        self.assertEqual(words(parts),"等等你听到了吗好像有什么东西在外面啊原来是只猫吓死我了我没事真的")
        self.assertEqual([p.kind for p in parts if isinstance(p,Event)],["chuckle"])
        self.assertEqual(parts[1].marks[0].direction.accel,1.)
        self.assertEqual(parts[-1].marks[0].direction.styles,("restrained",))
        self.assertEqual(parts[0].breaks[1],"…")
        self.assertEqual(set(_STYLES.values()),set(TARGETS))

    def test_recover_and_focus(self):
        p, = parse_script("【低声】走[紧张+害怕]*快*[/]一**点**[恢复]啊。")
        self.assertEqual([m.focus for m in p.marks],[0,1,0,2,0])
        self.assertEqual([m.direction.styles for m in p.marks],
                         [("low",),("tense","fearful"),("low",),("low",),()])
        self.assertEqual(words(parse_script("[口吃]我不去。")),"我我不去")
        self.assertEqual(words(parse_script("今天是12号。")),"今天是一二号")

    def test_strict_instructions(self):
        for phrase in ("[宇宙级兴奋]你好","[暂停巨久]你好","[强度=nan]好","[停顿0ms]",
                       "[pause 9s]好","[小声]好[/生气]","[/]好","[紧张，]好","***","*你**",
                       "hello","[小声]","，……","[轻笑"):
            with self.subTest(phrase=phrase), self.assertRaises(ValueError):
                parse_script(phrase)
        self.assertEqual(parse_script("[停顿200ms]")[0].duration_ms,200.)
        self.assertEqual(parse_script("[pause 0.4s]")[0].duration_ms,400.)

    def test_clock_across_sentences(self):
        parts = parse_script("[开心，渐强]我来。你来[轻笑]他也来。")
        clock = [m.progress for l in parts if isinstance(l,Line) for m in l.marks]
        np.testing.assert_allclose(clock,np.linspace(0.,1.,7))
        l = parse_script("[压抑]听我说。[突然爆发]够了！[慢慢消退]算了。")
        self.assertEqual(l[1].marks[0].direction.styles,("angry",))
        self.assertTrue(l[1].marks[0].direction.burst)
        self.assertFalse(l[2].marks[0].direction.burst)
        self.assertEqual(l[2].marks[0].direction.swell,-1.)

    def test_invalid_parameters(self):
        for kw in (dict(intensity=2),dict(intensity=np.nan),dict(seed=-1),dict(seed=2.5),
                   dict(stability=1.1),dict(renderer="external")):
            with self.assertRaises(ValueError):
                Options(**kw)
        for kw in (dict(air=-1.),dict(step=-1),dict(residual=(("unknown",1.),))):
            with self.assertRaises(ValueError):
                ActorState(**kw)


class TestScore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.actor = Actor()

    def score(self,text,**kw):
        return self.actor.plan(text,**kw)

    def test_inline_emotion_preserves_pronunciation(self):
        old = self.score("你好，我只是想买一只猫。")
        new = self.score("你[紧张]好，我**只是**想[开心]买一只猫。")
        self.assertEqual([(s.hanzi,s.tone,s.onset,s.final) for s in old.spans],
                         [(s.hanzi,s.tone,s.onset,s.final) for s in new.spans])
        self.assertEqual(new.spans[0].tone,2)
        self.assertEqual([s.tone for s in new.spans if s.hanzi=="只"],[3,1])
        self.assertEqual(new.deliveries[0].base.medoids,old.deliveries[0].base.medoids)
        for s in ("你在做什么？","你到底想说什么？"):
            self.assertEqual([(u.final,u.tone) for u in self.score(s).spans[-2:]],[("en",2),("e",5)])

    def test_repetition(self):
        p = self.score("我真的很想你……你能不能不要走。")
        self.assertFalse(any(b.truncate for b in p.deliveries[0].motion.beats))
        p = self.score("[口吃]我说错了，我是说，明天。")
        motion = p.deliveries[0].motion
        self.assertTrue(motion.beats[0].truncate)
        self.assertTrue(motion.beats[1].restart)
        self.assertLess(motion.spans[0].end_fr-motion.spans[0].split_fr,20)
        self.assertEqual(sum(b.truncate for b in motion.beats),1)

    def test_acceleration_and_focus(self):
        p = self.score(STORY[1])
        d = p.deliveries[0]
        rate = [(s.end_fr-s.start_fr)/(u.end_fr-u.start_fr)
                for u,s in zip(d.base.spans,d.motion.spans)]
        self.assertGreater(np.mean(rate[:3]),np.mean(rate[-3:])+.09)
        p = self.score("你**真的**还记得吗？")
        b = p.deliveries[0].motion.beats
        self.assertEqual([i for i,v in enumerate(b) if v.focus],[1,2])
        self.assertGreater(b[3].post,b[-1].post)

    def test_transition_swell_and_decay(self):
        d = self.score("[生气]你听我说，[逐渐转为温柔]事情已经过去了。")
        b = d.deliveries[0].motion.beats[4:]
        self.assertGreater(b[0].weight("angry"),.7)
        self.assertGreater(b[-1].weight("gentle"),.7)
        self.assertTrue(np.all(np.diff([q.weight("gentle") for q in b])>=0))
        p = self.score("[愤怒，逐渐积累]我跟你说过很多次了。")
        b = p.deliveries[0].motion.beats
        self.assertGreater(b[-1].weight("angry"),3*b[0].weight("angry"))
        p = self.score("[生气，慢慢消退]我一个人待一会儿。")
        b = p.deliveries[0].motion.beats
        self.assertLess(b[-1].weight("angry"),b[0].weight("angry")/3)

    def test_prior_context_is_owned_by_caller(self):
        a = self.score("[紧张]有声音。")
        b = self.score("原来是只猫。",state=a.state)
        c = self.score("原来是只猫。")
        self.assertGreater(b.deliveries[0].motion.beats[-1].weight("relief"),.5)
        self.assertFalse(c.deliveries[0].motion.beats[-1].mix)
        self.assertEqual(a.state.step,1)
        quiet = self.score("[停顿 2s]",state=a.state)
        self.assertLess(sum(dict(quiet.state.residual).values()),sum(dict(a.state.residual).values())*.2)
        self.assertFalse(self.score("[耳语]快走。").state.residual)

    def test_no_negative_keyword_polarity_error(self):
        cases = [("你别生气。","gentle"),("我不是不开心。","hesitant"),("我不开心。","sad"),
                 ("我没事……","restrained"),("你听见了吗？","tense"),("太好了！","excited")]
        for phrase,mood in cases:
            with self.subTest(phrase=phrase):
                b = self.score(phrase).deliveries[0].motion.beats[0]
                self.assertGreater(b.weight(mood),.2)
        self.assertFalse(self.score("他在说什么？").deliveries[0].motion.beats[0].mix)

    def test_breath_and_reaction_clock(self):
        p = self.score("".join(STORY[:4]))
        self.assertEqual(len(p.deliveries),4)
        self.assertTrue(any(e.kind=="refill" for e in p.events))
        self.assertFalse(any(b.breath for b in p.deliveries[2].motion.beats))
        self.assertGreater(p.deliveries[-1].motion.beats[0].weight("smile","stifle"),.5)
        q = self.score("".join(STORY[:4]),options=Options(auto_breath=False))
        self.assertEqual([e.kind for e in q.events if e.kind!="pause"],["chuckle"])
        for line in p.deliveries:
            self.assertTrue(np.all(np.diff(line.motion.positions)>=-1.e-8))
        spans = p.spans
        self.assertEqual(spans[-1].end_fr,len(p.ctrl.voiced))
        self.assertTrue(all(s.end_fr<=t.start_fr for s,t in zip(spans,spans[1:])))
        self.assertTrue(all(e.end_fr<=f.start_fr for e,f in zip(p.events,p.events[1:])))

    def test_no_mutation_when_adapting_voice(self):
        line, = parse_script("[喊叫]他在哪里！")
        base = self.actor.voice.plan(line)
        old = base.ctrl.copy()
        result,_,_ = perform_line(line,base,ActorState(),Options())
        self.assertFalse(np.shares_memory(result.log_env,base.ctrl.log_env))
        for k in ("f0_hz","log_env","voiced","bap","rd"):
            np.testing.assert_array_equal(getattr(base.ctrl,k),getattr(old,k))
        with self.assertRaises(ValueError):
            perform_line(line,replace(base,spans=[]),ActorState(),Options())
