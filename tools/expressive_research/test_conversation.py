"""Behaviour of conversational timing, role-local state and information focus."""
from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from exp_20_pybot_larynx import HOP
from exp_20_pybot_larynx.expressive.acting import Actor, Conversation, Turn, Options, SceneState
from exp_20_pybot_larynx.expressive.acting.reply import _answer_focus


class TestConversation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.actor = Actor()
        cls.scene = Conversation({"甲":cls.actor,"乙":cls.actor},options=Options(seed=2029))

    def prompt(self,s):
        return self.scene.plan_turn(Turn("甲",s)).state

    def response(self,s,q="嗯。"):
        return self.scene.plan_turn(Turn("乙",q),self.prompt(s))

    def test_same_word_different_context(self):
        items = (("今天轮到你了吗？","affirm"),("你听到脚步声了吗？","listen"),
                 ("我没事……真的。","reassure"),("我们赢了！","share_joy"),
                 ("已经安全了。","release"),("[生气]你到底听懂了没有！","hesitate"))
        replies = [self.response(q) for q,_ in items]
        self.assertEqual([r.reply.kind for r in replies],[k for _,k in items])
        self.assertEqual(len({r.before for r in replies}),1)
        self.assertTrue(all("".join(s.hanzi for s in r.performance.spans)=="嗯" for r in replies))
        self.assertLess(replies[0].gap_fr,replies[2].gap_fr)
        self.assertLess(replies[1].end_fr-replies[1].start_fr,replies[4].end_fr-replies[4].start_fr)
        self.assertGreater(replies[3].performance.deliveries[0].motion.beats[0].weight("happy"),.3)
        self.assertGreater(self.response("你听到脚步声了吗？","原来是只猫。").performance.deliveries[
            0].motion.beats[0].weight("relief"),.6)

    def test_no_physical_carry_between_roles(self):
        before = self.prompt("[强忍哭声]我真的一直在等你回来。")
        a = before.for_role("甲")
        self.assertTrue(a.state.residual)
        self.assertLess(a.state.air,.86)
        b = self.scene.plan_turn(Turn("乙","嗯，我在。"),before)
        self.assertEqual(b.before.air,1.)
        self.assertEqual(b.before.residual,())
        self.assertEqual(b.before.step,0)
        self.assertEqual(b.state.for_role("甲"),a)
        a2 = self.scene.plan_turn(Turn("甲","我一直在想。"),b.state)
        self.assertGreater(a2.before.air,a.state.air)
        self.assertEqual(a2.before.step,a.state.step)
        self.assertLess(dict(a2.before.residual)["restrained"],dict(a.state.residual)["restrained"])
        self.assertNotIn("gentle",dict(a2.before.residual))
        self.assertEqual(b.state.for_role("乙").state.step,1)
        self.assertEqual(self.scene.plan_turn(Turn("甲","嗯。"),before).reply.kind,"continue")

    def test_qa_contrast(self):
        answer = "小林明天去上海。"
        for q,ch in (("谁明天去上海？","林"),("小林什么时候去上海？","明"),
                     ("小林明天去哪儿？","海"),("明天谁去上海？","林")):
            take = self.response(q,answer)
            self.assertEqual([x["char"] for x in take.performance.timeline() if x.get("focus")],[ch])
            self.assertEqual("".join(s.hanzi for s in take.performance.spans),answer[:-1])
        self.assertEqual(_answer_focus("谁明天去上海","换个话题").index,-1)
        for question,answer,i in (("我什么时候要买苹果","我今天要买苹果",1),
                                  ("她哪天去书店","她昨天去书店",1),
                                  ("谁在家等你","爷爷在家等你",1),
                                  ("你什么时候回来","今天不去了", -1)):
            self.assertEqual(_answer_focus(question,answer).index,i)
        a = self.response("谁明天去上海？","小林**明天**去上海。")
        self.assertEqual([x["char"] for x in a.performance.timeline() if x.get("focus")],["明","天"])

    def test_script_priority_and_first_clause(self):
        a = self.response("我们赢了！","[中性]嗯。")
        self.assertEqual(a.reply.kind,"directed")
        self.assertFalse(a.performance.state.residual)
        b = self.response("我们赢了！","[低声]嗯。")
        self.assertEqual(dict(b.performance.state.residual),{"low":.9})
        b = self.response("我们赢了！","[抽泣]嗯。")
        self.assertEqual(b.reply.kind,"event")
        self.assertGreater(dict(b.performance.state.residual).get("restrained",0),.3)
        c = self.response("我们赢了！","嗯，我好困。")
        self.assertGreater(dict(c.performance.state.residual).get("tired",0),.38)
        self.assertEqual(self.response("[呜咽]").reply.kind,"reassure")
        self.assertEqual(self.response("[轻笑]").reply.kind,"share_joy")
        d = self.response("今天轮到你了吗？","嗯……好。")
        self.assertEqual(d.reply.kind,"consider")

    def test_frame_accurate_resumption_and_padding(self):
        one = Turn("甲","快看！",gap_ms=30)
        two = Turn("乙","好。",gap_ms=183)
        y,takes = self.scene.render([one,two])
        a,b = takes
        self.assertEqual(a.start_fr,6)
        self.assertEqual(b.start_fr-a.end_fr,37)
        self.assertEqual(len(y),b.end_fr*HOP)
        self.assertFalse(y[a.end_fr*HOP:b.start_fr*HOP].any())
        z,tail = self.scene.render([two],state=a.state)
        np.testing.assert_array_equal(y[a.end_fr*HOP:],z)
        self.assertEqual(tail[0].timeline(),b.timeline())
        self.assertEqual(b.timeline()["items"][0]["start_ms"],b.start_fr*5)
        self.assertEqual(b.performance.timeline()[0]["start_ms"],0)
        self.assertEqual(self.response("好。[停顿 400ms]").gap_fr,0)
        self.assertEqual(self.response("好。","[停顿 190ms]嗯。").gap_fr,0)
        new,t = self.scene.render_turn(replace(two,options=Options(renderer="pulse")),a.state)
        self.assertEqual(t.performance.options.renderer,"pulse")
        self.assertEqual(len(z),len(new))

    def test_invalid_turns(self):
        with self.assertRaises(ValueError):
            self.scene.render([])
        with self.assertRaises(ValueError):
            self.scene.plan_turn(Turn("丙","好。"),SceneState())
        for gap in (float("nan"),-10,61000):
            with self.assertRaises(ValueError):
                Turn("甲","好。",gap_ms=gap)
