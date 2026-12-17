"""E18 multi-turn dramatic conversation stress test.

Tests intra-utterance emotional transitions, cross-turn Q&A with pronoun flip,
self-correction, contrast, paralinguistic events (P10b laugh/chuckle/sigh),
choked crying, true whisper, breath budgets, and strict role isolation.
"""
from __future__ import annotations

import argparse
import numpy as np

from exp_20_pybot_larynx import HOP
from exp_20_pybot_larynx.expressive.acting import Conversation, Options, Turn
from .focus_bench import primary_focus_index, split_clauses
from .identity import cast
from .measure import db, frames, period_track, rms, write_report, write_wave
from . import OUT


DRAMA_1 = (
    Turn("甲", "[小声，紧张]等等……你听见外面的脚步声了吗？"),
    Turn("乙", "嗯，我也听到了。[低声]你先别动。"),
    Turn("甲", "[试探]你能不能去门口看看？"),
    Turn("乙", "[松口气]啊，原来是只猫！[轻笑]吓死我了。"),
    Turn("甲", "[大笑][惊讶]真的假的？[恢复]我还以为有人来了呢。"),
    Turn("乙", "[耳语]嘘，别吵醒它。"),
)

DRAMA_2 = (
    Turn("甲", "[压抑]你别再说了，[逐渐转为愤怒]我真的受够了！"),
    Turn("乙", "[强忍哭声]我没事……真的没事。"),
    Turn("甲", "[叹气]对不起，[逐渐转为温柔]我不是在怪你，我是在担心你。"),
    Turn("乙", "[委屈]那你刚才干嘛那么凶……"),
    Turn("甲", "[安抚]别怕，有我在。[提醒]明天早上见，说错了，明天下午见。"),
    Turn("乙", "[微笑]好，我在哪儿等你？"),
    Turn("甲", "[温柔，提醒]你在那边等我。"),
)


def run_drama(label: str, opts: Options, write_audio: bool = True):
    female, male = cast()
    scene = Conversation({"甲": female, "乙": male}, options=opts)
    report = {"options": vars(opts), "scenes": {}}
    for name, turns in (("suspense_to_relief", DRAMA_1), ("conflict_to_reconcile", DRAMA_2)):
        audio, takes = scene.render(turns)
        assert np.isfinite(audio).all(), f"Non-finite audio in {name}"
        assert float(np.max(np.abs(audio))) <= 0.9701, f"Clipping in {name}"
        turn_rows = []
        for idx, take in enumerate(takes):
            p = take.performance
            clauses = split_clauses(p)
            clause_info = []
            for cl in clauses:
                chars = "".join(s.hanzi for s, _ in cl)
                fi, fsrc = primary_focus_index(cl)
                acts = sorted({b.action.kind for _, b in cl if b.action.kind})
                clause_info.append({
                    "text": chars,
                    "focus_idx": fi,
                    "focus_char": chars[fi],
                    "focus_src": fsrc,
                    "action": acts[0] if acts else "",
                })
            min_air = min((b.air for d in p.deliveries for b in d.motion.beats), default=1.0)
            events = [e.kind for e in p.events if e.kind != "pause"]
            # Check whisper turn is genuinely unvoiced
            v_frac = float(np.mean(p.ctrl.voiced)) if len(p.ctrl.voiced) else 0.0
            turn_rows.append({
                "turn": idx,
                "role": take.turn.role,
                "reply": take.reply.kind,
                "gap_ms": 5 * take.gap_fr,
                "dur_ms": 5 * (take.end_fr - take.start_fr),
                "min_air": round(float(min_air), 4),
                "voiced_frac": round(v_frac, 4),
                "events": events,
                "clauses": clause_info,
            })
        if write_audio:
            write_wave(OUT / f"{label}_{name}.wav", audio)
        report["scenes"][name] = {
            "total_sec": round(len(audio) / 24000.0, 3),
            "peak": round(float(np.max(np.abs(audio))), 4),
            "rms_db": round(float(db(rms(audio))), 2),
            "turns": turn_rows,
        }
        print(f"=== {name}: {len(audio)/24000:.2f}s peak={np.max(np.abs(audio)):.3f} ===")
        for tr in turn_rows:
            cstr = " | ".join(f"{c['text']}[{c['focus_char']}:{c['focus_src']}/{c['action']}]" for c in tr["clauses"])
            print(f"  T{tr['turn']} {tr['role']} ({tr['reply']:10s} gap={tr['gap_ms']:3d}ms air={tr['min_air']:.2f} ev={tr['events']}): {cstr}")
    write_report(label + ".json", report)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="E18_drama")
    args = ap.parse_args()
    opts = Options(renderer="flow", inflection="context", articulation="full",
                   auto_breath=True, headroom_db=7.0, seed=800)
    run_drama(args.label, opts)
