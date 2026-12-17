"""E16 independent minimal-pair semantic focus and speaking-purpose benchmark.

Annotations (acceptable focus indices, avoid indices, expected/forbidden actions)
are authored independently of E15b outputs. Planning-only evaluation runs fast
via Actor.plan / Conversation.plan_turn; acoustic evaluation renders waveforms
under both uniform-gain and RMS-matched conditions with lexical tone checks.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import numpy as np
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx.expressive.acting import Actor, Conversation, Options, Turn
from .identity import cast
from .measure import db, frames, period_track, rms, write_report, write_wave
from .tone_check import combine, landmarks, risk
from . import OUT


@dataclass(frozen=True)
class FocusCase:
    case_id: str
    category: str
    text: str
    prompt: str = ""
    # Which spoken clause (0-based, split on punctuation/newlines/lines, or -1 for last)
    # is being evaluated for focus & action.
    clause: int = -1
    # Acceptable syllable indices WITHIN the evaluated clause (empty = no focus check).
    accept: tuple[int, ...] = ()
    # Syllable indices WITHIN the evaluated clause that should be avoided as focus.
    avoid: tuple[int, ...] = ()
    # Expected action kind on the evaluated clause: None = don't check, "" = must be empty,
    # or a specific action string ("order", "remind", ...).
    expect_action: str | None = None
    # Actions that MUST NOT be triggered on the evaluated clause.
    forbid_actions: tuple[str, ...] = ()
    # Expected style presence / absence on evaluated clause (optional).
    expect_styles: tuple[str, ...] = ()
    forbid_styles: tuple[str, ...] = ()
    note: str = ""


# Independently annotated minimal pairs (pre-registered before inspecting E15b outputs).
CASES: tuple[FocusCase, ...] = (
    # --- A. Q&A minimal pairs (including 我<->你 swap and tag coexistence) ---
    FocusCase("A1_loc", "qa_minimal", "你在那边等我。", prompt="我在哪儿等你？",
              accept=(2, 3), avoid=(0, 1, 4, 5), note="same line answering where (pronoun flip)"),
    FocusCase("A1_who", "qa_minimal", "你在那边等我。", prompt="我在那边等谁？",
              accept=(5,), avoid=(0, 1, 2, 3, 4), note="same line answering whom (pronoun flip)"),
    FocusCase("A1_loc_remind", "qa_minimal", "[提醒]你在那边等我。", prompt="我在哪儿等你？",
              accept=(2, 3), avoid=(0, 1, 4, 5), expect_action="remind",
              note="Q&A focus preserved under explicit [提醒]"),
    FocusCase("A1_who_gentle", "qa_minimal", "[温柔]你在那边等我。", prompt="我在那边等谁？",
              accept=(5,), avoid=(0, 1, 2, 3, 4), expect_styles=("gentle",),
              note="Q&A focus preserved under explicit [温柔]"),
    FocusCase("A2_obj", "qa_minimal", "你把那扇门关上。", prompt="我该把什么关上？",
              accept=(2, 3, 4), avoid=(0, 1, 5, 6), note="ba-object Q&A focus"),
    FocusCase("A2_act", "qa_minimal", "你把那扇门关上。", prompt="我把那扇门怎么处理？",
              accept=(5,), avoid=(0, 1, 2, 3, 4, 6), note="ba-verb Q&A focus, avoid weak 上"),
    FocusCase("A3_subj", "qa_minimal", "我明天去医院。", prompt="谁明天去医院？",
              accept=(0,), avoid=(1, 2, 3, 4, 5), note="subject Q&A focus"),
    FocusCase("A3_time", "qa_minimal", "我明天去医院。", prompt="你什么时候去医院？",
              accept=(1, 2), avoid=(0, 3, 4, 5), note="time Q&A focus with 你->我"),
    FocusCase("A3_dest", "qa_minimal", "我明天去医院。", prompt="你明天去哪儿？",
              accept=(4, 5), avoid=(0, 1, 2, 3), note="destination Q&A focus with 你->我"),
    FocusCase("A4_who", "qa_minimal", "这件事不能告诉他。", prompt="这件事不能告诉谁？",
              accept=(7,), avoid=(0, 1, 2, 3, 4, 5, 6), note="prohibition object Q&A"),
    FocusCase("A4_neg", "qa_minimal", "这件事不能告诉他。", prompt="我能把这件事告诉他吗？",
              accept=(3, 4), avoid=(0, 1, 2, 7), note="yes/no negation focus"),

    # --- B. Explicit speaking-purpose lexical centre selection ---
    FocusCase("B1_order_neg", "action_centre", "[命令]这件事不能告诉他。",
              accept=(3, 4, 5), avoid=(0, 1, 2), expect_action="order",
              note="prohibition order should hit 不能/告诉, not 这"),
    FocusCase("B2_remind_door", "action_centre", "[提醒]你把那扇门关上。",
              accept=(4, 5), avoid=(0, 1, 6), expect_action="remind",
              note="remind should hit 门/关, not weak complement 上"),
    FocusCase("B3_remind_come", "action_centre", "[提醒]你跟我一起过来。",
              accept=(2, 3, 5), avoid=(0, 4, 6), expect_action="remind",
              note="remind should avoid 起 in 一起"),
    FocusCase("B4_remind_time", "action_centre", "[提醒]下午三点在门口集合。",
              accept=(0, 1, 2, 3, 5, 6), avoid=(4,), expect_action="remind",
              note="remind hits time/location, not preposition 在"),
    FocusCase("B5_plead_stay", "action_centre", "[挽留]你先别走。",
              accept=(2, 3), avoid=(0,), expect_action="plead"),
    FocusCase("B6_plead_sit", "action_centre", "[挽留]再陪我坐一会儿。",
              accept=(0, 1, 2, 3), avoid=(5, 6), expect_action="plead"),
    FocusCase("B7_probe_help", "action_centre", "[试探]你方不方便帮个忙？",
              accept=(1, 4, 6), avoid=(0, 2, 5), expect_action="probe",
              note="avoid middle 不 in 方不方便 and classifier 个"),
    FocusCase("B8_probe_when", "action_centre", "[试探]这事能不能明天再说？",
              accept=(2, 5, 6), avoid=(0, 3), expect_action="probe",
              note="avoid 这 and middle 不 in 能不能"),
    FocusCase("B9_call_ahead", "action_centre", "[呼唤]你在前面慢点走！",
              accept=(2, 3, 4), avoid=(0, 1), expect_action="call",
              note="non-vocative 你 in long clause should not grab call nucleus"),
    FocusCase("B10_call_hey", "action_centre", "[呼唤]喂，你在哪儿？", clause=0,
              accept=(0,), expect_action="call", note="true vocative 喂 gets call nucleus"),
    FocusCase("B11_warn_car", "action_centre", "[示警]后面有车！",
              accept=(0, 1, 3), avoid=(2,), expect_action="warn"),
    FocusCase("B12_warn_switch", "action_centre", "[示警]你别碰那个开关！",
              accept=(1, 2), avoid=(0,), expect_action="warn",
              note="warn hits 别/碰, not initial 你"),
    FocusCase("B13_soothe_calm", "action_centre", "[安抚]你把心放宽。",
              accept=(2, 3, 4), avoid=(0, 1), expect_action="soothe"),
    FocusCase("B14_soothe_listen", "action_centre", "[安抚]慢点说，我听着呢。", clause=1,
              accept=(1,), avoid=(0, 2, 3), expect_action="soothe",
              note="avoid particle 着/呢"),
    FocusCase("B15_deny_alone", "action_centre", "[强撑]我一个人能搞定。",
              accept=(1, 4, 5), avoid=(0, 2), expect_action="deny"),
    FocusCase("B16_deny_wound", "action_centre", "[强撑]这点小伤算什么。",
              accept=(2, 3, 4), avoid=(0, 1), expect_action="deny"),

    # --- C. Negation scope & contrast ---
    FocusCase("C1_contrast_c1", "negation_contrast", "我不是在怪你，我是在担心你。", clause=0,
              accept=(4,), avoid=(0, 5), note="contrastive verb 怪"),
    FocusCase("C1_contrast_c2", "negation_contrast", "我不是在怪你，我是在担心你。", clause=1,
              accept=(3, 4), avoid=(0, 5), note="contrastive verb 担心"),
    FocusCase("C2_time_c1", "negation_contrast", "不是明天去，是后天去。", clause=0,
              accept=(2, 3), avoid=(4,), note="contrastive 明天"),
    FocusCase("C2_time_c2", "negation_contrast", "不是明天去，是后天去。", clause=1,
              accept=(1, 2), avoid=(3,), note="contrastive 后天"),
    FocusCase("C3_neg_scope", "negation_contrast", "我没说不去，我只是说晚一点。", clause=1,
              accept=(4, 5, 6), avoid=(0, 3), note="contrastive 晚一点"),
    FocusCase("C4_tell_me", "negation_contrast", "别把这件事告诉他，先告诉我。", clause=1,
              accept=(3,), avoid=(1, 2), note="given 告诉, new 我"),

    # --- D. Reported speech / negated command / quote guards (no false action) ---
    FocusCase("D1_report_warn", "guard_no_action", "他说别动。", expect_action=""),
    FocusCase("D2_sign_warn", "guard_no_action", "牌子上写着小心台阶。", expect_action=""),
    FocusCase("D3_neg_order", "guard_no_action", "我没让你站住。", expect_action=""),
    FocusCase("D4_report_run", "guard_no_action", "他刚才叫我快跑。", expect_action=""),
    FocusCase("D5_hypo_order", "guard_no_action", "如果他让你出去，你就走。", clause=0, expect_action=""),
    FocusCase("D6_neg_deny", "guard_no_action", "你别老说我没事。", expect_action=""),
    FocusCase("D7_report_plead", "guard_no_action", "别人说求求你了，我可没说。", clause=0, expect_action=""),
    FocusCase("D8_rhet_order", "guard_no_action", "谁让你把门关上的？", expect_action=""),
    FocusCase("D9_comma_report_remind", "guard_no_action", "妈妈说，记得带伞。", clause=1, expect_action="",
              note="cross-clause reported speech must not trigger remind"),
    FocusCase("D10_comma_report_warn", "guard_no_action", "他大喊着，快跑！", clause=1, expect_action="",
              note="cross-clause reported quote must not trigger warn"),
    FocusCase("D11_comma_neg_deny", "guard_no_action", "你别老跟我说，我没事……", clause=1, expect_action="",
              note="cross-clause quoted 我没事 must not trigger deny"),

    # --- E. Given information de-accenting ---
    FocusCase("E1_given_door", "given_info", "你把那扇门关上。", prompt="那扇门一直开着。",
              accept=(5,), avoid=(0, 1, 2, 3, 4, 6), note="那扇门 is given, 关 is new"),
    FocusCase("E2_given_tell", "given_info", "这件事不能告诉他。", prompt="我想把这件事告诉他。",
              accept=(3, 4), avoid=(0, 1, 2, 5, 6, 7), note="不能 is new"),
    FocusCase("E3_given_left", "given_info", "我还没走呢。", prompt="我以为你走了。",
              accept=(1, 2), avoid=(0, 3, 4), note="还没 is new, 走 is given"),

    # --- F. Self-correction ---
    FocusCase("F1_repair_loc", "self_correction", "你在门口等我，不对，你在那边等我。", clause=2,
              accept=(2, 3), avoid=(0, 1, 4, 5), note="corrected span is 那边, not 你"),
    FocusCase("F2_repair_time", "self_correction", "明天早上见，说错了，明天下午见。", clause=2,
              accept=(2, 3), avoid=(0, 1, 4), note="corrected span is 下午, not 明"),
    FocusCase("F3_repair_color", "self_correction", "你拿红的，不是，拿蓝的。", clause=2,
              accept=(1,), avoid=(0, 2), note="corrected span is 蓝"),

    # --- G. Explicit emphasis override, [恢复], [自动] ---
    FocusCase("G1_star_override", "override_stack", "[命令]你在**那边**等我。",
              accept=(2, 3), avoid=(0, 1, 4, 5), expect_action="order",
              note="explicit **那边** overrides order verb 等"),
    FocusCase("G2_recover_pop", "override_stack", "[温柔][命令]站住。[恢复]你先坐下。", clause=1,
              expect_action="", expect_styles=("gentle",),
              note="[恢复] pops [命令] while keeping [温柔]"),
    FocusCase("G3_auto_clear", "override_stack", "[温柔，命令]别走。[自动]明天再说。", clause=1,
              expect_action="", forbid_styles=("gentle", "serious", "suppressed"),
              note="[自动] clears persistent action and style"),
    FocusCase("G4_close_action", "override_stack", "[提醒]记得带伞。[/提醒]我们出发吧。", clause=1,
              expect_action="", note="[/提醒] closes action"),
    FocusCase("G5_star_over_qa", "override_stack", "你在那边**等**我。", prompt="我在哪儿等你？",
              accept=(4,), avoid=(2, 3), note="explicit **等** overrides Q&A focus"),

    # --- H. Ambiguity restraint & valid inference ---
    FocusCase("H1_ambig_q1", "restraint_infer", "你在那边等我？", expect_action="",
              note="plain question must not force probe/remind"),
    FocusCase("H2_ambig_q2", "restraint_infer", "他明天来吗？", expect_action=""),
    FocusCase("H3_ambig_q3", "restraint_infer", "你现在去哪儿？", expect_action=""),
    FocusCase("H4_impatient_q", "restraint_infer", "你能不能快点？", forbid_actions=("probe",),
              note="impatient 能不能快点 is not hesitant probe"),
    FocusCase("H5_plain_stmt", "restraint_infer", "你把门关上了。", expect_action=""),
    FocusCase("H6_infer_warn", "restraint_infer", "小心后面！", expect_action="warn",
              accept=(0, 1), avoid=()),
    FocusCase("H7_infer_remind", "restraint_infer", "记得把门关上。", expect_action="remind",
              accept=(3, 4), avoid=(5,)),
    FocusCase("H8_infer_probe", "restraint_infer", "你方不方便帮个忙？", expect_action="probe",
              accept=(1, 4, 6), avoid=(0, 2, 5)),
    FocusCase("H9_infer_soothe", "restraint_infer", "别怕，有我在。", clause=1, expect_action="soothe",
              accept=(1, 2), avoid=()),
    FocusCase("H10_infer_deny", "restraint_infer", "我真的没事……", expect_action="deny",
              accept=(1, 3, 4), avoid=(0,)),
    FocusCase("H11_infer_plead", "restraint_infer", "求求你别走。", expect_action="plead",
              accept=(0, 3, 4), avoid=()),
    FocusCase("H12_infer_order", "restraint_infer", "给我站住！", expect_action="order",
              accept=(2, 3), avoid=(0, 1)),
)


E15B_OPTIONS = Options(
    intensity=0.9, stability=0.55, auto_breath=False, seed=109,
    spectral=True, source=True, renderer="flow", calibration=True,
    joint=True, rhythm=True, inflection="context", coordination=True,
    landmarks=True, articulation="full", projection=True, actions=True,
    headroom_db=7.0,
)


def split_clauses(performance):
    """Return list of clauses as lists of (span, beat, timeline_row)."""
    clauses = []
    for d in performance.deliveries:
        spans = d.motion.spans
        beats = d.motion.beats
        marks = d.line.marks
        breaks = d.line.breaks
        start = 0
        for i, m in enumerate(marks):
            if breaks[i] or i + 1 == len(marks) or marks[i + 1].group != m.group:
                clauses.append(list(zip(spans[start:i + 1], beats[start:i + 1])))
                start = i + 1
    return clauses


def primary_focus_index(clause_items):
    """Determine the planned prominence/focus nucleus index inside one clause.

    Priority:
    1. Active action nucleus (b.action.kind and b.action.distance == 0)
    2. Explicit or discourse/QA focus (b.focus > 0; if span > 1, argmax accent/focus)
    3. Highest planned accent syllable
    """
    for i, (_, b) in enumerate(clause_items):
        if b.action.kind and b.action.distance == 0:
            return i, "action_nucleus"
    focused = [i for i, (_, b) in enumerate(clause_items) if b.focus > 0]
    if focused:
        if len(focused) == 1:
            return focused[0], "focus"
        best = max(focused, key=lambda i: (clause_items[i][1].focus, clause_items[i][1].accent))
        return best, "focus_span"
    best = int(np.argmax([b.accent for _, b in clause_items]))
    return best, "accent"


def evaluate_plan(actor: Actor, opts: Options, cases=CASES):
    """Run planning-only evaluation on all cases and return structured results."""
    scene = Conversation({"甲": actor, "乙": actor}, options=opts)
    rows = []
    for case in cases:
        if case.prompt:
            p0 = scene.plan_turn(Turn("甲", case.prompt))
            take = scene.plan_turn(Turn("乙", case.text), p0.state)
            perf = take.performance
            reply_kind = take.reply.kind
        else:
            perf = actor.plan(case.text, options=opts)
            reply_kind = ""
        clauses = split_clauses(perf)
        c_idx = case.clause if case.clause >= 0 else len(clauses) + case.clause
        items = clauses[c_idx]
        chars = "".join(s.hanzi for s, _ in items)
        idx, source = primary_focus_index(items)
        actions = sorted({b.action.kind for _, b in items if b.action.kind})
        action = actions[0] if len(actions) == 1 else ("+".join(actions) if actions else "")
        focus_indices = [i for i, (_, b) in enumerate(items) if b.focus > 0]
        styles = sorted({k for _, b in items for k, v in b.mix if v > 0.12})

        focus_hit = None
        avoid_hit = None
        if case.accept:
            # If there is an explicit/discourse focus span, count hit if primary is in accept
            focus_hit = idx in case.accept
        if case.avoid:
            avoid_hit = idx in case.avoid

        action_ok = None
        false_trigger = False
        if case.expect_action is not None:
            action_ok = (action == case.expect_action)
            if case.expect_action == "" and action != "":
                false_trigger = True
        if case.forbid_actions:
            ok_forbid = action not in case.forbid_actions
            action_ok = ok_forbid if action_ok is None else (action_ok and ok_forbid)
            if not ok_forbid:
                false_trigger = True

        style_ok = None
        if case.expect_styles or case.forbid_styles:
            style_ok = (all(st in styles for st in case.expect_styles)
                        and all(st not in styles for st in case.forbid_styles))

        passed = all(v is not False for v in (focus_hit, (not avoid_hit if avoid_hit is not None else None), action_ok, style_ok))
        rows.append({
            "id": case.case_id,
            "category": case.category,
            "prompt": case.prompt,
            "text": case.text,
            "clause_text": chars,
            "reply": reply_kind,
            "chosen_idx": idx,
            "chosen_char": chars[idx],
            "chosen_source": source,
            "focus_indices": focus_indices,
            "accept": list(case.accept),
            "avoid": list(case.avoid),
            "focus_hit": focus_hit,
            "avoid_hit": avoid_hit,
            "action": action,
            "expect_action": case.expect_action,
            "action_ok": action_ok,
            "false_trigger": false_trigger,
            "styles": styles,
            "style_ok": style_ok,
            "passed": passed,
            "note": case.note,
        })

    def agg(subset):
        f_cases = [r for r in subset if r["focus_hit"] is not None]
        a_cases = [r for r in subset if r["avoid_hit"] is not None]
        act_cases = [r for r in subset if r["action_ok"] is not None]
        guard_cases = [r for r in subset if r["expect_action"] == "" or r["false_trigger"]]
        return {
            "total": len(subset),
            "passed": sum(r["passed"] for r in subset),
            "focus_hit": sum(r["focus_hit"] for r in f_cases),
            "focus_total": len(f_cases),
            "avoid_hit": sum(r["avoid_hit"] for r in a_cases),
            "avoid_total": len(a_cases),
            "action_ok": sum(r["action_ok"] for r in act_cases),
            "action_total": len(act_cases),
            "false_triggers": sum(r["false_trigger"] for r in subset),
            "guard_total": len(guard_cases),
        }

    cats = {}
    for c in dict.fromkeys(r["category"] for r in rows):
        cats[c] = agg([r for r in rows if r["category"] == c])
    return {"options": vars(opts), "overall": agg(rows), "by_category": cats, "rows": rows}


def _rms_match(y, target_rms):
    cur = float(np.sqrt(np.mean(y * y)))
    if cur < 1e-7:
        return y.copy()
    z = y * (target_rms / cur)
    peak = float(np.max(np.abs(z)))
    if peak > 0.97:
        z = z * (0.97 / peak)
    return z


def _measure_clause(y, perf, clause_idx=-1):
    """Measure per-syllable level (dB), log vowel duration, register (st), and pitch trace."""
    hz, corr, _ = period_track(y, lo=69., hi=480.)
    st = 12. * np.log2(hz / 200.)
    st[corr < 0.6] = np.nan
    amp = gaussian_filter1d(db(rms(frames(y, 480), 1)), 1.)
    # Map clause spans to global offsets
    global_clauses = []
    for d in perf.deliveries:
        off = d.offset
        marks = d.line.marks
        breaks = d.line.breaks
        start = 0
        for i, m in enumerate(marks):
            if breaks[i] or i + 1 == len(marks) or marks[i + 1].group != m.group:
                spans = [replace(s, start_fr=off + s.start_fr, split_fr=off + s.split_fr, end_fr=off + s.end_fr)
                         for s in d.motion.spans[start:i + 1]]
                beats = d.motion.beats[start:i + 1]
                global_clauses.append(list(zip(spans, beats)))
                start = i + 1
    c_idx = clause_idx if clause_idx >= 0 else len(global_clauses) + clause_idx
    items = global_clauses[c_idx]
    lex, vals, traces = [], [], []
    for s, _ in items:
        lex.append((s.hanzi, s.onset, s.final, s.tone))
        n = max(1, s.end_fr - s.split_fr)
        idx = landmarks(s.split_fr, s.end_fr)
        idx = np.clip(idx, 0, len(st) - 1)
        f0 = st[idx]
        v = f0[np.isfinite(f0)]
        h = float(np.median(v)) if len(v) >= 5 else np.nan
        lv = float(np.mean(amp[idx]))
        traces.append(f0)
        vals.append((lv, float(np.log(n * 5.)), h))
    return tuple(lex), np.asarray(vals), np.asarray(traces), items


def _relative_delta(ref_vals, test_vals):
    x = test_vals - ref_vals
    for c in range(3):
        col = x[:, c]
        keep = np.isfinite(col)
        if keep.any():
            x[:, c] = col - np.mean(col[keep])
    return x


@dataclass
class _ToneProxy:
    lexical: tuple
    pitch: np.ndarray


def evaluate_acoustic(actors, opts: Options, label: str, write_audio: bool = False):
    """Compare inferred, explicit tag, explicit star focus, and actions=False on minimal pairs.

    Reports both uniform-gain and RMS-matched target-syllable level, duration, register,
    and lexical tone preservation.
    """
    # Counterfactual minimal pairs with fixed text, actor, affect, and seed
    qa_pairs = (
        ("qa_loc_vs_who", "你在那边等我。",
         (("loc", "我在哪儿等你？", (2, 3)), ("who", "我在那边等谁？", (5,)))),
        ("qa_door_obj_vs_act", "你把那扇门关上。",
         (("obj", "我该把什么关上？", (2, 3, 4)), ("act", "我把那扇门怎么处理？", (5,)))),
        ("qa_hosp_sub_time_dest", "我明天去医院。",
         (("subj", "谁明天去医院？", (0,)), ("time", "你什么时候去医院？", (1, 2)), ("dest", "你明天去哪儿？", (4, 5)))),
    )
    # Four-mode comparison on controlled lines: infer vs explicit tag vs explicit star vs actions=False
    mode_lines = (
        ("mode_wait", "你在那边等我。", "提醒", (2, 3), "你在**那边**等我。"),
        ("mode_forbid", "这件事不能告诉他。", "命令", (3, 4, 5), "这件事**不能**告诉他。"),
        ("mode_stay", "你先别走。", "挽留", (2, 3), "你先**别走**。"),
        ("mode_probe", "你方不方便帮个忙？", "试探", (1, 4, 6), "你**方**不方便帮个忙？"),
        ("mode_door", "你把那扇门关上。", "提醒", (4, 5), "你把那扇门**关**上。"),
        ("mode_warn", "你别碰那个开关！", "示警", (1, 2), "你**别碰**那个开关！"),
    )

    qa_results = []
    mode_results = []
    all_tone = []
    audio_clips = []

    for voice_i, actor in enumerate(actors):
        scene = Conversation({"甲": actor, "乙": actor}, options=opts)
        # 1. Q&A minimal pairs
        for pid, ans, conds in qa_pairs:
            # Neutral baseline without prompt
            y_ref, p_ref = actor.render(f"[中性]{ans}", options=opts)
            ref_rms = float(np.sqrt(np.mean(y_ref * y_ref)))
            lex_ref, v_ref, tr_ref, _ = _measure_clause(y_ref, p_ref)
            for cname, q, accept in conds:
                p0 = scene.plan_turn(Turn("甲", q))
                y_raw, take = scene.render_turn(Turn("乙", ans), p0.state)
                y_u = y_raw[take.gap_fr * 120:]  # HOP=120
                y_m = _rms_match(y_u, ref_rms)
                lex_u, v_u, tr_u, items = _measure_clause(y_u, take.performance)
                _, v_m, _, _ = _measure_clause(y_m, take.performance)
                du = _relative_delta(v_ref, v_u)
                dm = _relative_delta(v_ref, v_m)
                idx, src = primary_focus_index(items)
                t_rec = risk(_ToneProxy(lex_ref, tr_ref), _ToneProxy(lex_u, tr_u))
                all_tone.extend(t_rec)
                # Best accepted syllable relative delta
                best_acc = max(accept, key=lambda k: du[k, 0])
                qa_results.append({
                    "voice": voice_i, "pair": pid, "cond": cname, "question": q, "answer": ans,
                    "chosen_idx": idx, "chosen_char": lex_u[idx][0], "source": src,
                    "hit": idx in accept,
                    "uniform_level_db": float(du[best_acc, 0]),
                    "rms_matched_level_db": float(dm[best_acc, 0]),
                    "log_ms": float(du[best_acc, 1]),
                    "register_st": float(du[best_acc, 2]) if np.isfinite(du[best_acc, 2]) else None,
                    "level_peak_in_accept": int(int(np.argmax(du[:, 0])) in accept),
                    "hold_peak_in_accept": int(int(np.argmax(du[:, 1])) in accept),
                    "tone": combine(t_rec),
                })
                if write_audio and voice_i == 0 and pid == "qa_loc_vs_who":
                    audio_clips.append((f"qa_{cname}_uniform", y_u))
                    audio_clips.append((f"qa_{cname}_rms", y_m))

        # 2. Four conditions: actions=False, infer, explicit tag, explicit star focus
        opts_off = replace(opts, actions=False)
        for mid, text, act_cn, accept, starred in mode_lines:
            y_ref, p_ref = actor.render(f"[中性]{text}", options=opts_off)
            ref_rms = float(np.sqrt(np.mean(y_ref * y_ref)))
            lex_ref, v_ref, tr_ref, _ = _measure_clause(y_ref, p_ref)
            cond_specs = (
                ("actions_off", f"[中性，{act_cn}]{text}", opts_off),
                ("infer", text, opts),
                ("explicit_tag", f"[中性，{act_cn}]{text}", opts),
                ("explicit_focus", f"[中性，{act_cn}]{starred}", opts),
            )
            for mode_name, render_text, ropt in cond_specs:
                y_u, perf = actor.render(render_text, options=ropt)
                y_m = _rms_match(y_u, ref_rms)
                lex_u, v_u, tr_u, items = _measure_clause(y_u, perf)
                if lex_u != lex_ref:
                    # Only compare same-length lines for tone/relative delta (e.g. starred changed length for probe)
                    continue
                _, v_m, _, _ = _measure_clause(y_m, perf)
                du = _relative_delta(v_ref, v_u)
                dm = _relative_delta(v_ref, v_m)
                idx, src = primary_focus_index(items)
                t_rec = risk(_ToneProxy(lex_ref, tr_ref), _ToneProxy(lex_u, tr_u))
                all_tone.extend(t_rec)
                target_idx = idx if idx in accept else accept[0]
                mode_results.append({
                    "voice": voice_i, "line": mid, "mode": mode_name, "act": act_cn,
                    "chosen_idx": idx, "chosen_char": lex_u[idx][0], "source": src,
                    "hit": idx in accept,
                    "uniform_level_db": float(du[target_idx, 0]),
                    "rms_matched_level_db": float(dm[target_idx, 0]),
                    "log_ms": float(du[target_idx, 1]),
                    "register_st": float(du[target_idx, 2]) if np.isfinite(du[target_idx, 2]) else None,
                    "level_peak_in_accept": int(int(np.argmax(du[:, 0])) in accept),
                    "hold_peak_in_accept": int(int(np.argmax(du[:, 1])) in accept),
                    "tone": combine(t_rec),
                })

    if write_audio and audio_clips:
        for name, wav in audio_clips:
            write_wave(OUT / f"{label}_{name}.wav", wav)

    def summarize(rows):
        if not rows:
            return {}
        return {
            "n": len(rows),
            "hit": sum(r["hit"] for r in rows),
            "level_peak_in_accept": sum(r["level_peak_in_accept"] for r in rows),
            "hold_peak_in_accept": sum(r["hold_peak_in_accept"] for r in rows),
            "median_uniform_db": float(np.median([r["uniform_level_db"] for r in rows])),
            "median_rms_db": float(np.median([r["rms_matched_level_db"] for r in rows])),
            "median_log_ms": float(np.median([r["log_ms"] for r in rows])),
            "median_reg_st": float(np.nanmedian([r["register_st"] if r["register_st"] is not None else np.nan for r in rows])),
        }

    by_mode = {m: summarize([r for r in mode_results if r["mode"] == m])
               for m in ("actions_off", "infer", "explicit_tag", "explicit_focus")}
    report = {
        "options": vars(opts),
        "qa_summary": summarize(qa_results),
        "mode_summary": by_mode,
        "tone_overall": combine(all_tone),
        "qa_rows": qa_results,
        "mode_rows": mode_results,
    }
    write_report(label + ".json", report)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="E16_plan")
    ap.add_argument("--acoustic", action="store_true")
    ap.add_argument("--audio", action="store_true")
    args = ap.parse_args()
    actor = Actor()
    plan_report = evaluate_plan(actor, E15B_OPTIONS)
    write_report(args.label + "_plan.json", plan_report)
    ov = plan_report["overall"]
    print(f"PLAN overall: passed {ov['passed']}/{ov['total']} | "
          f"focus {ov['focus_hit']}/{ov['focus_total']} | "
          f"avoid {ov['avoid_hit']}/{ov['avoid_total']} | "
          f"action {ov['action_ok']}/{ov['action_total']} | "
          f"false_triggers {ov['false_triggers']}")
    for cat, stats in plan_report["by_category"].items():
        print(f"  {cat:18s}: pass {stats['passed']:2d}/{stats['total']:2d} "
              f"focus {stats['focus_hit']:2d}/{stats['focus_total']:2d} "
              f"avoid {stats['avoid_hit']:2d}/{stats['avoid_total']:2d} "
              f"act {stats['action_ok']:2d}/{stats['action_total']:2d} "
              f"fp {stats['false_triggers']}")
    fails = [r for r in plan_report["rows"] if not r["passed"]]
    print(f"\nFailures ({len(fails)}):")
    for r in fails:
        print(f"  {r['id']:18s} [{r['clause_text']}] chosen={r['chosen_idx']}({r['chosen_char']},{r['chosen_source']}) "
              f"accept={r['accept']} avoid={r['avoid']} act={r['action']!r}(exp={r['expect_action']!r}) "
              f"styles={r['styles']}")
    if args.acoustic:
        ac = evaluate_acoustic(cast(), E15B_OPTIONS, args.label + "_acoustic", write_audio=args.audio)
        print("\nACOUSTIC qa:", ac["qa_summary"])
        for m, st in ac["mode_summary"].items():
            print(f"  mode {m:15s}:", st)
        print("  tone:", ac["tone_overall"])


if __name__ == "__main__":
    main()
