"""Build a self-contained, zero-leakage blind-listening HTML package for E20.

Outputs under exp_20_pybot_larynx/samples/expressive_research/blind_listen_e20/:
  - index.html         (works directly via file:// or local http.server)
  - audio/*.wav        (opaque filenames, RMS-matched per pair / ID set)
  - key_reference.json (offline key)

Directly tests E20 against E0 (Stage 8), Ablation (v2+off), and archived E19 WAVs
(P11b laugh/sigh/sob + E19_drama_conflict) on the exact pain points from Round 1.
"""
from __future__ import annotations

import base64
import json
from dataclasses import replace
from pathlib import Path
import random
import shutil

import numpy as np
from scipy.io import wavfile

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.expressive.acting import Actor, Options
from . import OUT
from .baseline import ANCHOR, Baseline, load_base
from .make_blind_page import (
    ABLATION_OPTS,
    E19_OPTS as E20_OPTS,
    HTML_TEMPLATE,
    _active_rms,
    _load_wav,
    _match_rms,
    _save_wav,
)

BLIND_DIR = OUT / "blind_listen_e20"
AUDIO_DIR = BLIND_DIR / "audio"


def _render_pair_ab(actor: Actor, old: Baseline, rng: random.Random):
    specs = [
        # --- 5 trials: E20 vs E0 (Stage 8) on the exact Round-1 scenarios ---
        dict(
            group="E20_vs_E0",
            prompt="愤怒质问（复测 Round-1 -2 败项）",
            text="你到底有没有认真听我刚才说的话？",
            note="比较愤怒真实张力、发声是否尖细刺耳、字调是否自然",
            render_cur=lambda: actor.render("你到底有没有认真听我刚才说的话？", mode="angry", options=E20_OPTS)[0],
            render_ref=lambda: old("你到底有没有认真听我刚才说的话？", "angry", seed=109, intensity=0.9)[0],
            ref_label="E0_Stage8",
        ),
        dict(
            group="E20_vs_E0",
            prompt="恐惧紧张（复测 Round-1 -1 败项）",
            text="好像有什么东西在外面，千万别出声。",
            note="比较紧张颤抖感与自然度（是否尖细僵硬）",
            render_cur=lambda: actor.render("好像有什么东西在外面，千万别出声。", mode="fearful", options=E20_OPTS)[0],
            render_ref=lambda: old("好像有什么东西在外面，千万别出声。", "fearful", seed=109, intensity=0.9)[0],
            ref_label="E0_Stage8",
        ),
        dict(
            group="E20_vs_E0",
            prompt="真实耳语（复测「嘘对了但后面电流麦」）",
            text="嘘，别吵醒它，我们慢慢退出去。",
            note="重点听「嘘」之后说话是否柔和像真耳语，而非电流麦刺耳白噪",
            render_cur=lambda: actor.render("嘘，别吵醒它，我们慢慢退出去。", mode="whisper", options=E20_OPTS)[0],
            render_ref=lambda: old("嘘，别吵醒它，我们慢慢退出去。", "whisper", seed=109, intensity=0.9)[0],
            ref_label="E0_Stage8",
        ),
        dict(
            group="E20_vs_E0",
            prompt="笑声衔接说话（复测「电流麦笑」）",
            text="[大笑]真的假的？我还以为有人来了呢。",
            note="重点听笑声是否像真人「哈哈」而非电流麦/机器人，以及接词自然度",
            render_cur=lambda: actor.render("[大笑]真的假的？我还以为有人来了呢。", options=E20_OPTS)[0],
            render_ref=lambda: old("[大笑]真的假的？我还以为有人来了呢。", "auto", seed=109, intensity=0.9)[0],
            ref_label="E0_Stage8",
        ),
        dict(
            group="E20_vs_E0",
            prompt="温柔情绪朗读（验证保持优势）",
            text=ANCHOR,
            note="比较哪一条听起来更柔和自然、少机械感",
            render_cur=lambda: actor.render(ANCHOR, mode="gentle", options=E20_OPTS)[0],
            render_ref=lambda: old(ANCHOR, "gentle", seed=109, intensity=0.9)[0],
            ref_label="E0_Stage8",
        ),
        # --- 2 trials: E20 vs Ablation (v2+off) on Round-1 losses ---
        dict(
            group="E20_vs_Ablation",
            prompt="句内情绪转折：压抑 → 愤怒（复测 Round-1 -1 败项）",
            text="[压抑]你别再说了，[逐渐转为愤怒]我真的受够了！",
            note="比较情绪从忍耐到爆发的质感、连贯度与是否发尖刺耳",
            render_cur=lambda: actor.render("[压抑]你别再说了，[逐渐转为愤怒]我真的受够了！", options=E20_OPTS)[0],
            render_ref=lambda: actor.render("[压抑]你别再说了，[逐渐转为愤怒]我真的受够了！", options=ABLATION_OPTS)[0],
            ref_label="Ablation_v2_off",
        ),
        dict(
            group="E20_vs_Ablation",
            prompt="强忍哭声与哽咽（复测 Round-1 -1 败项）",
            text="[强忍哭声]我没事，真的没事。",
            note="比较哽咽哭腔是否自然不刺耳、无叠加生硬抖动",
            render_cur=lambda: actor.render("[强忍哭声]我没事，真的没事。", options=E20_OPTS)[0],
            render_ref=lambda: actor.render("[强忍哭声]我没事，真的没事。", options=ABLATION_OPTS)[0],
            ref_label="Ablation_v2_off",
        ),
        # --- 3 trials: Direct head-to-head E20 vs archived E19 WAVs! ---
        dict(
            group="E20_vs_E19",
            prompt="独立副语言对比：大笑（旧版 vs 新版盲比）",
            text="[大笑]",
            note="比较哪一条更像真人发笑、少了电流麦/金属感",
            render_cur=lambda: _load_wav(OUT / "P12" / "大笑.wav"),
            render_ref=lambda: _load_wav(OUT / "P11b" / "大笑.wav"),
            ref_label="E19_P11b",
        ),
        dict(
            group="E20_vs_E19",
            prompt="独立副语言对比：叹气（旧版 vs 新版盲比）",
            text="[叹气]",
            note="比较哪一条呼气更柔和自然、无金属嘶嘶声",
            render_cur=lambda: _load_wav(OUT / "P12" / "叹气.wav"),
            render_ref=lambda: _load_wav(OUT / "P11b" / "叹气.wav"),
            ref_label="E19_P11b",
        ),
        dict(
            group="E20_vs_E19",
            prompt="独立副语言对比：抽泣（旧版 vs 新版盲比）",
            text="[抽泣]",
            note="比较哪一条更容易听出是抽泣哭声（而非发闷不明声音）",
            render_cur=lambda: _load_wav(OUT / "P12" / "抽泣.wav"),
            render_ref=lambda: _load_wav(OUT / "P11b" / "抽泣.wav"),
            ref_label="E19_P11b",
        ),
    ]

    order = list(range(len(specs)))
    rng.shuffle(order)

    public_items = []
    key_items = {}
    for idx, spec_idx in enumerate(order, start=1):
        spec = specs[spec_idx]
        tid = f"ab_{idx:02d}"
        y_cur = _match_rms(spec["render_cur"]())
        y_ref = _match_rms(spec["render_ref"]())
        cur_on_a = bool(rng.randint(0, 1))
        if cur_on_a:
            y_a, y_b = y_cur, y_ref
            arm_a, arm_b = "E20", spec["ref_label"]
        else:
            y_a, y_b = y_ref, y_cur
            arm_a, arm_b = spec["ref_label"], "E20"
        dur_a = _save_wav(AUDIO_DIR / f"{tid}_a.wav", y_a)
        dur_b = _save_wav(AUDIO_DIR / f"{tid}_b.wav", y_b)
        public_items.append(dict(
            id=tid,
            prompt=spec["prompt"],
            text=spec["text"],
            note=spec["note"],
            audio_a=f"audio/{tid}_a.wav",
            audio_b=f"audio/{tid}_b.wav",
            dur_a=dur_a,
            dur_b=dur_b,
        ))
        key_items[tid] = dict(
            group=spec["group"],
            prompt=spec["prompt"],
            arm_a=arm_a,
            arm_b=arm_b,
            e19_side="A" if cur_on_a else "B",
        )
    return public_items, key_items


def _render_identifications(actor: Actor, rng: random.Random):
    act_choices = ["提醒", "挽留", "命令", "试探", "呼唤", "安抚", "示警", "强撑"]
    act_specs = [
        dict(subtype="act_eqrms", text="你把那扇门关上。", script="[中性，命令]你把那扇门**关**上。", truth="命令", choices=act_choices),
        dict(subtype="act_eqrms", text="你把那扇门关上。", script="[中性，示警]你把那扇门**关**上。", truth="示警", choices=act_choices),
        dict(subtype="act_eqrms", text="你把那扇门关上。", script="[中性，安抚]你把那扇门**关**上。", truth="安抚", choices=act_choices),
        dict(subtype="act_eqrms", text="你把那扇门关上。", script="[中性，试探]你把那扇门**关**上。", truth="试探", choices=act_choices),
    ]
    quiet_choices = ["轻声", "小声", "气声", "耳语"]
    quiet_specs = [
        dict(subtype="quiet_eqrms", text="你在那边等我。", script="[轻声]你在那边等我。", truth="轻声", choices=quiet_choices),
        dict(subtype="quiet_eqrms", text="你在那边等我。", script="[小声]你在那边等我。", truth="小声", choices=quiet_choices),
        dict(subtype="quiet_eqrms", text="你在那边等我。", script="[气声]你在那边等我。", truth="气声", choices=quiet_choices),
        dict(subtype="quiet_eqrms", text="你在那边等我。", script="[耳语]你在那边等我。", truth="耳语", choices=quiet_choices),
    ]
    rng.shuffle(act_specs)
    rng.shuffle(quiet_specs)
    all_specs = act_specs + quiet_specs

    public_items, key_items = [], {}
    for idx, spec in enumerate(all_specs, start=1):
        tid = f"id_{idx:02d}"
        y, _ = actor.render(spec["script"], options=E20_OPTS)
        y = _match_rms(y)
        dur = _save_wav(AUDIO_DIR / f"{tid}.wav", y)
        is_act = spec["subtype"] == "act_eqrms"
        public_items.append(dict(
            id=tid,
            subtype=spec["subtype"],
            category="说话目的盲辨（等响度，同句同重音）" if is_act else "轻声/气声/耳语状态盲辨（等响度）",
            text=spec["text"],
            hint="所有选项已做等响度处理，请仅凭语气、音色和节奏判断它最像哪一种：",
            choices=spec["choices"],
            audio=f"audio/{tid}.wav",
            dur=dur,
        ))
        key_items[tid] = dict(subtype=spec["subtype"], truth=spec["truth"], script=spec["script"])
    return public_items, key_items


def _prepare_mos_items(rng: random.Random):
    candidates = [
        dict(
            label="双人多轮剧本一：悬疑 → 释然 → 大笑 → 耳语（E20，6 轮）",
            tag="drama_suspense",
            src=OUT / "E20_drama_suspense_to_relief.wav",
            desc="重点复听：大笑是否去除了电流麦感、结尾真耳语是否柔和自然",
        ),
        dict(
            label="双人多轮剧本二：压抑 → 爆发 → 强忍哭声 → 安抚 → 纠正 → 问答（E20，7 轮）",
            tag="drama_conflict",
            src=OUT / "E20_drama_conflict_to_reconcile.wav",
            desc="重点复听：转怒是否饱满不尖细、强忍哭声是否顺滑、叹气是否柔和",
        ),
        dict(label="独立副语言：大笑（P12）", tag="event_laugh", src=OUT / "P12" / "大笑.wav", desc="复听：是否像真人发笑、金属/电流感是否消失"),
        dict(label="独立副语言：叹气（P12）", tag="event_sigh", src=OUT / "P12" / "叹气.wav", desc="复听：气声是否柔和、无高频金属嘶声"),
        dict(label="独立副语言：抽泣（P12）", tag="event_sob", src=OUT / "P12" / "抽泣.wav", desc="复听：能否清晰辨认出吸气抽泣哭声"),
        dict(label="独立副语言：呜咽（P12）", tag="event_whimper", src=OUT / "P12" / "呜咽.wav", desc="复听：连续抽咽起伏与音色自然度"),
    ]
    dramas, events = candidates[:2], candidates[2:]
    rng.shuffle(events)
    public_items, key_items = [], {}
    for idx, item in enumerate(dramas + events, start=1):
        tid = f"mos_{idx:02d}"
        y = _load_wav(item["src"])
        target = 10.0 ** (-21.0 / 20.0) if item["tag"].startswith("event_") else 10.0 ** (-20.0 / 20.0)
        dur = _save_wav(AUDIO_DIR / f"{tid}.wav", _match_rms(y, target_rms=target))
        public_items.append(dict(id=tid, label=item["label"], desc=item["desc"], audio=f"audio/{tid}.wav", dur=dur))
        key_items[tid] = dict(tag=item["tag"], label=item["label"], src=item["src"].name)
    return public_items, key_items


def main(seed: int = 2026121320):
    if BLIND_DIR.exists():
        shutil.rmtree(BLIND_DIR)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    actor = Actor()
    old = Baseline(*load_base())

    ab_pub, ab_key = _render_pair_ab(actor, old, rng)
    id_pub, id_key = _render_identifications(actor, rng)
    mos_pub, mos_key = _prepare_mos_items(rng)

    public_payload = dict(ab=ab_pub, id=id_pub, mos=mos_pub)
    key_payload = dict(seed=seed, candidate="E20", ab=ab_key, id=id_key, mos=mos_key)

    sealed = base64.b64encode(json.dumps(key_payload, ensure_ascii=False).encode("utf-8")).decode("ascii")
    html = (
        HTML_TEMPLATE
        .replace("PyBot-Expressive E19 盲听评测台", "PyBot-Expressive E20 复测盲听台")
        .replace("PyBot-Expressive · E19 双盲听感评测台", "PyBot-Expressive · E20 双盲复测评测台（含 E20 vs E19 / E0 / 消融）")
        .replace("pybot_expressive_blind_e19_v1", "pybot_expressive_blind_e20_v1")
        .replace("pybot_expressive_E19_blind_results.json", "pybot_expressive_E20_blind_results.json")
        .replace('"E19"', '"E20"')
        .replace("E19 胜原 Stage 8", "E20 胜原 Stage 8")
        .replace("E19 胜消融对照", "E20 胜 E19/消融对照")
        .replace("E19 侧", "E20 侧")
        .replace('x.group === "E19_vs_E0"', 'x.group === "E20_vs_E0"')
        .replace('x.group === "E19_vs_Ablation"', 'x.group !== "E20_vs_E0"')
        .replace("继续迭代 E20", "继续迭代 E21")
        .replace("__PUBLIC_JSON__", json.dumps(public_payload, ensure_ascii=False))
        .replace("__SEALED_KEY__", sealed)
    )

    (BLIND_DIR / "index.html").write_text(html, encoding="utf-8")
    (BLIND_DIR / "key_reference.json").write_text(
        json.dumps(key_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Built E20 blind page: {BLIND_DIR / 'index.html'} | WAVs={len(list(AUDIO_DIR.glob('*.wav')))}")


if __name__ == "__main__":
    main()
