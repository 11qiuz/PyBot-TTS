"""Build the E25 milestone blind-listening package (E25 vs E19, E0 Stage 8, and Ablation).

Outputs under exp_20_pybot_larynx/samples/expressive_research/blind_listen_e25/:
  - index.html         (zero-fetch file:// compatible, zero label leakage)
  - audio/*.wav        (opaque filenames, 0.00 dB equal active-RMS matched)
  - key_reference.json (offline key)
"""
from __future__ import annotations

import base64
from dataclasses import replace
import json
import random
import shutil

from exp_20_pybot_larynx.expressive.acting import Actor, Conversation, Turn
from . import OUT
from .baseline import Baseline, load_base
from .identity import cast
from .make_blind_page import (
    ABLATION_OPTS,
    E19_OPTS as E25_OPTS,
    HTML_TEMPLATE,
    _load_wav,
    _match_rms,
    _save_wav,
)

BLIND_DIR = OUT / "blind_listen_e25"
AUDIO_DIR = BLIND_DIR / "audio"


def _render_qa(actor: Actor, q: str, a: str):
    conv = Conversation({"甲": actor, "乙": actor}, options=E25_OPTS)
    t1 = conv.plan_turn(Turn("甲", q))
    y, _ = conv.render_turn(Turn("乙", a, gap_ms=0.0), t1.state)
    return y


def _render_pair_ab(actor: Actor, old: Baseline, rng: random.Random):
    specs = [
        # --- E25 vs E0 (Stage 8) on Round-1 scenarios ---
        dict(
            group="E25_vs_E0",
            prompt="愤怒质问（Round-1 -2 败项复测）",
            text="你到底有没有认真听我刚才说的话？",
            note="比较愤怒力度、音色饱满度与自然度",
            render_cur=lambda: actor.render("你到底有没有认真听我刚才说的话？", mode="angry", options=E25_OPTS)[0],
            render_ref=lambda: old("你到底有没有认真听我刚才说的话？", "angry", seed=109, intensity=0.9)[0],
            ref_label="E0_Stage8",
        ),
        dict(
            group="E25_vs_E0",
            prompt="恐惧紧张（Round-1 -1 败项复测）",
            text="好像有什么东西在外面，千万别出声。",
            note="比较紧张微颤感与真实度",
            render_cur=lambda: actor.render("好像有什么东西在外面，千万别出声。", mode="fearful", options=E25_OPTS)[0],
            render_ref=lambda: old("好像有什么东西在外面，千万别出声。", "fearful", seed=109, intensity=0.9)[0],
            ref_label="E0_Stage8",
        ),
        dict(
            group="E25_vs_E0",
            prompt="真实耳语（Round-1「电流麦」复测）",
            text="嘘，别吵醒它，我们慢慢退出去。",
            note="重点听「嘘」之后说话是否丝滑柔和像真耳语",
            render_cur=lambda: actor.render("嘘，别吵醒它，我们慢慢退出去。", mode="whisper", options=E25_OPTS)[0],
            render_ref=lambda: old("嘘，别吵醒它，我们慢慢退出去。", "whisper", seed=109, intensity=0.9)[0],
            ref_label="E0_Stage8",
        ),
        dict(
            group="E25_vs_E0",
            prompt="笑声衔接说话（Round-1「电流麦笑」复测）",
            text="[大笑]真的假的？我还以为有人来了呢。",
            note="比较笑声自然度与笑后接词衔接",
            render_cur=lambda: actor.render("[大笑]真的假的？我还以为有人来了呢。", options=E25_OPTS)[0],
            render_ref=lambda: old("[大笑]真的假的？我还以为有人来了呢。", "auto", seed=109, intensity=0.9)[0],
            ref_label="E0_Stage8",
        ),
        # --- E25 vs Ablation / Neutral ---
        dict(
            group="E25_vs_Ablation",
            prompt="无标签长叙事（E25 口语语流 vs 传统均匀朗读）",
            text="也许我们都该早点回到家乡，那里有我们的根。那天晚上下着小雨，我一个人在车站等了很久。",
            note="比较是否脱离逐字播音员朗读感、更有真人讲故事节奏",
            render_cur=lambda: actor.render("也许我们都该早点回到家乡，那里有我们的根。那天晚上下着小雨，我一个人在车站等了很久。", mode="auto", options=E25_OPTS)[0],
            render_ref=lambda: actor.render("也许我们都该早点回到家乡，那里有我们的根。那天晚上下着小雨，我一个人在车站等了很久。", mode="neutral", options=E25_OPTS)[0],
            ref_label="Neutral_NoFlow",
        ),
        dict(
            group="E25_vs_Ablation",
            prompt="强忍哭声与哽咽（Round-1 -1 败项复测）",
            text="[强忍哭声]我没事，真的没事。",
            note="比较哭腔哽咽是否顺滑自然、无字中丢声卡顿",
            render_cur=lambda: actor.render("[强忍哭声]我没事，真的没事。", options=E25_OPTS)[0],
            render_ref=lambda: actor.render("[强忍哭声]我没事，真的没事。", options=ABLATION_OPTS)[0],
            ref_label="Ablation_v2_off",
        ),
        dict(
            group="E25_vs_Ablation",
            prompt="问答整词语义焦点（上文问：「她今天在哪里买的水果？」）",
            text="她今天在市场买的水果。",
            note="比较哪一条能清晰自然地突出回答词「市场」",
            render_cur=lambda: _render_qa(actor, "她今天在哪里买的水果？", "她今天在市场买的水果。"),
            render_ref=lambda: actor.render("她今天在市场买的水果。", mode="neutral", options=E25_OPTS)[0],
            ref_label="No_QA_Context",
        ),
        # --- Direct E25 vs archived Round-1 E19 WAVs ---
        dict(
            group="E25_vs_E19",
            prompt="独立副语言盲比：大笑（E19 vs E25）",
            text="[大笑]",
            note="比较哪一条更像真人发笑、无电流麦感",
            render_cur=lambda: actor.render("[大笑]", options=E25_OPTS)[0],
            render_ref=lambda: _load_wav(OUT / "P11b" / "大笑.wav"),
            ref_label="E19_P11b",
        ),
        dict(
            group="E25_vs_E19",
            prompt="独立副语言盲比：叹气（E19 vs E25）",
            text="[叹气]",
            note="比较哪一条呼气更丝滑自然、无金属吹麦嘶声",
            render_cur=lambda: actor.render("[叹气]", options=E25_OPTS)[0],
            render_ref=lambda: _load_wav(OUT / "P11b" / "叹气.wav"),
            ref_label="E19_P11b",
        ),
        dict(
            group="E25_vs_E19",
            prompt="独立副语言盲比：抽泣（E19 vs E25）",
            text="[抽泣]",
            note="比较哪一条能立刻听出是真人吸气抽泣哭声",
            render_cur=lambda: actor.render("[抽泣]", options=E25_OPTS)[0],
            render_ref=lambda: _load_wav(OUT / "P11b" / "抽泣.wav"),
            ref_label="E19_P11b",
        ),
    ]

    order = list(range(len(specs)))
    rng.shuffle(order)
    public_items, key_items = [], {}
    for idx, spec_idx in enumerate(order, start=1):
        spec = specs[spec_idx]
        tid = f"ab_{idx:02d}"
        y_cur = _match_rms(spec["render_cur"]())
        y_ref = _match_rms(spec["render_ref"]())
        cur_on_a = bool(rng.randint(0, 1))
        if cur_on_a:
            y_a, y_b, arm_a, arm_b = y_cur, y_ref, "E25", spec["ref_label"]
        else:
            y_a, y_b, arm_a, arm_b = y_ref, y_cur, spec["ref_label"], "E25"
        dur_a = _save_wav(AUDIO_DIR / f"{tid}_a.wav", y_a)
        dur_b = _save_wav(AUDIO_DIR / f"{tid}_b.wav", y_b)
        public_items.append(dict(
            id=tid, prompt=spec["prompt"], text=spec["text"], note=spec["note"],
            audio_a=f"audio/{tid}_a.wav", audio_b=f"audio/{tid}_b.wav",
            dur_a=dur_a, dur_b=dur_b,
        ))
        key_items[tid] = dict(
            group=spec["group"], prompt=spec["prompt"],
            arm_a=arm_a, arm_b=arm_b, e19_side="A" if cur_on_a else "B",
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
    public_items, key_items = [], {}
    for idx, spec in enumerate(act_specs + quiet_specs, start=1):
        tid = f"id_{idx:02d}"
        y, _ = actor.render(spec["script"], options=E25_OPTS)
        dur = _save_wav(AUDIO_DIR / f"{tid}.wav", _match_rms(y))
        is_act = spec["subtype"] == "act_eqrms"
        public_items.append(dict(
            id=tid, subtype=spec["subtype"],
            category="说话目的盲辨（等响度，同句同重音）" if is_act else "轻声/气声/耳语状态盲辨（等响度）",
            text=spec["text"], hint="所有选项已做等响度处理，请仅凭语气、音色和节奏判断：",
            choices=spec["choices"], audio=f"audio/{tid}.wav", dur=dur,
        ))
        key_items[tid] = dict(subtype=spec["subtype"], truth=spec["truth"], script=spec["script"])
    return public_items, key_items


def _prepare_mos_items(fem: Actor, male: Actor):
    story_opts = replace(E25_OPTS, auto_breath=True)
    candidates = [
        dict(
            label="双人多轮剧本一：悬疑 → 释然 → 轻笑 → 大笑 → 耳语（6 轮，女声甲 + 男声乙）",
            tag="drama_suspense",
            desc="重点复听：大笑自然度、耳语丝滑度、男声轻笑与双角色衔接",
            render=lambda: _load_wav(OUT / "E25_drama_suspense_to_relief.wav"),
        ),
        dict(
            label="双人多轮剧本二：压抑 → 爆发 → 强忍哭声 → 叹气 → 委屈 → 安抚 → 纠正 → 问答（7 轮）",
            tag="drama_conflict",
            desc="重点复听：愤怒、强忍哭声、丝滑叹气、自然委屈、安抚与问答焦点",
            render=lambda: _load_wav(OUT / "E25_drama_conflict_to_reconcile.wav"),
        ),
        dict(
            label="情绪感叹词连演：思考「嗯」→ 嫌弃冷哼「哼」→ 开心「哎呀」（女声）",
            tag="acting_interjections",
            desc="听感：冷哼干脆度与双字「哎呀」自然起伏弧度",
            render=lambda: fem.render("[思考]嗯……让我想想。[停顿 220ms][嫌弃]哼，我才不信呢！[停顿 220ms][开心]哎呀，原来是你啊！", options=E25_OPTS)[0],
        ),
        dict(
            label="委屈挽留 → 哽咽过渡（女声）",
            tag="acting_plead_cry",
            desc="听感：「求求你别走」真实委屈度与衔接哽咽的脆弱感",
            render=lambda: fem.render("[挽留，委屈]求求你别走，[哽咽]再陪我一会儿好不好？", options=E25_OPTS)[0],
        ),
        dict(
            label="轻笑 + 叹气衔接表演（女声）",
            tag="acting_chuckle_sigh",
            desc="听感：轻盈「呵-呵」轻笑与天鹅绒柔化叹气衔接",
            render=lambda: fem.render("[轻笑]真是拿你没办法。[叹气]算了，听你的吧。", options=E25_OPTS)[0],
        ),
        dict(
            label="喘气疲惫 + 倒吸气震惊（女声）",
            tag="acting_pant_gasp",
            desc="听感：无吹麦风声的喘气/倒吸气与真实疲惫感",
            render=lambda: fem.render("[喘气]等、等一下……[疲惫]让我先喘口气。[停顿 260ms][倒吸气][惊讶]天哪，你怎么受伤了？！", options=E25_OPTS)[0],
        ),
        dict(
            label="男声三阶力度与剧烈情绪：耳语 → 轻声 → 喊叫 + 怒转恐慌（男声）",
            tag="acting_male_range",
            desc="听感：男声耳语质感、不尖刺的喊叫与无晃动恐慌感",
            render=lambda: male.render("[耳语]先别出声，[轻声]慢慢往后退，[喊叫]快跑！[停顿 320ms][愤怒]你到底有没有听我说话？！[停顿 240ms][恐慌]不对，外面好像有人来了！", options=E25_OPTS)[0],
        ),
        dict(
            label="自然自动换气长独白（auto_breath=True，女声）",
            tag="story_autobreathed",
            desc="听感：无标签口语讲故事语流与细腻棚录级自动换气",
            render=lambda: fem.render(
                "那天晚上下着小雨，我一个人在车站等了很久，心里其实有点不安，但又不想打电话打扰你。"
                "后来雨慢慢停了，风吹在脸上凉凉的，我才突然觉得，原来有些事也没那么可怕。",
                mode="auto", options=story_opts,
            )[0],
        ),
    ]
    public_items, key_items = [], {}
    for idx, item in enumerate(candidates, start=1):
        tid = f"mos_{idx:02d}"
        y = item["render"]()
        target = 10.0 ** (-20.0 / 20.0)
        dur = _save_wav(AUDIO_DIR / f"{tid}.wav", _match_rms(y, target_rms=target))
        public_items.append(dict(id=tid, label=item["label"], desc=item["desc"], audio=f"audio/{tid}.wav", dur=dur))
        key_items[tid] = dict(tag=item["tag"], label=item["label"])
    return public_items, key_items


def main(seed: int = 2026121325):
    if BLIND_DIR.exists():
        shutil.rmtree(BLIND_DIR)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    fem, male = cast()
    old = Baseline(*load_base())

    ab_pub, ab_key = _render_pair_ab(fem, old, rng)
    id_pub, id_key = _render_identifications(fem, rng)
    mos_pub, mos_key = _prepare_mos_items(fem, male)

    public_payload = dict(ab=ab_pub, id=id_pub, mos=mos_pub)
    key_payload = dict(seed=seed, candidate="E25", ab=ab_key, id=id_key, mos=mos_key)
    sealed = base64.b64encode(json.dumps(key_payload, ensure_ascii=False).encode("utf-8")).decode("ascii")
    html = (
        HTML_TEMPLATE
        .replace("PyBot-Expressive E19 盲听评测台", "PyBot-Expressive E25 跨代双盲评测台")
        .replace("PyBot-Expressive · E19 双盲听感评测台", "PyBot-Expressive · E25 跨代里程碑双盲评测台（E25 vs E19 / E0 / 消融）")
        .replace("pybot_expressive_blind_e19_v1", "pybot_expressive_blind_e25_v1")
        .replace("pybot_expressive_E19_blind_results.json", "pybot_expressive_E25_blind_results.json")
        .replace('"E19"', '"E25"')
        .replace("E19 胜原 Stage 8", "E25 胜原 Stage 8")
        .replace("E19 胜消融对照", "E25 胜 E19/消融对照")
        .replace("E19 侧", "E25 侧")
        .replace('x.group === "E19_vs_E0"', 'x.group === "E25_vs_E0"')
        .replace('x.group === "E19_vs_Ablation"', 'x.group !== "E25_vs_E0"')
        .replace("继续迭代 E20", "继续迭代 E26")
        .replace("__PUBLIC_JSON__", json.dumps(public_payload, ensure_ascii=False))
        .replace("__SEALED_KEY__", sealed)
    )
    (BLIND_DIR / "index.html").write_text(html, encoding="utf-8")
    (BLIND_DIR / "key_reference.json").write_text(
        json.dumps(key_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Built E25 blind page: {BLIND_DIR / 'index.html'} | WAVs={len(list(AUDIO_DIR.glob('*.wav')))}")


if __name__ == "__main__":
    main()
