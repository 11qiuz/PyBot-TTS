"""Build a self-contained, zero-leakage blind-listening HTML package for E19.

Outputs under exp_20_pybot_larynx/samples/expressive_research/blind_listen/:
  - index.html      (works directly via file:// or local http.server, zero fetch/CORS)
  - audio/*.wav     (opaque filenames, RMS-matched per pair / identification set)
  - key_reference.json (offline key for reproducible analysis)

All synthesis stays CPU-only, zero-NN, and avoids reserved CHECK/HELDOUT splits.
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
from exp_20_pybot_larynx.expressive.acting import Actor, Conversation, Options, Turn
from . import OUT
from .baseline import ANCHOR, Baseline, load_base

BLIND_DIR = OUT / "blind_listen"
AUDIO_DIR = BLIND_DIR / "audio"

E19_OPTS = Options(
    intensity=0.9, stability=0.55, auto_breath=False, seed=109,
    spectral=True, source=True, renderer="flow", calibration=True,
    joint=True, rhythm=True, inflection="context", coordination=True,
    landmarks=True, articulation="full", projection=True, actions=True,
    headroom_db=7.0,
)

ABLATION_OPTS = Options(
    intensity=0.9, stability=0.55, auto_breath=False, seed=109,
    spectral=True, source=False, renderer="v2", calibration=False,
    joint=False, rhythm=False, inflection="off", coordination=False,
    landmarks=True, articulation="off", projection=False, actions=False,
    headroom_db=7.0,
)

# Subtle silence-trimmed active RMS normalization so neither arm wins by loudness.
TARGET_RMS = 10.0 ** (-20.0 / 20.0)


def _active_rms(y: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    if len(y) == 0:
        return 1e-6
    win = max(1, int(0.02 * SR))
    n = len(y) // win
    if n < 2:
        return float(np.sqrt(np.mean(y * y)) + 1e-8)
    blocks = y[: n * win].reshape(n, win)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1))
    peak = float(np.max(rms))
    active = rms[rms > peak * 0.12]
    if len(active) == 0:
        return float(np.sqrt(np.mean(y * y)) + 1e-8)
    return float(np.sqrt(np.mean(active * active)) + 1e-8)


def _match_rms(y: np.ndarray, target_rms: float = TARGET_RMS) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    cur = _active_rms(y)
    scale = target_rms / max(cur, 1e-6)
    out = y * scale
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 0.92:
        out = out * (0.92 / peak)
    return out


def _save_wav(path: Path, y: np.ndarray) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    y = np.clip(np.asarray(y, dtype=np.float64), -0.999, 0.999)
    wavfile.write(str(path), SR, np.rint(y * 32767.0).astype("<i2"))
    return round(len(y) / SR, 2)


def _load_wav(path: Path) -> np.ndarray:
    sr, data = wavfile.read(str(path))
    if sr != SR:
        raise ValueError(f"Expected {SR} Hz, got {sr} Hz for {path}")
    if data.dtype == np.int16:
        return data.astype(np.float64) / 32768.0
    return data.astype(np.float64)


def _render_pair_ab(actor: Actor, old: Baseline, rng: random.Random):
    specs = [
        # --- E19 vs E0 (Stage 8 baseline) ---
        dict(
            group="E19_vs_E0",
            prompt="温柔情绪朗读",
            text=ANCHOR,
            note="比较哪一条听起来更柔和自然、少机械感、更像真人在说话",
            render_e19=lambda: actor.render(ANCHOR, mode="gentle", options=E19_OPTS)[0],
            render_ref=lambda: old(ANCHOR, "gentle", seed=109, intensity=0.9)[0],
            ref_label="E0_Stage8",
        ),
        dict(
            group="E19_vs_E0",
            prompt="愤怒质问",
            text="你到底有没有认真听我刚才说的话？",
            note="比较愤怒力度、真实发声张力与字调清晰度",
            render_e19=lambda: actor.render("你到底有没有认真听我刚才说的话？", mode="angry", options=E19_OPTS)[0],
            render_ref=lambda: old("你到底有没有认真听我刚才说的话？", "angry", seed=109, intensity=0.9)[0],
            ref_label="E0_Stage8",
        ),
        dict(
            group="E19_vs_E0",
            prompt="恐惧紧张",
            text="好像有什么东西在外面，千万别出声。",
            note="比较紧张颤抖感与自然度（不要僵硬抖动）",
            render_e19=lambda: actor.render("好像有什么东西在外面，千万别出声。", mode="fearful", options=E19_OPTS)[0],
            render_ref=lambda: old("好像有什么东西在外面，千万别出声。", "fearful", seed=109, intensity=0.9)[0],
            ref_label="E0_Stage8",
        ),
        dict(
            group="E19_vs_E0",
            prompt="真实耳语",
            text="嘘，别吵醒它，我们慢慢退出去。",
            note="比较是否像真正压低声带的无声耳语，而非变调发闷",
            render_e19=lambda: actor.render("嘘，别吵醒它，我们慢慢退出去。", mode="whisper", options=E19_OPTS)[0],
            render_ref=lambda: old("嘘，别吵醒它，我们慢慢退出去。", "whisper", seed=109, intensity=0.9)[0],
            ref_label="E0_Stage8",
        ),
        dict(
            group="E19_vs_E0",
            prompt="笑声衔接说话",
            text="[大笑]真的假的？我还以为有人来了呢。",
            note="比较笑声本身以及笑声过渡到人声是否自然",
            render_e19=lambda: actor.render("[大笑]真的假的？我还以为有人来了呢。", options=E19_OPTS)[0],
            render_ref=lambda: old("[大笑]真的假的？我还以为有人来了呢。", "auto", seed=109, intensity=0.9)[0],
            ref_label="E0_Stage8",
        ),
        # --- E19 (flow+context+full) vs Ablation (v2+off+no-action) ---
        dict(
            group="E19_vs_Ablation",
            prompt="中性自然句 · 声源质感与呼吸韵律",
            text="风吹过河边的柳树，远处传来一阵清脆的铃声。",
            note="重点听高频毛刺/金属感、音色润度与句内自然起伏",
            render_e19=lambda: actor.render("风吹过河边的柳树，远处传来一阵清脆的铃声。", mode="neutral", options=E19_OPTS)[0],
            render_ref=lambda: actor.render("风吹过河边的柳树，远处传来一阵清脆的铃声。", mode="neutral", options=ABLATION_OPTS)[0],
            ref_label="Ablation_v2_off",
        ),
        dict(
            group="E19_vs_Ablation",
            prompt="句内连续情绪转折（压抑 → 愤怒）",
            text="[压抑]你别再说了，[逐渐转为愤怒]我真的受够了！",
            note="比较情绪从忍耐到爆发的过渡是否连贯、没有生硬切段感",
            render_e19=lambda: actor.render("[压抑]你别再说了，[逐渐转为愤怒]我真的受够了！", options=E19_OPTS)[0],
            render_ref=lambda: actor.render("[压抑]你别再说了，[逐渐转为愤怒]我真的受够了！", options=ABLATION_OPTS)[0],
            ref_label="Ablation_v2_off",
        ),
        dict(
            group="E19_vs_Ablation",
            prompt="强忍哭声与哽咽断声",
            text="[强忍哭声]我没事，真的没事。",
            note="比较哽咽/哭腔是否自然连贯、不生硬断崖",
            render_e19=lambda: actor.render("[强忍哭声]我没事，真的没事。", options=E19_OPTS)[0],
            render_ref=lambda: actor.render("[强忍哭声]我没事，真的没事。", options=ABLATION_OPTS)[0],
            ref_label="Ablation_v2_off",
        ),
        dict(
            group="E19_vs_Ablation",
            prompt="说话目的控制：命令",
            text="[中性，命令]你把那扇门关上。",
            note="比较哪一条更有果断下令的胸声压迫与收尾利落感",
            render_e19=lambda: actor.render("[中性，命令]你把那扇门关上。", options=E19_OPTS)[0],
            render_ref=lambda: actor.render("[中性，命令]你把那扇门关上。", options=replace(E19_OPTS, actions=False))[0],
            ref_label="Ablation_no_action",
        ),
        dict(
            group="E19_vs_Ablation",
            prompt="问答语义焦点（上文问：「她今天在哪里买的水果？」）",
            text="她今天在市场买的水果。",
            note="比较哪一条更能自然突出回答的新信息「市场」，而非平淡逐字念",
            render_e19=lambda: _render_qa_reply(actor, "她今天在哪里买的水果？", "她今天在市场买的水果。", E19_OPTS),
            render_ref=lambda: actor.render("她今天在市场买的水果。", mode="neutral", options=E19_OPTS)[0],
            ref_label="No_QA_Context",
        ),
    ]

    # Shuffle presentation order so groups aren't clustered
    order = list(range(len(specs)))
    rng.shuffle(order)

    public_items = []
    key_items = {}
    for idx, spec_idx in enumerate(order, start=1):
        spec = specs[spec_idx]
        tid = f"ab_{idx:02d}"
        y_e19 = _match_rms(spec["render_e19"]())
        y_ref = _match_rms(spec["render_ref"]())
        e19_on_a = bool(rng.randint(0, 1))
        if e19_on_a:
            y_a, y_b = y_e19, y_ref
            arm_a, arm_b = "E19", spec["ref_label"]
        else:
            y_a, y_b = y_ref, y_e19
            arm_a, arm_b = spec["ref_label"], "E19"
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
            e19_side="A" if e19_on_a else "B",
        )
    return public_items, key_items


def _render_qa_reply(actor: Actor, question: str, answer: str, opts: Options) -> np.ndarray:
    conv = Conversation({"甲": actor, "乙": actor}, options=opts)
    t1 = conv.plan_turn(Turn("甲", question))
    y, _ = conv.render_turn(Turn("乙", answer, gap_ms=0.0), t1.state)
    return y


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

    public_items = []
    key_items = {}
    for idx, spec in enumerate(all_specs, start=1):
        tid = f"id_{idx:02d}"
        y, _ = actor.render(spec["script"], options=E19_OPTS)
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
        key_items[tid] = dict(
            subtype=spec["subtype"],
            truth=spec["truth"],
            script=spec["script"],
        )
    return public_items, key_items


def _prepare_mos_items(actor: Actor, rng: random.Random):
    # Reuse E19 multi-turn dramas and P11b paralinguistic WAVs (with RMS safety)
    candidates = [
        dict(
            label="双人多轮剧本一：悬疑 → 释然 → 大笑 → 耳语（6 轮，女声甲 + 男声乙）",
            tag="drama_suspense",
            src=OUT / "E19_drama_suspense_to_relief.wav",
            desc="关注：紧张小声、松口气轻笑衔接、大笑自然度、最后真耳语与双角色音色稳定",
        ),
        dict(
            label="双人多轮剧本二：压抑 → 爆发 → 强忍哭声 → 安抚 → 纠正 → 问答（7 轮）",
            tag="drama_conflict",
            src=OUT / "E19_drama_conflict_to_reconcile.wav",
            desc="关注：句内连续转怒、哭腔哽咽、叹气转温柔、对比重音与自我纠正",
        ),
        dict(
            label="独立副语言：大笑",
            tag="event_laugh",
            src=OUT / "P11b" / "大笑.wav",
            desc="关注：笑声脉冲节奏、笑腔共振与是否像真人发笑而非机械重复",
        ),
        dict(
            label="独立副语言：叹气",
            tag="event_sigh",
            src=OUT / "P11b" / "叹气.wav",
            desc="关注：起声带气感、音高下行与呼气收尾自然度",
        ),
        dict(
            label="独立副语言：抽泣",
            tag="event_sob",
            src=OUT / "P11b" / "抽泣.wav",
            desc="关注：吸气哽住感、哭腔音高下滑与喉部发紧质感",
        ),
        dict(
            label="独立副语言：呜咽",
            tag="event_whimper",
            src=OUT / "P11b" / "呜咽.wav",
            desc="关注：连续抽咽起伏、颤抖自然度与低闷程度是否合适",
        ),
    ]
    # Keep dramas first (natural warmup), shuffle paralinguistics order
    dramas = candidates[:2]
    events = candidates[2:]
    rng.shuffle(events)
    ordered = dramas + events

    public_items = []
    key_items = {}
    for idx, item in enumerate(ordered, start=1):
        tid = f"mos_{idx:02d}"
        y = _load_wav(item["src"])
        # Preserve natural dynamic range for long dramas; normalize short events lightly
        if item["tag"].startswith("event_"):
            y = _match_rms(y, target_rms=10.0 ** (-21.0 / 20.0))
        else:
            y = _match_rms(y, target_rms=10.0 ** (-20.0 / 20.0))
        dur = _save_wav(AUDIO_DIR / f"{tid}.wav", y)
        public_items.append(dict(
            id=tid,
            label=item["label"],
            desc=item["desc"],
            audio=f"audio/{tid}.wav",
            dur=dur,
        ))
        key_items[tid] = dict(tag=item["tag"], label=item["label"], src=item["src"].name)
    return public_items, key_items


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>PyBot-Expressive E19 盲听评测台</title>
<style>
  :root {
    --bg: #0f1117;
    --panel: #171a23;
    --panel2: #1e2330;
    --border: #2a3040;
    --text: #e8ecf4;
    --muted: #94a0b8;
    --accent: #6aa6ff;
    --accent-soft: rgba(106, 166, 255, 0.16);
    --good: #4ade80;
    --warn: #fbbf24;
    --bad: #f87171;
    --radius: 14px;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    line-height: 1.55;
  }
  .wrap { max-width: 980px; margin: 0 auto; padding: 28px 20px 96px; }
  header {
    background: linear-gradient(135deg, #182034 0%, #141824 100%);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 24px 28px;
    margin-bottom: 24px;
  }
  h1 { margin: 0 0 8px; font-size: 24px; letter-spacing: 0.3px; }
  .subtitle { color: var(--muted); font-size: 14px; margin: 0 0 14px; }
  .pill-row { display: flex; flex-wrap: wrap; gap: 8px; }
  .pill {
    font-size: 12px; color: #c7d6f5; background: rgba(106,166,255,0.12);
    border: 1px solid rgba(106,166,255,0.28); padding: 4px 10px; border-radius: 999px;
  }
  .sticky-bar {
    position: sticky; top: 0; z-index: 20;
    background: rgba(15, 17, 23, 0.92); backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
    padding: 10px 0; margin: 0 -20px 22px; padding-left: 20px; padding-right: 20px;
    display: flex; align-items: center; justify-content: space-between; gap: 14px; flex-wrap: wrap;
  }
  .tabs { display: flex; gap: 8px; flex-wrap: wrap; }
  .tab {
    background: var(--panel); color: var(--muted); border: 1px solid var(--border);
    padding: 7px 14px; border-radius: 10px; cursor: pointer; font-size: 13px; font-weight: 600;
    transition: all .15s;
  }
  .tab.active, .tab:hover { color: var(--text); border-color: var(--accent); background: var(--accent-soft); }
  .progress-wrap { display: flex; align-items: center; gap: 10px; font-size: 13px; color: var(--muted); }
  .bar-bg { width: 140px; height: 8px; background: var(--panel2); border-radius: 99px; overflow: hidden; }
  .bar-fill { height: 100%; background: var(--accent); width: 0%; transition: width .25s; }
  section { margin-bottom: 34px; }
  .sec-head {
    display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap;
    margin-bottom: 14px; padding-bottom: 8px; border-bottom: 1px solid var(--border);
  }
  .sec-head h2 { margin: 0; font-size: 18px; }
  .sec-head span { color: var(--muted); font-size: 13px; }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 18px 20px; margin-bottom: 14px; transition: border-color .15s;
  }
  .card.done { border-color: rgba(74, 222, 128, 0.42); }
  .card-top { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 8px; flex-wrap: wrap; }
  .badge { font-size: 12px; font-weight: 700; color: var(--accent); background: var(--accent-soft); padding: 3px 9px; border-radius: 6px; }
  .status-dot { font-size: 12px; color: var(--muted); }
  .card.done .status-dot { color: var(--good); }
  .text-line { font-size: 16px; font-weight: 600; margin: 6px 0 4px; color: #f4f7fc; }
  .note { font-size: 13px; color: var(--muted); margin: 0 0 14px; }
  .ab-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 14px; }
  @media (max-width: 680px) { .ab-grid { grid-template-columns: 1fr; } }
  .player-box {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px; display: flex; flex-direction: column; gap: 8px;
  }
  .player-label { display: flex; justify-content: space-between; font-size: 13px; font-weight: 600; color: #cfd8ea; }
  audio { width: 100%; height: 36px; outline: none; }
  .choice-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }
  .opt-btn {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    padding: 8px 13px; border-radius: 9px; cursor: pointer; font-size: 13px; transition: all .15s;
  }
  .opt-btn:hover { border-color: var(--accent); }
  .opt-btn.selected { background: var(--accent); color: #0b1020; border-color: var(--accent); font-weight: 700; }
  .chip-row { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
  .chip {
    background: transparent; color: var(--muted); border: 1px dashed var(--border);
    padding: 4px 10px; border-radius: 999px; cursor: pointer; font-size: 12px; transition: all .15s;
  }
  .chip.selected { color: #fde68a; border-style: solid; border-color: var(--warn); background: rgba(251, 191, 36, 0.12); }
  .chip.good-chip.selected { color: #86efac; border-color: var(--good); background: rgba(74, 222, 128, 0.12); }
  textarea, input[type="text"] {
    width: 100%; margin-top: 10px; background: #12151e; color: var(--text);
    border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 13px;
    font-family: inherit; resize: vertical;
  }
  .actions-bar {
    display: flex; flex-wrap: wrap; gap: 12px; align-items: center;
    background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 20px; margin-top: 26px;
  }
  .btn-primary {
    background: var(--accent); color: #091020; border: none; padding: 11px 20px;
    border-radius: 10px; font-size: 14px; font-weight: 700; cursor: pointer;
  }
  .btn-secondary {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    padding: 10px 16px; border-radius: 10px; font-size: 13px; font-weight: 600; cursor: pointer;
  }
  .btn-danger {
    background: transparent; color: var(--bad); border: 1px solid rgba(248, 113, 113, 0.35);
    padding: 10px 14px; border-radius: 10px; font-size: 13px; cursor: pointer; margin-left: auto;
  }
  #results-panel {
    display: none; margin-top: 24px; background: #131926;
    border: 1px solid rgba(106,166,255,0.45); border-radius: var(--radius); padding: 22px;
  }
  .stat-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin: 14px 0 18px; }
  .stat-box { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
  .stat-val { font-size: 24px; font-weight: 800; color: var(--accent); }
  .stat-lbl { font-size: 12px; color: var(--muted); margin-top: 2px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 12px; }
  th, td { border-bottom: 1px solid var(--border); padding: 8px 6px; text-align: left; }
  th { color: var(--muted); font-weight: 600; }
  .ok { color: var(--good); font-weight: 700; }
  .miss { color: var(--bad); font-weight: 700; }
  .tie { color: var(--warn); font-weight: 700; }
  pre {
    background: #0b0d13; border: 1px solid var(--border); border-radius: 10px;
    padding: 12px; overflow: auto; max-height: 280px; font-size: 12px; color: #cbd5e1;
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>PyBot-Expressive · E19 双盲听感评测台</h1>
    <p class="subtitle">零神经网络非端到端情绪语音合成盲听包（24 kHz 单声道 · 全部对照已等 RMS 响度对齐 · 文件名与左右位置已盲化）</p>
    <div class="pill-row">
      <span class="pill">模块一：A/B 双盲偏好（10 题）</span>
      <span class="pill">模块二：等响度意图与发声态盲辨（8 题）</span>
      <span class="pill">模块三：长剧本与副语言 MOS 盲评（6 题）</span>
      <span class="pill">本地自动保存 · 评分后再揭晓答案</span>
    </div>
  </header>

  <div class="sticky-bar">
    <div class="tabs">
      <button class="tab active" onclick="scrollToSec('sec-ab', this)">一、A/B 偏好 (10)</button>
      <button class="tab" onclick="scrollToSec('sec-id', this)">二、等响度盲辨 (8)</button>
      <button class="tab" onclick="scrollToSec('sec-mos', this)">三、长剧/副语言 (6)</button>
      <button class="tab" onclick="scrollToSec('sec-finish', this)">揭晓与导出</button>
    </div>
    <div class="progress-wrap">
      <span id="prog-text">已完成 0 / 24</span>
      <div class="bar-bg"><div class="bar-fill" id="prog-bar"></div></div>
    </div>
  </div>

  <section id="sec-ab">
    <div class="sec-head">
      <h2>一、双盲 A/B 偏好对比（10 题）</h2>
      <span>每组 A / B 已做等 RMS 响度对齐且随机分配左右，建议戴耳机轮流听完再选</span>
    </div>
    <div id="ab-list"></div>
  </section>

  <section id="sec-id">
    <div class="sec-head">
      <h2>二、等响度说话目的与发声状态盲辨（8 题）</h2>
      <span>不显示任何情绪/动作标签，检验人耳能否凭纯声学表现准确听出意图与发声状态</span>
    </div>
    <div id="id-list"></div>
  </section>

  <section id="sec-mos">
    <div class="sec-head">
      <h2>三、双人多轮剧本与副语言自然度盲评（6 题）</h2>
      <span>1 = 明显机器/违和，3 = 可听但有合成痕迹，5 = 接近真人自然表演</span>
    </div>
    <div id="mos-list"></div>
  </section>

  <div class="actions-bar" id="sec-finish">
    <button class="btn-primary" onclick="revealResults()">完成评测并揭晓答案</button>
    <button class="btn-secondary" onclick="copyReport()">复制结果 JSON（贴回对话即可）</button>
    <button class="btn-secondary" onclick="downloadReport()">下载结果 JSON</button>
    <button class="btn-danger" onclick="resetAll()">清空重测</button>
  </div>

  <div id="results-panel">
    <h2 style="margin-top:0;">盲听揭晓汇总</h2>
    <div class="stat-grid" id="stat-grid"></div>
    <div id="detail-tables"></div>
    <h3 style="margin-top:18px;font-size:15px;">可复制反馈 JSON（直接发给研发继续迭代 E20）</h3>
    <pre id="json-out"></pre>
  </div>
</div>

<script id="public-data" type="application/json">__PUBLIC_JSON__</script>
<script id="sealed-key" type="text/plain">__SEALED_KEY__</script>
<script>
const DATA = JSON.parse(document.getElementById("public-data").textContent);
const STORAGE_KEY = "pybot_expressive_blind_e19_v1";
let state = loadState();

const AB_OPTS = [
  { v: -2, lbl: "明显偏 A" },
  { v: -1, lbl: "略偏 A" },
  { v: 0,  lbl: "差不多" },
  { v: 1,  lbl: "略偏 B" },
  { v: 2,  lbl: "明显偏 B" },
];
const AB_CHIPS = ["A有金属/电流感", "B有金属/电流感", "A语气假/平", "B语气假/平", "A吐字/声调怪", "B吐字/声调怪"];
const MOS_OPTS = [
  { v: 1, lbl: "1 · 很机械/违和" },
  { v: 2, lbl: "2 · 明显合成感" },
  { v: 3, lbl: "3 · 尚可但有瑕疵" },
  { v: 4, lbl: "4 · 比较自然" },
  { v: 5, lbl: "5 · 接近真人" },
];
const MOS_CHIPS = ["几乎无明显瑕疵", "金属/电流感", "声调怪/跑调", "断层/卡顿", "重音位置不对", "语气做作/模板感", "气声/噪声怪", "音色飘移"];

function loadState() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) return JSON.parse(raw);
  } catch (e) {}
  return { ab: {}, id: {}, mos: {} };
}
function saveState() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); } catch (e) {}
  updateProgress();
}
function pauseOthers(cur) {
  document.querySelectorAll("audio").forEach(a => { if (a !== cur && !a.paused) a.pause(); });
}
function scrollToSec(id, btn) {
  document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
  if (btn) btn.classList.add("active");
  document.getElementById(id).scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderAll() {
  // 1. A/B
  const abEl = document.getElementById("ab-list");
  abEl.innerHTML = "";
  DATA.ab.forEach((item, idx) => {
    const rec = state.ab[item.id] || { choice: null, chips: [], note: "" };
    const card = document.createElement("div");
    card.className = "card" + (rec.choice !== null ? " done" : "");
    card.id = "card-" + item.id;
    card.innerHTML = `
      <div class="card-top">
        <span class="badge">A/B #${idx + 1} · ${item.prompt}</span>
        <span class="status-dot">${rec.choice !== null ? "✓ 已评分" : "待评分"}</span>
      </div>
      <div class="text-line">「${item.text}」</div>
      <p class="note">${item.note}</p>
      <div class="ab-grid">
        <div class="player-box">
          <div class="player-label"><span>音频 A</span><span>${item.dur_a}s</span></div>
          <audio controls preload="metadata" src="${item.audio_a}" onplay="pauseOthers(this)"></audio>
        </div>
        <div class="player-box">
          <div class="player-label"><span>音频 B</span><span>${item.dur_b}s</span></div>
          <audio controls preload="metadata" src="${item.audio_b}" onplay="pauseOthers(this)"></audio>
        </div>
      </div>
      <div class="choice-row">
        ${AB_OPTS.map(o => `<button class="opt-btn ${rec.choice === o.v ? "selected" : ""}" onclick="setAb('${item.id}', ${o.v})">${o.lbl}</button>`).join("")}
      </div>
      <div class="chip-row">
        ${AB_CHIPS.map(c => `<button class="chip ${rec.chips.includes(c) ? "selected" : ""}" onclick="toggleAbChip('${item.id}', '${c}')">${c}</button>`).join("")}
      </div>
      <input type="text" placeholder="可选简短听感备注（如：A结尾更自然，B第二字发尖）" value="${(rec.note || "").replace(/"/g, "&quot;")}" oninput="setAbNote('${item.id}', this.value)">
    `;
    abEl.appendChild(card);
  });

  // 2. ID
  const idEl = document.getElementById("id-list");
  idEl.innerHTML = "";
  DATA.id.forEach((item, idx) => {
    const rec = state.id[item.id] || { choice: null };
    const card = document.createElement("div");
    card.className = "card" + (rec.choice ? " done" : "");
    card.id = "card-" + item.id;
    card.innerHTML = `
      <div class="card-top">
        <span class="badge">盲辨 #${idx + 1} · ${item.category}</span>
        <span class="status-dot">${rec.choice ? "✓ 已选择：" + rec.choice : "待选择"}</span>
      </div>
      <div class="text-line">「${item.text}」</div>
      <p class="note">${item.hint}</p>
      <div class="player-box" style="margin-bottom:10px;">
        <div class="player-label"><span>匿名测试音频</span><span>${item.dur}s</span></div>
        <audio controls preload="metadata" src="${item.audio}" onplay="pauseOthers(this)"></audio>
      </div>
      <div class="choice-row">
        ${item.choices.map(c => `<button class="opt-btn ${rec.choice === c ? "selected" : ""}" onclick="setId('${item.id}', '${c}')">${c}</button>`).join("")}
      </div>
    `;
    idEl.appendChild(card);
  });

  // 3. MOS
  const mosEl = document.getElementById("mos-list");
  mosEl.innerHTML = "";
  DATA.mos.forEach((item, idx) => {
    const rec = state.mos[item.id] || { score: null, chips: [], note: "" };
    const card = document.createElement("div");
    card.className = "card" + (rec.score !== null ? " done" : "");
    card.id = "card-" + item.id;
    card.innerHTML = `
      <div class="card-top">
        <span class="badge">自然度 #${idx + 1} · ${item.label}</span>
        <span class="status-dot">${rec.score !== null ? "✓ " + rec.score + " 分" : "待打分"}</span>
      </div>
      <p class="note">${item.desc}</p>
      <div class="player-box" style="margin-bottom:10px;">
        <div class="player-label"><span>音频回放</span><span>${item.dur}s</span></div>
        <audio controls preload="metadata" src="${item.audio}" onplay="pauseOthers(this)"></audio>
      </div>
      <div class="choice-row">
        ${MOS_OPTS.map(o => `<button class="opt-btn ${rec.score === o.v ? "selected" : ""}" onclick="setMos('${item.id}', ${o.v})">${o.lbl}</button>`).join("")}
      </div>
      <div class="chip-row">
        ${MOS_CHIPS.map(c => `<button class="chip ${c === "几乎无明显瑕疵" ? "good-chip" : ""} ${rec.chips.includes(c) ? "selected" : ""}" onclick="toggleMosChip('${item.id}', '${c}')">${c}</button>`).join("")}
      </div>
      <input type="text" placeholder="可选备注（哪一秒/哪个字听起来最真实或最出戏）" value="${(rec.note || "").replace(/"/g, "&quot;")}" oninput="setMosNote('${item.id}', this.value)">
    `;
    mosEl.appendChild(card);
  });
  updateProgress();
}

function setAb(id, v) {
  state.ab[id] = state.ab[id] || { choice: null, chips: [], note: "" };
  state.ab[id].choice = v;
  saveState(); renderAll();
}
function toggleAbChip(id, c) {
  state.ab[id] = state.ab[id] || { choice: null, chips: [], note: "" };
  const arr = state.ab[id].chips;
  const i = arr.indexOf(c);
  if (i >= 0) arr.splice(i, 1); else arr.push(c);
  saveState(); renderAll();
}
function setAbNote(id, txt) {
  state.ab[id] = state.ab[id] || { choice: null, chips: [], note: "" };
  state.ab[id].note = txt;
  saveState();
}
function setId(id, c) {
  state.id[id] = { choice: c };
  saveState(); renderAll();
}
function setMos(id, v) {
  state.mos[id] = state.mos[id] || { score: null, chips: [], note: "" };
  state.mos[id].score = v;
  saveState(); renderAll();
}
function toggleMosChip(id, c) {
  state.mos[id] = state.mos[id] || { score: null, chips: [], note: "" };
  const arr = state.mos[id].chips;
  const i = arr.indexOf(c);
  if (i >= 0) arr.splice(i, 1); else arr.push(c);
  saveState(); renderAll();
}
function setMosNote(id, txt) {
  state.mos[id] = state.mos[id] || { score: null, chips: [], note: "" };
  state.mos[id].note = txt;
  saveState();
}

function updateProgress() {
  const total = DATA.ab.length + DATA.id.length + DATA.mos.length;
  const doneAb = DATA.ab.filter(x => state.ab[x.id] && state.ab[x.id].choice !== null).length;
  const doneId = DATA.id.filter(x => state.id[x.id] && state.id[x.id].choice).length;
  const doneMos = DATA.mos.filter(x => state.mos[x.id] && state.mos[x.id].score !== null).length;
  const done = doneAb + doneId + doneMos;
  document.getElementById("prog-text").textContent = `已完成 ${done} / ${total}`;
  document.getElementById("prog-bar").style.width = (total ? (done / total * 100) : 0) + "%";
}

function decodeKey() {
  const b64 = document.getElementById("sealed-key").textContent.trim();
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return JSON.parse(new TextDecoder("utf-8").decode(bytes));
}

function buildReport() {
  const key = decodeKey();
  const abRows = DATA.ab.map(item => {
    const k = key.ab[item.id];
    const r = state.ab[item.id] || { choice: null, chips: [], note: "" };
    let pref = "unrated";
    let e19Score = null;
    if (r.choice !== null) {
      // r.choice < 0 prefers A, > 0 prefers B
      e19Score = k.e19_side === "A" ? -r.choice : r.choice;
      pref = e19Score > 0 ? "E19" : (e19Score < 0 ? (k.e19_side === "A" ? k.arm_b : k.arm_a) : "tie");
    }
    return {
      id: item.id, group: k.group, prompt: k.prompt,
      arm_a: k.arm_a, arm_b: k.arm_b, e19_side: k.e19_side,
      raw_choice: r.choice, e19_score: e19Score, winner: pref,
      chips: r.chips, note: r.note,
    };
  });
  const idRows = DATA.id.map(item => {
    const k = key.id[item.id];
    const r = state.id[item.id] || { choice: null };
    return {
      id: item.id, subtype: k.subtype, truth: k.truth,
      guess: r.choice, correct: r.choice ? r.choice === k.truth : null,
    };
  });
  const mosRows = DATA.mos.map(item => {
    const k = key.mos[item.id];
    const r = state.mos[item.id] || { score: null, chips: [], note: "" };
    return { id: item.id, tag: k.tag, label: k.label, score: r.score, chips: r.chips, note: r.note };
  });

  const summarizeAb = rows => {
    const rated = rows.filter(x => x.e19_score !== null);
    return {
      rated: rated.length,
      e19_win: rated.filter(x => x.e19_score > 0).length,
      tie: rated.filter(x => x.e19_score === 0).length,
      ref_win: rated.filter(x => x.e19_score < 0).length,
      mean_score: rated.length ? +(rated.reduce((s, x) => s + x.e19_score, 0) / rated.length).toFixed(2) : null,
    };
  };
  const summarizeId = rows => {
    const rated = rows.filter(x => x.correct !== null);
    return { rated: rated.length, correct: rated.filter(x => x.correct).length };
  };
  const ratedMos = mosRows.filter(x => x.score !== null);
  return {
    candidate: "E19",
    evaluated_at: new Date().toISOString(),
    summary: {
      ab_all: summarizeAb(abRows),
      ab_vs_E0: summarizeAb(abRows.filter(x => x.group === "E19_vs_E0")),
      ab_vs_ablation: summarizeAb(abRows.filter(x => x.group === "E19_vs_Ablation")),
      id_act_eqrms: summarizeId(idRows.filter(x => x.subtype === "act_eqrms")),
      id_quiet_eqrms: summarizeId(idRows.filter(x => x.subtype === "quiet_eqrms")),
      mos_mean: ratedMos.length ? +(ratedMos.reduce((s, x) => s + x.score, 0) / ratedMos.length).toFixed(2) : null,
    },
    ab: abRows,
    id: idRows,
    mos: mosRows,
  };
}

function revealResults() {
  const rep = buildReport();
  const s = rep.summary;
  const grid = document.getElementById("stat-grid");
  grid.innerHTML = `
    <div class="stat-box">
      <div class="stat-val">${s.ab_vs_E0.e19_win} / ${s.ab_vs_E0.rated}</div>
      <div class="stat-lbl">E19 胜原 Stage 8 (平 ${s.ab_vs_E0.tie} · 负 ${s.ab_vs_E0.ref_win})</div>
    </div>
    <div class="stat-box">
      <div class="stat-val">${s.ab_vs_ablation.e19_win} / ${s.ab_vs_ablation.rated}</div>
      <div class="stat-lbl">E19 胜消融对照 (平 ${s.ab_vs_ablation.tie} · 负 ${s.ab_vs_ablation.ref_win})</div>
    </div>
    <div class="stat-box">
      <div class="stat-val">${s.id_act_eqrms.correct} / ${s.id_act_eqrms.rated}</div>
      <div class="stat-lbl">等响度说话目的盲辨（8选1）</div>
    </div>
    <div class="stat-box">
      <div class="stat-val">${s.id_quiet_eqrms.correct} / ${s.id_quiet_eqrms.rated}</div>
      <div class="stat-lbl">等响度轻/小/气/耳语盲辨（4选1）</div>
    </div>
    <div class="stat-box">
      <div class="stat-val">${s.mos_mean !== null ? s.mos_mean + " / 5" : "-"}</div>
      <div class="stat-lbl">长剧本与副语言平均自然度 MOS</div>
    </div>
  `;
  const abTbl = `
    <h3>A/B 揭晓明细</h3>
    <table><thead><tr><th>题号</th><th>对照</th><th>A / B 真身</th><th>E19 侧</th><th>胜出</th><th>备注/问题</th></tr></thead><tbody>
    ${rep.ab.map(r => `<tr>
      <td>${r.id}</td><td>${r.prompt}</td><td>A=${r.arm_a} / B=${r.arm_b}</td><td>${r.e19_side}</td>
      <td class="${r.winner === "E19" ? "ok" : (r.winner === "tie" ? "tie" : "miss")}">${r.winner}</td>
      <td>${[...(r.chips || []), r.note || ""].filter(Boolean).join("；")}</td>
    </tr>`).join("")}
    </tbody></table>
  `;
  const idTbl = `
    <h3 style="margin-top:16px;">盲辨揭晓明细</h3>
    <table><thead><tr><th>题号</th><th>类型</th><th>真实标签</th><th>你的选择</th><th>结果</th></tr></thead><tbody>
    ${rep.id.map(r => `<tr>
      <td>${r.id}</td><td>${r.subtype}</td><td>${r.truth}</td><td>${r.guess || "-"}</td>
      <td class="${r.correct === true ? "ok" : (r.correct === false ? "miss" : "")}">${r.correct === true ? "✓ 命中" : (r.correct === false ? "✗ 偏差" : "-")}</td>
    </tr>`).join("")}
    </tbody></table>
  `;
  document.getElementById("detail-tables").innerHTML = abTbl + idTbl;
  document.getElementById("json-out").textContent = JSON.stringify(rep, null, 2);
  const panel = document.getElementById("results-panel");
  panel.style.display = "block";
  panel.scrollIntoView({ behavior: "smooth" });
}

function copyReport() {
  const text = JSON.stringify(buildReport(), null, 2);
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(() => alert("已复制盲听结果 JSON，可直接粘贴回对话！"));
  } else {
    revealResults();
    alert("请从下方文本框中复制 JSON。");
  }
}
function downloadReport() {
  const blob = new Blob([JSON.stringify(buildReport(), null, 2)], { type: "application/json;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "pybot_expressive_E19_blind_results.json";
  a.click();
}
function resetAll() {
  if (!confirm("确定清空所有已填评分重新盲听吗？")) return;
  localStorage.removeItem(STORAGE_KEY);
  state = { ab: {}, id: {}, mos: {} };
  document.getElementById("results-panel").style.display = "none";
  renderAll();
}

renderAll();
</script>
</body>
</html>
"""


def main(seed: int = 20261213):
    if BLIND_DIR.exists():
        shutil.rmtree(BLIND_DIR)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    actor = Actor()
    old = Baseline(*load_base())

    ab_pub, ab_key = _render_pair_ab(actor, old, rng)
    id_pub, id_key = _render_identifications(actor, rng)
    mos_pub, mos_key = _prepare_mos_items(actor, rng)

    public_payload = dict(ab=ab_pub, id=id_pub, mos=mos_pub)
    key_payload = dict(seed=seed, candidate="E19", ab=ab_key, id=id_key, mos=mos_key)

    sealed = base64.b64encode(json.dumps(key_payload, ensure_ascii=False).encode("utf-8")).decode("ascii")
    html = HTML_TEMPLATE.replace(
        "__PUBLIC_JSON__", json.dumps(public_payload, ensure_ascii=False)
    ).replace("__SEALED_KEY__", sealed)

    (BLIND_DIR / "index.html").write_text(html, encoding="utf-8")
    (BLIND_DIR / "key_reference.json").write_text(
        json.dumps(key_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    n_wavs = len(list(AUDIO_DIR.glob("*.wav")))
    print(f"Built blind listening page: {BLIND_DIR / 'index.html'}")
    print(f"Trials: AB={len(ab_pub)}, ID={len(id_pub)}, MOS={len(mos_pub)} | WAVs={n_wavs}")


if __name__ == "__main__":
    main()
