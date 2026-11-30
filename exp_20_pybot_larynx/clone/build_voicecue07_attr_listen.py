"""Build the 4-cell LPC poles vs residual attribution blind listening page (VOICE-CUE-07)."""

from __future__ import annotations

import argparse
import hashlib
import json
from html import escape

import numpy as np

from exp_20_pybot_larynx.clone.build_audible_bank_listen import (
    FRESH,
    REF_ID,
    STYLE,
    encode,
    read_unit_level,
    select,
    text_rows,
)
from exp_20_pybot_larynx.clone.build_bank01_oracle_listen import VISIBILITY_SCRIPT, judgement
from exp_20_pybot_larynx.clone.build_bdl_rms_enrollment_listen import REPO, SAMPLES, active_rms, wav_bytes
from exp_20_pybot_larynx.clone.build_voicecue05_listen import VARLEN_SCRIPT

VERSION = "VOICE-CUE-07"
SOURCE = SAMPLES / "lpc_residual_attribution"
PAGE = REPO / "docs" / "voice-cue-07.html"
SID = "b0427"
SPEAKERS = ("bdl", "rms")


def pairs():
    specs = (
        ("bdl", ("C_bdl_rms", "D_rms_bdl")),
        ("bdl", ("A_bdl_bdl", "C_bdl_rms")),
        ("rms", ("C_bdl_rms", "D_rms_bdl")),
        ("rms", ("B_rms_rms", "D_rms_bdl")),
    )
    rows = []
    for idx, (carrier, candidates) in enumerate(specs, 1):
        ordered = sorted(
            candidates,
            key=lambda mode: hashlib.sha256(f"{VERSION}/{idx}/{SID}/{carrier}/{mode}".encode()).digest(),
        )
        rows.append((SID, carrier, ordered))
    return rows


def attr_card(index: int, text: str) -> str:
    artifact_q = select(
        "是否出现明显组合失真/怪声？",
        ("A、B 都很自然", "A 有明显失真", "B 有明显失真", "两者都有失真"),
    )
    return f"""<section data-row="{index}"><h2>第 {index + 1} 组</h2><blockquote lang="en">{escape(text)}</blockquote>
    <div class="choices" role="group" aria-label="选择音轨"><button data-track="A" aria-pressed="true">A</button><button data-track="B" aria-pressed="false">B</button></div>
    <div class="transport"><button class="play">播放</button><input class="seek" type="range" min="0" value="0" step=".01" aria-label="播放位置">
    <output></output><label><input type="checkbox" class="loop" checked> 循环</label></div><p role="status" class="err"></p>
    <div class="guess">{artifact_q}</div>
    <div class="voices">{judgement('A')}{judgement('B')}</div>
    <label class="notes">听到了什么（音色/自然度差别，可跳过）<textarea data-label="备注" rows="1"></textarea></label></section>"""


def build():
    plan = pairs()
    sentences = text_rows(FRESH / "frozen_texts.json")
    sentences.update(text_rows(SAMPLES / "voicecue_unseen" / "protocol.json"))
    assert sentences[SID].casefold() != sentences[REF_ID].casefold()

    waves = {
        (REF_ID, s, "recorded"): read_unit_level(FRESH / "recordings" / f"{s}_{REF_ID}.wav", reference=True)
        for s in SPEAKERS
    }
    for sid, carrier, modes in plan:
        for mode in modes:
            waves[sid, carrier, mode] = read_unit_level(SOURCE / f"{sid}_{carrier}_{mode}.wav")
    for s in SPEAKERS:
        waves[SID, s, "recorded"] = read_unit_level(SOURCE / f"{SID}_{s}_recorded.wav")

    level = min(10 ** (-21 / 20), 0.88 / max(np.max(np.abs(w)) for w in waves.values()))
    pcm = {k: np.rint(w * level * 32767).astype("<i2") for k, w in waves.items()}
    for w in pcm.values():
        assert abs(20 * np.log10(active_rms(w.astype(float) / 32767) / level)) < 0.03

    def player(sid, speaker, mode, label):
        payload = encode(wav_bytes(pcm[sid, speaker, mode]))
        return f'<label>{label}<audio controls preload="none" src="data:audio/wav;base64,{payload}"></audio></label>'

    references = "".join(player(REF_ID, s, "recorded", s.upper()) for s in SPEAKERS)
    recorded_controls = "".join(player(SID, s, "recorded", f"{s.upper()} · 真人原录") for s in SPEAKERS)

    pools, cards = [], []
    for index, (sid, carrier, modes) in enumerate(plan):
        a, b = [pcm[sid, carrier, m] for m in modes]
        assert not np.array_equal(a, b)
        pools.append(dict(samples=[len(a), len(b)], pcm=[encode(v.tobytes()) for v in (a, b)]))
        cards.append(attr_card(index, sentences[sid]))

    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>极点 vs 残差归因盲听 · {VERSION}</title><style>{STYLE}
details>summary{{cursor:pointer;color:var(--accent);font-weight:650;padding:.6em 0}}.lean{{margin-top:.6em}}h3{{font-weight:500;margin:.2em 0 .7em}}
details>section:first-of-type{{margin-top:2px}}.voices{{margin-top:12px}} .collect{{margin:14px 0}}[hidden]{{display:none!important}}</style>
<main data-version="{VERSION}"><h1>LPC 极点 vs 非全极点残差交叉归因（句 {SID}）</h1>
<p>先听两位真人参考，再依次比较前两组的 A 与 B（固定 BDL 原发音载体，交叉互换 24 阶共振峰极点与非全极点残差），第 3–4 组可展开交叉复核（固定 RMS 载体）。所有选项都可跳过。</p>
<section><h2>真人参考</h2><blockquote lang="en">{escape(sentences[REF_ID])}</blockquote><div class="refs">{references}</div></section>
{cards[0]}{cards[1]}
<details><summary>展开 RMS 载体交叉复核（第 3、4 组）</summary>{cards[2]}{cards[3]}</details>
<div class="collect"><button id="collect">复制已填判断</button> <span role="status" id="status"></span><p id="summary" hidden></p></div>
<details><summary>判断后可听同句真人原录</summary><section><h3 lang="en">{escape(sentences[SID])}</h3><div class="refs">{recorded_controls}</div></section></details>
</main>
<script type="application/json" id="sounds">{json.dumps(pools, separators=(',', ':'))}</script>
<script>{VARLEN_SCRIPT}\n{VISIBILITY_SCRIPT}</script></html>"""
    PAGE.write_bytes(html.encode("utf8"))
    print(f"{PAGE.name}: {len(pools)} pairs; {len(pcm)} tracks; active RMS {20 * np.log10(level):.3f} dBFS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", action="store_true")
    if parser.parse_args().key:
        for i, (sid, carrier, modes) in enumerate(pairs(), 1):
            print(f"{VERSION} {i} {sid} carrier={carrier} | A {modes[0]} | B {modes[1]}")
    else:
        build()
