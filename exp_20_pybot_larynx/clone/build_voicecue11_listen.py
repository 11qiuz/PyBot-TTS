"""Build the V9-ResRidge & CORAL-Viterbi blind listening page (VOICE-CUE-11)."""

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

VERSION = "VOICE-CUE-11"
SOURCE = SAMPLES / "v9_resridge_unseen"
PAGE = REPO / "docs" / "voice-cue-11.html"
SPEAKERS = ("bdl", "rms")


def pairs():
    specs = (
        ("b0427", "bdl", ("2_v9_gradC0", "4_v9_resridge")),
        ("b0427", "rms", ("2_v9_gradC0", "5_v9_resridge_spd")),
        ("b0438", "bdl", ("2_v9_gradC0", "3_v9_audio_coral_vit")),
        ("b0438", "rms", ("4_v9_resridge", "5_v9_resridge_spd")),
        ("b0427", "bdl", ("5_v9_resridge_spd", "c0")),
    )
    rows = []
    for idx, (sid, speaker, candidates) in enumerate(specs, 1):
        ordered = sorted(
            candidates,
            key=lambda mode: hashlib.sha256(f"{VERSION}/{idx}/{sid}/{speaker}/{mode}".encode()).digest(),
        )
        rows.append((sid, speaker, ordered))
    return rows


def v11_card(index: int, text: str) -> str:
    nat_q = select(
        "哪一段更自然、像本人（音色贴近度、语速节奏与合成痕迹）？",
        ("A 更自然像本人", "B 更自然像本人", "两者差不多", "两者都有明显瑕疵"),
    )
    return f"""<section data-row="{index}"><h2>第 {index + 1} 组</h2><blockquote lang="en">{escape(text)}</blockquote>
    <div class="choices" role="group" aria-label="选择音轨"><button data-track="A" aria-pressed="true">A</button><button data-track="B" aria-pressed="false">B</button></div>
    <div class="transport"><button class="play">播放</button><input class="seek" type="range" min="0" value="0" step=".01" aria-label="播放位置">
    <output></output><label><input type="checkbox" class="loop" checked> 循环</label></div><p role="status" class="err"></p>
    <div class="guess">{nat_q}</div>
    <div class="voices">{judgement('A')}{judgement('B')}</div>
    <label class="notes">听到了什么（音色像度/节奏语速/清晰度/瑕疵，可跳过）<textarea data-label="备注" rows="1"></textarea></label></section>"""


def build():
    plan = pairs()
    sentences = text_rows(FRESH / "frozen_texts.json")
    sentences.update(text_rows(SAMPLES / "voicecue_unseen" / "protocol.json"))
    assert len({sentences[k].casefold() for k in ("b0427", "b0438", REF_ID)}) == 3

    waves = {
        (REF_ID, s, "recorded"): read_unit_level(FRESH / "recordings" / f"{s}_{REF_ID}.wav", reference=True)
        for s in SPEAKERS
    }
    for sid, s, modes in plan:
        for mode in modes:
            waves[sid, s, mode] = read_unit_level(SOURCE / f"{sid}_{s}_{mode}.wav")
    for sid in ("b0427", "b0438"):
        for s in SPEAKERS:
            waves[sid, s, "recorded"] = read_unit_level(SOURCE / f"{sid}_{s}_recorded.wav")

    level = min(10 ** (-21 / 20), 0.88 / max(np.max(np.abs(w)) for w in waves.values()))
    pcm = {k: np.rint(w * level * 32767).astype("<i2") for k, w in waves.items()}
    for w in pcm.values():
        assert abs(20 * np.log10(active_rms(w.astype(float) / 32767) / level)) < 0.03

    def player(sid, speaker, mode, label):
        payload = encode(wav_bytes(pcm[sid, speaker, mode]))
        return f'<label>{label}<audio controls preload="none" src="data:audio/wav;base64,{payload}"></audio></label>'

    references = "".join(player(REF_ID, s, "recorded", s.upper()) for s in SPEAKERS)
    recorded_controls = "".join(
        f'<section><h3 lang="en">{escape(sentences[sid])}</h3><div class="refs">'
        + "".join(player(sid, s, "recorded", f"{s.upper()} · 真人原录") for s in SPEAKERS)
        + "</div></section>"
        for sid in ("b0427", "b0438")
    )

    pools, cards = [], []
    for index, (sid, speaker, modes) in enumerate(plan):
        a, b = [pcm[sid, speaker, m] for m in modes]
        assert not np.array_equal(a, b)
        pools.append(dict(samples=[len(a), len(b)], pcm=[encode(v.tobytes()) for v in (a, b)]))
        cards.append(v11_card(index, sentences[sid]))

    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>纯 DSP 少样本上限突破盲听 · {VERSION}</title><style>{STYLE}
details>summary{{cursor:pointer;color:var(--accent);font-weight:650;padding:.6em 0}}.lean{{margin-top:.6em}}h3{{font-weight:500;margin:.2em 0 .7em}}
details>section:first-of-type{{margin-top:2px}}.voices{{margin-top:12px}} .collect{{margin:14px 0}}[hidden]{{display:none!important}}</style>
<main data-version="{VERSION}"><h1>全帧池 CORAL-Viterbi（纯音频）与 V9-ResRidge + 音素语速（12 句无标注）盲听</h1>
<p>先听两位真人参考，再对比 A 与 B（判断哪一段更自然、音色更像本人、节奏更自然且更少合成痕迹）。第 1–2 组检验 V9-ResRidge 相对纯 DSP 消嗡 V9；第 3 组检验纯音频全帧池 CORAL-Viterbi；第 4 组检验音素计划无损语速；第 5 组可展开对照新路线与 C0 上限。所有选项都可跳过。</p>
<section><h2>真人参考</h2><blockquote lang="en">{escape(sentences[REF_ID])}</blockquote><div class="refs">{references}</div></section>
{cards[0]}{cards[1]}{cards[2]}{cards[3]}
<details><summary>展开复核：b0427 BDL V9-ResRidge+语速 对比 C0 上限（第 5 组）</summary>{cards[4]}</details>
<div class="collect"><button id="collect">复制已填判断</button> <span role="status" id="status"></span><p id="summary" hidden></p></div>
<details><summary>判断后可听同句真人原录</summary>{recorded_controls}</details>
</main>
<script type="application/json" id="sounds">{json.dumps(pools, separators=(',', ':'))}</script>
<script>{VARLEN_SCRIPT}\n{VISIBILITY_SCRIPT}</script></html>"""
    PAGE.write_bytes(html.encode("utf8"))
    print(f"{PAGE.name}: {len(pools)} pairs; {len(pcm)} tracks; active RMS {20 * np.log10(level):.3f} dBFS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", action="store_true")
    if parser.parse_args().key:
        for i, (sid, speaker, modes) in enumerate(pairs(), 1):
            print(f"{VERSION} {i} {sid} {speaker} | A {modes[0]} | B {modes[1]}")
    else:
        build()
