"""Build the VOICE-CUE-04 orthogonal oracle ablation listening comparison on b0303 BDL."""

import argparse
import hashlib
import json
from html import escape

import numpy as np

from exp_20_pybot_larynx.clone.build_audible_bank_listen import (
    FRESH, REF_ID, SCRIPT, STYLE, encode, read_unit_level, text_rows,
)
from exp_20_pybot_larynx.clone.build_bank01_oracle_listen import VISIBILITY_SCRIPT, card
from exp_20_pybot_larynx.clone.build_bdl_rms_enrollment_listen import REPO, SAMPLES, active_rms, wav_bytes

VERSION = "VOICE-CUE-04"
PAGE = REPO / "docs" / "voice-cue-04.html"
SOURCE = SAMPLES / "voicecue_oracle_ablation"
SID = "b0303"
SPEAKER = "bdl"

GROUPS = (
    ("g1_dct24_vs_25plus", ("cep24", "fine25plus"), "第 1 组：宏观共振峰（DCT 1–24）与精细结构（DCT 25+）"),
    ("g2_dct80_vs_full", ("cep80", "full"), "第 2 组：截断上限对照（80 阶与完整谱形）"),
    ("g3_tokmean_vs_tokmot", ("tokmean", "tokmot"), "第 3 组：音素平均与音素内变化"),
    ("g4_low1500_vs_high1500", ("low1500", "high1500"), "第 4 组：低频段（0–1.5 kHz）与中高频段（1.5–12 kHz）"),
)


def blind_order(tag, pair):
    return sorted(pair, key=lambda m: hashlib.sha256(f"{VERSION}/{tag}/{SID}/{SPEAKER}/{m}".encode()).digest())


def build():
    words = text_rows(FRESH / "frozen_texts.json")
    words.update(text_rows(SAMPLES / "timbre_coupling_exemplar/protocol.json"))
    assert len({words[k].casefold() for k in (REF_ID, SID)}) == 2

    refs = {
        s: read_unit_level(FRESH / "recordings" / f"{s}_{REF_ID}.wav", reference=True)
        for s in ("bdl", "rms")
    }
    needed_modes = sorted({m for _, pair, _ in GROUPS for m in pair})
    waves = {mode: read_unit_level(SOURCE / f"{SID}_{SPEAKER}_{mode}.wav") for mode in needed_modes}

    peak = max(np.abs(w).max() for w in (*refs.values(), *waves.values()))
    level = min(10 ** (-21 / 20), 0.88 / peak)

    def pcm(w):
        a = np.rint(w * level * 32767).astype("<i2")
        assert abs(20 * np.log10(active_rms(a.astype(float) / 32767) / level)) < 0.03
        return a

    references = "".join(
        f'<label>{s.upper()}<audio controls preload="none" '
        f'src="data:audio/wav;base64,{encode(wav_bytes(pcm(w)))}"></audio></label>'
        for s, w in refs.items()
    )
    pools, cards = [], []
    for i, (tag, pair, _) in enumerate(GROUPS):
        ordered = blind_order(tag, pair)
        a, b = [pcm(waves[mode]) for mode in ordered]
        assert len(a) == len(b) and not np.array_equal(a, b)
        pools.append(dict(samples=len(a), pcm=[encode(w.tobytes()) for w in (a, b)]))
        cards.append(card(i, words[SID]))

    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>同一句的音色 · {VERSION}</title><style>{STYLE}
    details>summary{{cursor:pointer;color:var(--accent);font-weight:650;padding:.6em 0}}.lean{{margin-top:.6em}}
    [hidden]{{display:none!important}}.collect{{margin:14px 0}}</style>
    <main data-version="{VERSION}"><h1>同一句的音色</h1><p>先听两位真人，再判断第 1 组的 A 和 B 哪个更像青年音色（BDL）。其余三组可展开继续听。</p>
    <section><h2>真人参考</h2><blockquote lang="en">{escape(words[REF_ID])}</blockquote><div class="refs">{references}</div></section>
    {cards[0]}<details><summary>{GROUPS[1][2]}</summary>{cards[1]}</details>
    <details><summary>{GROUPS[2][2]}</summary>{cards[2]}</details>
    <details><summary>{GROUPS[3][2]}</summary>{cards[3]}</details>
    <div class="collect"><button id="collect">复制已填判断</button> <span role="status" id="status"></span><p id="summary" hidden></p></div></main>
    <script type="application/json" id="sounds">{json.dumps(pools, separators=(',', ':'))}</script><script>{SCRIPT}\n{VISIBILITY_SCRIPT}</script></html>"""
    PAGE.write_bytes(page.encode("utf8"))
    print(f"{PAGE.name}: {len(pools)} pairs, active level {20 * np.log10(level):.2f} dBFS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", action="store_true")
    args = parser.parse_args()
    if args.key:
        for i, (tag, pair, _) in enumerate(GROUPS, 1):
            print(i, tag, SID, SPEAKER, blind_order(tag, pair))
    else:
        build()
