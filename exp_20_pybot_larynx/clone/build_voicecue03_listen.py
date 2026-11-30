"""Build the VOICE-CUE-03 offline listening comparison. Use --key to print its blind order."""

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

VERSION = "VOICE-CUE-03"
PAGE = REPO / "docs" / "voice-cue-03.html"
UNSEEN = SAMPLES / "voicecue_sharp_unseen"
DEV = SAMPLES / "voicecue_sharp_dev"


def blind_order(tag, sid, speaker, pair):
    return sorted(pair, key=lambda m: hashlib.sha256(f"{VERSION}/{tag}/{sid}/{speaker}/{m}".encode()).digest())


def plan():
    sid = next(iter(text_rows(SAMPLES / "voicecue_unseen/protocol.json")))
    return (
        ("g1_b0425_bdl", UNSEEN, sid, "bdl", ("base", "gv_75_75")),
        ("g2_b0425_rms", UNSEEN, sid, "rms", ("base", "gv_75_75")),
        ("g3_b0303_bdl", DEV, "b0303", "bdl", ("base", "gv_75_75")),
        ("g4_b0303_gv_vs_combo", DEV, "b0303", "bdl", ("gv_75_75", "combo_50_50")),
    )


def build(rows):
    words = text_rows(FRESH / "frozen_texts.json")
    words.update(text_rows(SAMPLES / "timbre_coupling_exemplar/protocol.json"))
    words.update(text_rows(SAMPLES / "voicecue_unseen/protocol.json"))
    assert len({words[sid].casefold() for sid in (REF_ID, rows[0][2], "b0303")}) == 3

    refs = {
        s: read_unit_level(FRESH / "recordings" / f"{s}_{REF_ID}.wav", reference=True)
        for s in ("bdl", "rms")
    }
    waves = {}
    for _, folder, sid, sp, pair in rows:
        for mode in pair:
            key = (folder, sid, sp, mode)
            if key not in waves:
                waves[key] = read_unit_level(folder / f"{sid}_{sp}_{mode}.wav")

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
    for i, (tag, folder, sid, sp, pair) in enumerate(rows):
        ordered = blind_order(tag, sid, sp, pair)
        a, b = [pcm(waves[folder, sid, sp, mode]) for mode in ordered]
        assert len(a) == len(b) and not np.array_equal(a, b)
        pools.append(dict(samples=len(a), pcm=[encode(w.tobytes()) for w in (a, b)]))
        cards.append(card(i, words[sid]))

    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>同一句的音色 · {VERSION}</title><style>{STYLE}
    details>summary{{cursor:pointer;color:var(--accent);font-weight:650;padding:.6em 0}}.lean{{margin-top:.6em}}
    [hidden]{{display:none!important}}.collect{{margin:14px 0}}</style>
    <main data-version="{VERSION}"><h1>同一句的音色</h1><p>先听两位真人，再分别判断第 1 组的 A 和 B。可以只填这一组。</p>
    <section><h2>真人参考</h2><blockquote lang="en">{escape(words[REF_ID])}</blockquote><div class="refs">{references}</div></section>
    {cards[0]}<details><summary>同一句的另一组</summary>{cards[1]}</details>
    <details><summary>复听上轮的句子</summary>{cards[2]}</details>
    <details><summary>诊断对照：两种清晰度还原方式对比</summary>{cards[3]}</details>
    <div class="collect"><button id="collect">复制已填判断</button> <span role="status" id="status"></span><p id="summary" hidden></p></div></main>
    <script type="application/json" id="sounds">{json.dumps(pools, separators=(',', ':'))}</script><script>{SCRIPT}\n{VISIBILITY_SCRIPT}</script></html>"""
    PAGE.write_bytes(page.encode("utf8"))
    print(f"{PAGE.name}: {len(pools)} pairs, active level {20 * np.log10(level):.2f} dBFS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", action="store_true")
    args = parser.parse_args()
    rows = plan()
    if args.key:
        for i, (tag, _, sid, sp, pair) in enumerate(rows, 1):
            print(i, tag, sid, sp, blind_order(tag, sid, sp, pair))
    else:
        build(rows)
