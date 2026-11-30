"""Build the fixed-clock, same-sentence speaker comparison after BANK-01."""

import argparse
import hashlib
import json
from html import escape

import numpy as np

from exp_20_pybot_larynx.clone.build_audible_bank_listen import (
    FRESH, REF_ID, SCRIPT, STYLE, encode, read_unit_level, select, text_rows,
)
from exp_20_pybot_larynx.clone.build_bdl_rms_enrollment_listen import REPO, SAMPLES, active_rms, wav_bytes


VERSION = "VOICE-CUE-01"
SOURCE = SAMPLES / "bank01_oracle"
FRICATIVES = SAMPLES / "bank01_fricative_profile"
PAGE = REPO / "docs" / "voice-cue-listen.html"
SPEAKERS = ("bdl", "rms")
IDS = ("b0303", "b0368")


def pairs():
    rows = []
    for sid, speakers in zip(IDS, (("bdl", "rms"), ("rms", "bdl")), strict=True):
        for speaker in speakers:
            def blind_rank(mode):
                return hashlib.sha256(f"{VERSION}/{sid}/{speaker}/{mode}".encode()).digest()

            modes = sorted(("candidate", "all_voiced"), key=blind_rank)
            rows.append((sid, speaker, modes))
    modes = sorted(("base", "profile"), key=lambda mode: hashlib.sha256(f"{VERSION}/fricatives/{mode}".encode()).digest())
    rows.append((IDS[0], "bdl", modes))
    return rows


def judgement(letter):
    identity = select(f"{letter} 的音色", ("很像 BDL", "很像 RMS", "两位都不像", "不确定"))
    leaning = select(f"{letter} 若都不像，更偏向", ("BDL", "RMS", "无明显偏向"))
    return f'<div class="judgement">{identity}<div class="lean" hidden>{leaning}</div></div>'


def card(index, text):
    return f"""<section data-row="{index}"><h2>第 {index + 1} 组</h2><blockquote lang="en">{escape(text)}</blockquote>
    <div class="choices" role="group" aria-label="选择音轨"><button data-track="A" aria-pressed="true">A</button><button data-track="B" aria-pressed="false">B</button></div>
    <div class="transport"><button class="play">播放</button><input class="seek" type="range" min="0" value="0" step=".01" aria-label="播放位置">
    <output></output><label><input type="checkbox" class="loop" checked> 循环</label></div><p role="status" class="err"></p>
    <div class="voices">{judgement('A')}{judgement('B')}</div>
    <label class="notes">听到了什么（可跳过）<textarea data-label="备注" rows="1"></textarea></label></section>"""


VISIBILITY_SCRIPT = """
for (const box of document.querySelectorAll('.judgement')) {
    const [identity, leaning] = box.querySelectorAll('select');
    function update() {
        const show = identity.value === '两位都不像';
        box.querySelector('.lean').hidden = !show;
        if (!show) leaning.value = '';
    }
    identity.addEventListener('change', update);
    update();
}
for (const panel of document.querySelectorAll('details')) {
    panel.addEventListener('toggle', () => {
        if (panel.open) return;
        for (const [i, card] of [...document.querySelectorAll('[data-row]')].entries()) {
            if (panel.contains(card)) controllers[i].stop();
        }
        panel.querySelectorAll('audio').forEach(a => a.pause());
    });
}
"""


def build():
    sentences = text_rows(FRESH / "frozen_texts.json")
    for folder in ("timbre_coupling_exemplar", "audible_bank_transfer"):
        sentences.update(text_rows(SAMPLES / folder / "protocol.json"))
    assert len({sentences[k].casefold() for k in (*IDS, REF_ID)}) == 3
    waves = {(REF_ID, s, "recorded"): read_unit_level(FRESH / "recordings" / f"{s}_{REF_ID}.wav", reference=True)
             for s in SPEAKERS}
    for sid in IDS:
        for speaker in SPEAKERS:
            for mode in ("candidate", "all_voiced", "c0", "recorded"):
                waves[sid, speaker, mode] = read_unit_level(SOURCE / f"{sid}_{speaker}_{mode}.wav")
    for mode in ("base", "profile"):
        waves[IDS[0], "bdl", mode] = read_unit_level(FRICATIVES / f"{IDS[0]}_bdl_{mode}.wav")
    level = min(10 ** (-21 / 20), .88 / max(np.max(np.abs(w)) for w in waves.values()))
    pcm = {k: np.rint(w * level * 32767).astype("<i2") for k, w in waves.items()}
    for wave in pcm.values():
        assert abs(20 * np.log10(active_rms(wave.astype(float) / 32767) / level)) < .03

    def player(sid, speaker, mode, label):
        payload = encode(wav_bytes(pcm[sid, speaker, mode]))
        return f'<label>{label}<audio controls preload="none" src="data:audio/wav;base64,{payload}"></audio></label>'

    references = "".join(player(REF_ID, s, "recorded", s.upper()) for s in SPEAKERS)
    controls = []
    for sid in IDS:
        tracks = "".join(player(sid, speaker, mode, f"{speaker.upper()} · {name}")
                         for speaker in SPEAKERS for mode, name in (("recorded", "原录"), ("c0", "C0 重合成")))
        controls.append(f'<section><h3 lang="en">{escape(sentences[sid])}</h3><div class="refs">{tracks}</div></section>')
    pools, cards = [], []
    for index, (sid, speaker, modes) in enumerate(pairs()):
        a, b = [pcm[sid, speaker, m] for m in modes]
        assert len(a) == len(b) and not np.array_equal(a, b)
        pools.append(dict(samples=len(a), pcm=[encode(v.tobytes()) for v in (a, b)]))
        cards.append(card(index, sentences[sid]))
    template = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>同一句的音色 · {VERSION}</title><style>{STYLE}
    details>summary{{cursor:pointer;color:var(--accent);font-weight:650;padding:.6em 0}}.lean{{margin-top:.6em}}h3{{font-weight:500;margin:.2em 0 .7em}}
    details>section:first-of-type{{margin-top:2px}}.voices{{margin-top:12px}} .collect{{margin:14px 0}}[hidden]{{display:none!important}}</style>
    <main data-version="{VERSION}"><h1>同一句的音色</h1><p>先听两位真人，再听第 1 组的 A、B，各自判断有多像本人。只填这一组就可以复制结果。</p>
    <section><h2>真人参考</h2><blockquote lang="en">{escape(sentences[REF_ID])}</blockquote><div class="refs">{references}</div></section>
    {cards[0]}<details><summary>继续听同一句的第 2 组</summary>{cards[1]}</details>
    <details><summary>换一句复核（第 3、4 组）</summary>{cards[2]}{cards[3]}</details>
    <details><summary>只换清擦音，复听第一句（第 5 组）</summary>{cards[4]}</details>
    <div class="collect"><button id="collect">复制已填判断</button> <span role="status" id="status"></span><p id="summary" hidden></p></div>
    <details><summary>判断后可听同句原录与 C0 重合成</summary><p>C0 用这句原录自己的时序和实测参数重合成。</p>{''.join(controls)}</details></main>
    <script type="application/json" id="sounds">{json.dumps(pools, separators=(',', ':'))}</script>
    <script>{SCRIPT}\n{VISIBILITY_SCRIPT}</script></html>"""
    PAGE.write_bytes(template.encode("utf8"))
    print(f"{PAGE.name}: {len(pools)} pairs; {len(pcm)} tracks; active RMS {20*np.log10(level):.3f} dBFS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", action="store_true")
    if parser.parse_args().key:
        for i, (sid, speaker, modes) in enumerate(pairs(), 1):
            print(f"{VERSION} {i} {sid} {speaker} | A {modes[0]} | B {modes[1]}")
    else:
        build()
