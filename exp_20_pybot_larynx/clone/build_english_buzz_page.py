"""Build the self-contained listening page from probe_english_frication output."""
from __future__ import annotations

import argparse
import base64
from html import escape
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from exp_20_pybot_larynx import SR
from pybot_webui.engine import encode_wav_bytes


def data_uri(data):
    return "data:audio/wav;base64," + base64.b64encode(data).decode("ascii")


def excerpt(data_dir, uid, name, times):
    rate, pcm = wavfile.read(data_dir / f"{uid}_{name}.wav")
    if rate != SR or pcm.dtype != np.int16:
        raise ValueError("Expected 24 kHz mono PCM16")
    start, stop = (round(t * rate) for t in times)
    part = pcm[start:stop].astype(float) / 32767.0
    n = min(round(0.005 * rate), len(part) // 2)
    ramp = np.sin(np.linspace(0, np.pi / 2, n)) ** 2
    part[:n] *= ramp
    part[-n:] *= ramp[::-1]
    gap = np.zeros(round(0.22 * rate))
    return data_uri(encode_wav_bytes(np.concatenate((part, gap, part, gap, part))))


def player(label, src, extra=""):
    return (f'<label class="player"><span>{escape(label)}</span>'
            f'<audio controls preload="metadata" aria-label="{escape(label)}" src="{src}" {extra}></audio></label>')


def build(data_dir: Path, destination: Path):
    rows = {r["id"]: r for r in json.loads((data_dir / "frication.json").read_text(encoding="utf-8"))["rows"]}

    def full(uid, name):
        return data_uri((data_dir / f"{uid}_{name}.wav").read_bytes())

    cards = []
    cases = (("rms_0007", "candidate"), ("bdl_0007", "release"), ("clb_0019", "release"))
    for uid, a_name in cases:
        row = rows[uid]
        b_name = "release" if a_name == "candidate" else "candidate"
        tracks = []
        for label, name in (("A", a_name), ("B", b_name)):
            attrs = " ".join(
                f'data-{key}="{excerpt(data_dir, uid, name, row["ranges"][key])}"'
                for key in ("frication", "voiced")
            )
            tracks.append(player(label, full(uid, name), attrs))
        original = player("真人", full(uid, "reference"))
        answer = "A" if a_name == "candidate" else "B"
        v8 = "B" if a_name == "candidate" else "A"
        title = row["speaker"].upper()
        cards.append(f"""
        <article class="card ab" data-id="{escape(uid)}">
          <h3>{title}</h3><p class="transcript" lang="en">{escape(row["text"])}</p>
          <div class="modes" role="group" aria-label="{title} 试听范围">
            <button type="button" data-mode="full" aria-pressed="true">整句</button>
            <button type="button" data-mode="frication" aria-pressed="false">清音附近</button>
            <button type="button" data-mode="voiced" aria-pressed="false">持续浊音</button>
          </div>
          <div class="pair">{''.join(tracks)}</div>
          <details><summary>听同句真人录音</summary>{original}</details>
          <details><summary>揭晓 A / B</summary><p>{v8} 是当前 V8。{answer} 限制了部分清音的高频。</p></details>
        </article>""")

    intro = "".join(player(label, full("rms_0007", name)) for label, name in (
        ("真人原声", "reference"), ("原声参数重合成", "resynthesis"), ("V8 从文字合成", "release"),
    ))
    markup = TEMPLATE.replace("<!--ladder-->", intro).replace("<!--pairs-->", "\n".join(cards))
    destination.write_text(markup, encoding="utf-8")


TEMPLATE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PyBotTTS · 英语电流感试听</title>
<style>
:root{color-scheme:light;--ink:#192d31;--muted:#4c6063;--line:#c9d2cb;--accent:#075c52;--paper:#f7f8f3}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.65 "Source Sans 3","Microsoft YaHei",system-ui,sans-serif}
main{max-width:810px;padding:clamp(24px,5vw,58px) 20px 64px;margin:auto}
h1,h2,h3,p{margin:0}h1{font-size:clamp(1.9rem,5vw,3rem);line-height:1.18;letter-spacing:-.035em}
h2{font-size:clamp(1.16rem,3vw,1.5rem)}h3{font-size:1.12rem;letter-spacing:.04em}
header p,.note,details p{color:var(--muted)}header p{margin:.65rem 0 1.5rem}
section{margin-top:1.8rem}.card{border:1px solid var(--line);background:#fff;border-radius:14px;padding:clamp(15px,3vw,25px);margin-top:.9rem}
.intro{border-top:4px solid var(--accent)}.transcript{font:italic 1.15rem/1.5 "Spectral",Georgia,serif;margin:.35rem 0 .8rem}
.note{font-size:.93rem;margin:.28rem 0 .6rem}.player{display:grid;grid-template-columns:8.7rem minmax(0,1fr);align-items:center;gap:10px;margin:.45rem 0}
.player span{font-size:.92rem;font-weight:650}.pair .player{grid-template-columns:1.8rem minmax(0,1fr)}audio{width:100%;height:38px}
.modes{display:flex;gap:6px;flex-wrap:wrap;margin:.8rem 0}.modes button,.sequence{font:inherit;font-size:.92rem;padding:.33rem .85rem;border:1px solid #a8b9b2;background:#fff;color:var(--ink);border-radius:20px;cursor:pointer}
.sequence{color:var(--accent);border-color:var(--accent);margin-top:.5rem}.modes button[aria-pressed=true]{background:var(--accent);color:#fff;border-color:var(--accent)}
button:focus-visible,summary:focus-visible{outline:3px solid #de9e31;outline-offset:3px}
details{border-top:1px solid #e2e7e2;margin-top:.75rem;padding-top:.55rem;font-size:.93rem}summary{cursor:pointer;color:var(--accent)}details p{margin:.5rem 0}
@media(max-width:500px){.intro .player{grid-template-columns:1fr;gap:2px}.card{border-radius:10px}main{padding-left:12px;padding-right:12px}}
</style></head><body><main>
<header><h1>英语电流感试听</h1><p>沿用你听过的 RMS 和 BDL，先辨认那层声音，再比较清音的改动。</p></header>
<section class="card intro" aria-labelledby="locate"><h2 id="locate">用 RMS 定位电流声</h2>
<p class="transcript" lang="en">Gad, your letter came just in time.</p>
<p class="note">三段里留意同一种声响，尤其是句尾的 <i lang="en">time</i>。中间一段从真人录音提取音高、频谱和噪声比例，再交给声码器发声。</p>
<div id="ladder"><!--ladder--></div><button class="sequence" type="button">依次播放三段</button></section>
<section aria-labelledby="compare"><h2 id="compare">清音 A / B</h2>
<p class="note">A、B 的文本、时长和整句均方根电平一致。选取局部时会把同一小段播放三次，中间留有停顿。可以分别听电流感和辅音清晰度。</p>
<!--pairs--></section>
</main><script>
const players=Array.from(document.querySelectorAll('audio'));
let sequence=-1, sequenceToken=0;
const ladder=Array.from(document.querySelectorAll('#ladder audio'));
const sequenceButton=document.querySelector('.sequence');
function resetSequence(){sequenceToken++;sequence=-1;sequenceButton.textContent='依次播放三段';}
function pauseOthers(current){players.forEach(p=>{if(p!==current&&!p.paused)p.pause()});}
players.forEach(p=>p.addEventListener('play',()=>{
  pauseOthers(p);
  if(sequence!==-1 && ladder[sequence]!==p)resetSequence();
}));
function startSequenceTrack(index){
  sequence=index;const p=ladder[index];p.currentTime=0;pauseOthers(p);
  p.play().catch(resetSequence);
}
sequenceButton.addEventListener('click',()=>{
  if(sequence!==-1){ladder[sequence].pause();resetSequence();return}
  sequenceButton.textContent='停止连播';startSequenceTrack(0);
});
ladder.forEach((p,index)=>p.addEventListener('ended',()=>{
  if(sequence!==index)return;
  if(index+1===ladder.length){resetSequence();return}
  const token=sequenceToken;
  setTimeout(()=>{if(token===sequenceToken && sequence===index)startSequenceTrack(index+1)},280);
}));
document.querySelectorAll('.ab').forEach(card=>{
  const pair=Array.from(card.querySelectorAll('.pair audio'));
  pair.forEach(p=>p.dataset.full=p.getAttribute('src'));
  const buttons=Array.from(card.querySelectorAll('[data-mode]'));
  buttons.forEach(b=>b.addEventListener('click',()=>{
    if(b.getAttribute('aria-pressed')==='true')return;
    if(sequence!==-1){ladder[sequence].pause();resetSequence()}
    pauseOthers(null);
    buttons.forEach(x=>x.setAttribute('aria-pressed',String(x===b)));
    pair.forEach(p=>{p.src=p.dataset[b.dataset.mode];p.load()});
  }));
});
</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    build(args.data_dir, args.destination)

