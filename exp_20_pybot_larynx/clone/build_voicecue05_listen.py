"""Build the pure-text full-carrier unlock blind listening page (VOICE-CUE-05)."""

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
from exp_20_pybot_larynx.clone.build_bank01_oracle_listen import VISIBILITY_SCRIPT, card
from exp_20_pybot_larynx.clone.build_bdl_rms_enrollment_listen import REPO, SAMPLES, active_rms, wav_bytes

VERSION = "VOICE-CUE-05"
SOURCE = SAMPLES / "full_carrier_unlock_unseen"
PAGE = REPO / "docs" / "voice-cue-05.html"
SID = "b0427"
SPEAKERS = ("bdl", "rms")

VARLEN_SCRIPT = """
const pools=JSON.parse(document.querySelector('#sounds').textContent);
const references=[...document.querySelectorAll('audio')], controllers=[];
let ctx;
for(const cardEl of document.querySelectorAll('[data-row]')){
  const q=s=>cardEl.querySelector(s);
  const row=pools[Number(cardEl.dataset.row)];
  const buttons=[...cardEl.querySelectorAll('[data-track]')];
  const play=q('.play'),seek=q('.seek'),loop=q('.loop'),clock=q('output');
  let buffers, source=null, selected=0, offset=0, origin=0, generation=0, loading=false, looping=false;
  const duration=()=>row.samples[selected]/24000;
  seek.max=duration();
  function position(){
    const d=duration();
    if(!source)return Math.min(offset,d);
    const t=Math.max(0,ctx.currentTime-origin);
    return looping?(d>0?t%d:0):Math.min(t,d);
  }
  function paint(){
    const d=duration(), t=position();
    seek.max=d;seek.value=t;clock.textContent=t.toFixed(1)+' / '+d.toFixed(1)+' 秒';
    play.textContent=loading?'载入中':source?'暂停':'播放';
  }
  function stop(){
    offset=position();generation++;loading=false;
    if(source){source.onended=null;source.stop();source.disconnect();source=null;}
    paint();
  }
  function start(){
    const d=duration();
    if(offset>=d-.002)offset=0;
    const when=ctx.currentTime+.015;origin=when-offset;looping=loop.checked;
    const s=ctx.createBufferSource();
    s.buffer=buffers[selected];s.loop=looping;s.connect(ctx.destination);
    s.onended=()=>{if(source===s){source=null;offset=0;paint();}};
    source=s;s.start(when,offset);paint();
  }
  function move(t){const resume=Boolean(source);stop();offset=Math.max(0,Math.min(t,duration()));if(resume)start();else paint();}
  for(const [i,button] of buttons.entries())button.onclick=()=>{
    if(i===selected)return;
    const oldDur=duration(), oldPos=position(), wasPlaying=Boolean(source);
    if(source){source.onended=null;source.stop();source.disconnect();source=null;}
    selected=i;buttons.forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
    const newDur=duration();
    offset=oldDur>0?(oldPos/oldDur)*newDur:0;
    if(wasPlaying&&buffers)start();else paint();
  };
  seek.oninput=()=>move(Number(seek.value));loop.onchange=()=>move(position());
  play.onclick=async()=>{
    if(source||loading){stop();return;}
    controllers.forEach(c=>c.stop());references.forEach(a=>a.pause());
    const ticket=++generation;loading=true;paint();
    try{
      ctx??=new AudioContext();await ctx.resume();
      if(!buffers){
        buffers=row.pcm.map((encoded,j)=>{
          const bytes=Uint8Array.from(atob(encoded),c=>c.charCodeAt(0));
          const n=row.samples[j];
          if(bytes.length!==n*2)throw Error('PCM length');
          const view=new DataView(bytes.buffer),b=ctx.createBuffer(1,n,24000),v=b.getChannelData(0);
          for(let k=0;k<v.length;k++)v[k]=view.getInt16(k*2,true)/32768;
          return b;
        });
      }
      if(generation!==ticket)return;
      loading=false;start();
    }catch(e){if(generation===ticket){stop();q('.err').textContent='音频未能播放，请用新版浏览器打开。';}}
  };
  controllers.push({stop,tick:()=>{if(source)paint();}});paint();
}
references.forEach(a=>a.addEventListener('play',()=>{controllers.forEach(c=>c.stop());references.forEach(b=>{if(b!==a)b.pause();});}));
function tick(){controllers.forEach(c=>c.tick());requestAnimationFrame(tick);}requestAnimationFrame(tick);
document.querySelector('#collect').onclick=async()=>{
  const lines=[document.querySelector('main').dataset.version];
  for(const [i,cardEl] of [...document.querySelectorAll('[data-row]')].entries()){
    const fields=[...cardEl.querySelectorAll('select,textarea')].filter(f=>f.value.trim()).map(f=>f.dataset.label+' '+f.value.trim());
    if(fields.length)lines.push('第 '+(i+1)+' 组 · '+fields.join('；'));
  }
  const summary=document.querySelector('#summary'),status=document.querySelector('#status');
  if(lines.length===1){summary.hidden=true;status.textContent='暂时没有填写的判断。';return;}
  summary.textContent=lines.join('\\n');summary.hidden=false;
  try{await navigator.clipboard.writeText(summary.textContent);status.textContent='已复制。';}
  catch(e){status.textContent='可以选中下方文字复制。';}
};
"""


def pairs():
    specs = (
        ("bdl", ("prod_base", "full_unlock")),
        ("rms", ("prod_base", "full_unlock")),
        ("bdl", ("full_unlock", "c0")),
    )
    rows = []
    for idx, (speaker, candidates) in enumerate(specs, 1):
        ordered = sorted(
            candidates,
            key=lambda mode: hashlib.sha256(f"{VERSION}/{idx}/{SID}/{speaker}/{mode}".encode()).digest(),
        )
        rows.append((SID, speaker, ordered))
    return rows


def build():
    sentences = text_rows(FRESH / "frozen_texts.json")
    sentences.update(text_rows(SAMPLES / "voicecue_unseen" / "protocol.json"))
    assert sentences[SID].casefold() != sentences[REF_ID].casefold()

    waves = {
        (REF_ID, s, "recorded"): read_unit_level(FRESH / "recordings" / f"{s}_{REF_ID}.wav", reference=True)
        for s in SPEAKERS
    }
    for s in SPEAKERS:
        for mode in ("prod_base", "full_unlock", "c0", "recorded"):
            waves[SID, s, mode] = read_unit_level(SOURCE / f"{SID}_{s}_{mode}.wav")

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
    for index, (sid, speaker, modes) in enumerate(pairs()):
        a, b = [pcm[sid, speaker, m] for m in modes]
        assert not np.array_equal(a, b)
        pools.append(dict(samples=[len(a), len(b)], pcm=[encode(v.tobytes()) for v in (a, b)]))
        cards.append(card(index, sentences[sid]))

    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>解锁语速与非周期性 · {VERSION}</title><style>{STYLE}
details>summary{{cursor:pointer;color:var(--accent);font-weight:650;padding:.6em 0}}.lean{{margin-top:.6em}}h3{{font-weight:500;margin:.2em 0 .7em}}
details>section:first-of-type{{margin-top:2px}}.voices{{margin-top:12px}} .collect{{margin:14px 0}}[hidden]{{display:none!important}}</style>
<main data-version="{VERSION}"><h1>全载体纯文本解锁对比（未见句 {SID}）</h1>
<p>先听两位真人参考，再依次比较三组同句录音的 A 与 B。本页各组 A/B 时长不同，切换时按进度比例跳转。所有选项都可跳过。</p>
<section><h2>真人参考</h2><blockquote lang="en">{escape(sentences[REF_ID])}</blockquote><div class="refs">{references}</div></section>
{cards[0]}{cards[1]}{cards[2]}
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
        for i, (sid, speaker, modes) in enumerate(pairs(), 1):
            print(f"{VERSION} {i} {sid} {speaker} | A {modes[0]} | B {modes[1]}")
    else:
        build()
