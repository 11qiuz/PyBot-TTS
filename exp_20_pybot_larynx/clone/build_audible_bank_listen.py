"""Build the offline blind listening page. Use --key to inspect the assignments."""

import argparse
import base64
import hashlib
import json
from html import escape

import numpy as np

from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.build_bdl_rms_enrollment_listen import (
    REPO, SAMPLES, active_rms, wav_bytes,
)


VERSION = "BANK-01"
PAGE = REPO / "docs" / "audible-bank-listen.html"
FRESH = SAMPLES / "arctic_fresh_texts"
WAVS = SAMPLES / "audible_bank_residual"
FOLLOWUP = SAMPLES / "audible_bank_transfer"
REF_ID = "b0364"
SAME = "b0312"
TRANSFER = "b0303"


def ordering(token):
    return hashlib.sha256(f"{VERSION}/{token}".encode()).digest()


def trials(rms_check):
    trials = []
    for method in sorted(("base", "new"), key=lambda m: ordering(f"group/{m}")):
        trials.append((SAME, [f"{method}_{bank}bank_bdltarget" for bank in ("bdl", "rms")]))
    trials.append((TRANSFER, [f"{method}_rmsbank_bdltarget" for method in ("base", "new")]))
    trials.append((rms_check, [f"{method}_rmsbank_rmstarget" for method in ("base", "new")]))
    rows = []
    for number, (sid, alternatives) in enumerate(trials, 1):
        a, b = sorted(alternatives, key=lambda name: ordering(f"order/{number}/{name}"))
        x = ordering(f"x/{number}")[0] % 2
        rows.append((sid, a, b, x))
    return rows


STYLE = """
:root{color-scheme:light;--ink:#172d32;--muted:#455d62;--line:#c5d1cd;--accent:#175957}
*{box-sizing:border-box}body{margin:0;background:#f5f7f3;color:var(--ink);font:16px/1.55 "Source Sans 3","Microsoft YaHei",sans-serif}
main{max-width:820px;margin:auto;padding:28px 16px 44px}h1{font-size:clamp(1.6rem,4vw,2.2rem)}
h1,h2,p,blockquote{margin:.3em 0}h2{font-size:1.2rem}p,small{color:var(--muted)}section{background:white;border:1px solid var(--line);border-radius:10px;padding:16px;margin:16px 0}
blockquote{font:1.12rem/1.5 "Spectral",Georgia,serif;margin:6px 0 12px}.refs,.voices{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px 18px}
audio{display:block;width:100%;margin-top:4px}.transport,.choices{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
button,select,textarea{font:inherit;color:inherit}button,select{border:1px solid #9cada9;background:white;border-radius:6px;padding:5px 12px}
button{cursor:pointer}button[aria-pressed=true],.play{background:var(--accent);color:white;border-color:var(--accent)}
button:focus-visible,input:focus-visible,select:focus-visible,textarea:focus-visible{outline:3px solid #ac5c08;outline-offset:2px}
.play{min-width:4em}.choices{margin:10px 0}.seek{flex:1;min-width:85px;max-width:230px;accent-color:var(--accent)}
output{font-variant-numeric:tabular-nums;font-size:.85rem}.guess{margin:13px 0 8px}label{display:block}.voices select,.guess select{margin-left:5px}
textarea{width:100%;min-height:45px;border:1px solid var(--line);border-radius:6px;padding:5px;resize:vertical}.notes{margin-top:10px}
.err{color:#ad3826}.err:empty{display:none}#summary{white-space:pre-wrap;background:#fff;padding:12px;border:1px solid var(--line);border-radius:6px}
@media(max-width:520px){.refs,.voices{grid-template-columns:1fr}.guess select{display:block;margin:4px 0}main{padding:12px}section{padding:13px}.transport{gap:5px}}
"""


SCRIPT = """
const pools=JSON.parse(document.querySelector('#sounds').textContent);
const references=[...document.querySelectorAll('audio')], controllers=[];
let ctx;
for(const card of document.querySelectorAll('[data-row]')){
  const q=s=>card.querySelector(s);
  const row=pools[Number(card.dataset.row)];
  const buttons=[...card.querySelectorAll('[data-track]')];
  const play=q('.play'),seek=q('.seek'),loop=q('.loop'),clock=q('output');
  const duration=row.samples/24000, mapping=[0,1,row.x];
  seek.max=duration;
  let buffers, sources=[], gains=[], selected=0, offset=0, origin=0, generation=0, loading=false, looping=false;
  function position(){
    if(!sources.length)return offset;
    const t=Math.max(0,ctx.currentTime-origin);
    return looping?t%duration:Math.min(t,duration);
  }
  function paint(){
    const t=position();seek.value=t;clock.textContent=t.toFixed(1)+' / '+duration.toFixed(1)+' 秒';
    play.textContent=loading?'载入中':sources.length?'暂停':'播放';
  }
  function stop(){
    offset=position();generation++;loading=false;
    for(const source of sources){source.onended=null;source.stop();source.disconnect();}
    for(const gain of gains)gain.disconnect();
    sources=[];gains=[];paint();
  }
  function start(){
    if(offset>=duration-.002)offset=0;
    const when=ctx.currentTime+.015;origin=when-offset;looping=loop.checked;
    for(const [i,buffer] of buffers.entries()){
      const source=ctx.createBufferSource(),gain=ctx.createGain();
      source.buffer=buffer;source.loop=looping;gain.gain.value=Number(i===mapping[selected]);
      source.connect(gain).connect(ctx.destination);source.start(when,offset);sources.push(source);gains.push(gain);
    }
    sources[0].onended=()=>{stop();offset=0;paint();};paint();
  }
  function move(t){const resume=sources.length>0;stop();offset=t;if(resume)start();else paint();}
  for(const [i,button] of buttons.entries())button.onclick=()=>{
    selected=i;buttons.forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
    if(!gains.length)return;
    const t=ctx.currentTime;
    gains.forEach((g,j)=>{
      const p=g.gain;
      if(p.cancelAndHoldAtTime)p.cancelAndHoldAtTime(t);
      else{const current=p.value;p.cancelScheduledValues(t);p.setValueAtTime(current,t);}
      p.linearRampToValueAtTime(Number(j===mapping[i]),t+.01);
    });
  };
  seek.oninput=()=>move(Number(seek.value));loop.onchange=()=>move(position());
  play.onclick=async()=>{
    if(sources.length||loading){stop();return;}
    controllers.forEach(c=>c.stop());references.forEach(a=>a.pause());
    const ticket=++generation;loading=true;paint();
    try{
      ctx??=new AudioContext();await ctx.resume();
      if(!buffers){
        buffers=row.pcm.map(encoded=>{
          const bytes=Uint8Array.from(atob(encoded),c=>c.charCodeAt(0));
          if(bytes.length!==row.samples*2)throw Error('PCM length');
          const view=new DataView(bytes.buffer),b=ctx.createBuffer(1,row.samples,24000),v=b.getChannelData(0);
          for(let j=0;j<v.length;j++)v[j]=view.getInt16(j*2,true)/32768;
          return b;
        });
      }
      if(generation!==ticket)return;
      loading=false;start();
    }catch(e){if(generation===ticket){stop();q('.err').textContent='音频未能播放，请用新版浏览器打开。';}}
  };
  controllers.push({stop,tick:()=>{if(sources.length)paint();}});paint();
}
references.forEach(a=>a.addEventListener('play',()=>{controllers.forEach(c=>c.stop());references.forEach(b=>{if(b!==a)b.pause();});}));
function tick(){controllers.forEach(c=>c.tick());requestAnimationFrame(tick);}requestAnimationFrame(tick);
document.querySelector('#collect').onclick=async()=>{
  const lines=[document.querySelector('main').dataset.version];
  for(const [i,card] of [...document.querySelectorAll('[data-row]')].entries()){
    const fields=[...card.querySelectorAll('select,textarea')].filter(f=>f.value.trim()).map(f=>f.dataset.label+' '+f.value.trim());
    if(fields.length)lines.push('第 '+(i+1)+' 组 · '+fields.join('；'));
  }
  const summary=document.querySelector('#summary'),status=document.querySelector('#status');
  if(lines.length===1){summary.hidden=true;status.textContent='暂时没有填写的判断。';return;}
  summary.textContent=lines.join('\\n');summary.hidden=false;
  try{await navigator.clipboard.writeText(summary.textContent);status.textContent='已复制。';}
  catch(e){status.textContent='可以选中下方文字复制。';}
};
"""


def select(label, options):
    choices = '<option value="">跳过</option>' + "".join(f"<option>{escape(v)}</option>" for v in options)
    return f'<label>{label}<select data-label="{label}">{choices}</select></label>'


def render_card(i, text):
    voices = ("BDL", "RMS", "两人都不像", "拿不准")
    buttons = "".join(f'<button data-track="{k}" aria-pressed="{str(k == "A").lower()}">{k}</button>' for k in "ABX")
    suffix = "（可选加听）" if i == 3 else ""
    return f"""<section data-row="{i}"><h2>第 {i + 1} 组{suffix}</h2><blockquote lang="en">{escape(text)}</blockquote>
    <div class="choices" role="group" aria-label="切换录音">{buttons}</div>
    <div class="transport"><button class="play">播放</button><input class="seek" type="range" min="0" value="0" step=".01" aria-label="播放位置">
    <output></output><label><input type="checkbox" class="loop" checked> 循环</label></div><p role="status" class="err"></p>
    <div class="guess">{select("X 听起来和哪段一样？", ("A", "B", "A、B 听不出差别", "拿不准"))}</div>
    <div class="voices">{select("A 的音色更像谁？", voices)}{select("B 的音色更像谁？", voices)}</div>
    <label class="notes">听到差别的位置或特点（可选）<textarea data-label="备注"></textarea></label></section>"""


def read_unit_level(path, reference=False):
    wave = data.read_wav_24k(path).astype(float)
    if reference:
        wave = data.active_region(wave)
    return wave / active_rms(wave)


def text_rows(path):
    return {r["sentence"]: r["text"] for r in json.loads(path.read_text("utf8"))["rows"]}


def rms_row():
    return json.loads((FOLLOWUP / "protocol.json").read_text("utf8"))["rows"][0]


def encode(data):
    return base64.b64encode(data).decode("ascii")


def build():
    sentences = text_rows(FRESH / "frozen_texts.json")
    sentences.update(text_rows(SAMPLES / "timbre_coupling_exemplar" / "protocol.json"))
    row = rms_row()
    rms_id = row["sentence"]
    sentences[rms_id] = row["text"]
    assert len({sentences[sid].casefold() for sid in (SAME, TRANSFER, REF_ID, rms_id)}) == 4
    plan = trials(rms_id)
    waves = {label: read_unit_level(FRESH / "recordings" / f"{label}_{REF_ID}.wav", reference=True)
             for label in ("bdl", "rms")}
    for sid, a, b, _ in plan:
        folder = FOLLOWUP if sid == rms_id else WAVS
        for name in (a, b):
            waves[sid, name] = read_unit_level(folder / f"{sid}_{name}.wav")
        if len(waves[sid, a]) != len(waves[sid, b]):
            raise ValueError(f"Unaligned pair for {sid}")
    level = min(10**(-21/20), .88 / max(np.max(np.abs(w)) for w in waves.values()))
    pcm = {k: np.rint(w * level * 32767).astype("<i2") for k, w in waves.items()}
    for w in pcm.values():
        assert abs(20*np.log10(active_rms(w.astype(float)/32767)/level)) < .03
    groups = [{"samples": len(pcm[sid, a]), "x": x, "pcm": [encode(pcm[sid, k].tobytes()) for k in (a, b)]}
              for sid, a, b, x in plan]
    refs = "".join(f'<label>{s.upper()}<audio controls preload="none" src="data:audio/wav;base64,{encode(wav_bytes(pcm[s]))}"></audio></label>'
                   for s in ("bdl", "rms"))
    cards = "".join(render_card(i, sentences[sid]) for i, (sid, _, _, _) in enumerate(plan))
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>音色盲听 · {VERSION}</title><style>{STYLE}</style><main data-version="{VERSION}"><h1>音色盲听</h1>
    <p>先听两位真人，再听每组的 A 和 B。X 是其中一段的重复。播放时点 A、B、X，会从相同位置继续。每组单独编号，所有问题都可以跳过。</p>
    <section><h2>两位真人读另一句话</h2><blockquote lang="en">{escape(sentences[REF_ID])}</blockquote><div class="refs">{refs}</div></section>
    {cards}<button id="collect">复制已填的判断</button> <span role="status" id="status"></span><p id="summary" hidden></p>
    </main><script type="application/json" id="sounds">{json.dumps(groups, separators=(',', ':'))}</script><script>{SCRIPT}</script></html>"""
    PAGE.write_bytes(html.encode("utf8"))
    print(f"{PAGE.name}: {len(plan)} pairs, active RMS {20*np.log10(level):.2f} dBFS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", action="store_true", help="show the blind key only")
    if parser.parse_args().key:
        for i, (sid, a, b, x) in enumerate(trials(rms_row()["sentence"]), 1):
            print(f"{VERSION} {i} {sid} | A {a} | B {b} | X {'AB'[x]}")
    else:
        build()
