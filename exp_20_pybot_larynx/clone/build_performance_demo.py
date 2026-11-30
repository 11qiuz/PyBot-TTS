"""Build an offline listening page from a manifest and its original WAV files."""
from __future__ import annotations

import argparse
import base64
from html import escape
from io import BytesIO
import json
from math import prod
from pathlib import Path

import numpy as np
from scipy.io import wavfile


def highlighted_words(text, words):
    cursor = 0
    parts = []
    for word in words or []:
        token = word["text"]
        if not token:
            continue
        start = text.find(token, cursor)
        if start < 0:
            raise ValueError(f"Word {token!r} not found in sentence order")
        parts.append([text[cursor:start], False])
        parts.append([token, bool(word.get("focus", False))])
        cursor = start + len(token)
    parts.append([text[cursor:], False])
    return [part for part in parts if part[0]]


def load_audio(path):
    data = path.read_bytes()
    rate, signal = wavfile.read(BytesIO(data))
    if not rate or not signal.size:
        raise ValueError(f"Empty audio file: {path}")
    samples = signal.astype(np.float64)
    if signal.dtype.kind == "u":
        midpoint = (np.iinfo(signal.dtype).max + 1) / 2
        samples = (samples - midpoint) / midpoint
    elif signal.dtype.kind == "i":
        samples /= float(-int(np.iinfo(signal.dtype).min))
    if not np.isfinite(samples).all():
        raise ValueError(f"Nonfinite samples: {path}")
    amplitude = np.abs(samples)
    if amplitude.ndim > 1:
        amplitude = amplitude.max(axis=1)
    bins = np.linspace(0, len(samples), min(len(samples), 192) + 1, dtype=int)
    peaks = np.maximum.reduceat(amplitude, bins[:-1])
    return {
        "wav": "data:audio/wav;base64," + base64.b64encode(data).decode("ascii"),
        "filename": path.name,
        "duration": len(samples) / rate,
        "peaks": np.round(peaks, 5).tolist(),
    }


def build(source_dir: str | Path, dest: str | Path) -> Path:
    folder = Path(source_dir).resolve()
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8-sig"))
    sentence = manifest["text"]
    axes = manifest.get("axes", [])
    items = []
    for row in manifest["versions"]:
        path = (folder / row["wav"]).resolve()
        path.relative_to(folder)
        items.append({
            "id": row["id"], "label": row["label"], "description": row.get("description", ""),
            "choices": row.get("choices", {}),
            "words": highlighted_words(sentence, row.get("words")), **load_audio(path),
        })
    if not items or len({v["id"] for v in items}) != len(items):
        raise ValueError("The manifest must include versions with unique IDs")
    if axes:
        axis_ids = [a["id"] for a in axes]
        options = [[o["id"] for o in a["options"]] for a in axes]
        if len(set(axis_ids)) != len(axes) or any(not opts or len(set(opts)) != len(opts) for opts in options):
            raise ValueError("Provide unique axes and nonempty, unique option IDs")
        seen = set()
        for item in items:
            choices = item["choices"]
            if set(choices) != set(axis_ids):
                raise ValueError(f"Missing or extra axes for version {item['id']}")
            key = tuple(choices[axis] for axis in axis_ids)
            if key in seen or any(value not in allowed for value, allowed in zip(key, options)):
                raise ValueError(f"Duplicate or unrecognized combination for version {item['id']}")
            seen.add(key)
        if len(seen) != prod(map(len, options)):
            raise ValueError("Every combination of axes must have its own audio version")
    count = {2: "两", 3: "三", 4: "四"}.get(len(items), str(len(items)))
    title = "台词演绎台" if axes else f"同一句，{count}种读法"
    speaker = manifest.get("speaker")
    category = f"{speaker}声线 · {len(items)} 种读法" if speaker else "语音演示"
    payload = json.dumps({"axes": axes, "versions": items}, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    output = Path(dest)
    output.parent.mkdir(parents=True, exist_ok=True)
    html = PAGE.replace("__TITLE__", title).replace("__CATEGORY__", escape(category))
    html = html.replace("__INITIAL_TEXT__", escape(sentence))
    output.write_text(html.replace("__TRACKS__", payload), encoding="utf-8")
    return output


PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light"><title>__TITLE__ · PyBotTTS</title>
<style>
:root{font-family:"Instrument Sans","Microsoft YaHei","PingFang SC",sans-serif;color:#252c23;background:#f4f1e8;font-synthesis:none}
*{box-sizing:border-box}body{margin:0}main{width:min(100% - 36px,840px);margin:0 auto;padding:clamp(20px,4vw,55px) 0}
header{border-top:3px solid #25382d;padding-top:11px;display:flex;align-items:center;justify-content:space-between;gap:1em}
.brand{font-family:"IBM Plex Mono",Consolas,monospace;font-size:.91rem;font-weight:700;letter-spacing:.02em;color:#304636}
.category{font-size:.82rem;color:#566252}h1{font-size:clamp(1.8rem,5vw,3.35rem);line-height:1.19;letter-spacing:-.055em;margin:clamp(24px,5vw,44px) 0 21px}
.studio{background:#182d27;color:#f6f1dc;border-radius:14px;padding:clamp(19px,4vw,37px)}
.reading{display:flex;align-items:center;gap:.65em;color:#d4e3d2;font-size:.87rem}
.reading::before{content:"";width:9px;height:9px;border-radius:50%;background:#e7ba75}
.sentence{font-size:clamp(1.7rem,5vw,3rem);font-weight:650;line-height:1.55;letter-spacing:-.035em;margin:18px 0 22px;overflow-wrap:anywhere}
mark{background:transparent;color:#ffd185;text-decoration:underline;text-underline-offset:.21em;text-decoration-thickness:.075em}
.transport{border-top:1px solid #486256;padding-top:19px;display:flex;gap:15px;align-items:center}
button{font:inherit;cursor:pointer}#play{min-width:6em;padding:10px 14px;border:0;border-radius:8px;font-weight:650;background:#f4cf8b;color:#203127;white-space:nowrap}
#play:hover{background:#ffde9c}.timeline{height:44px;position:relative;flex:1;min-width:40px}
canvas,.timeline input{position:absolute;inset:0;width:100%;height:100%}.timeline input{margin:0;opacity:0;cursor:pointer}
.timeline:focus-within{outline:2px solid #f4cf8b;outline-offset:3px;border-radius:3px}
.clock{font: .83rem/1.1 "IBM Plex Mono",Consolas,monospace;font-variant-numeric:tabular-nums;letter-spacing:-.05em;white-space:nowrap}
.choices{margin-top:22px;display:grid;gap:8px}.choice{width:100%;text-align:left;display:grid;grid-template-columns:auto 1fr auto;gap:14px;align-items:center;
background:#faf8f0;color:#243326;border:1px solid #c8cabe;border-radius:9px;padding:13px 17px}
.choice:hover{border-color:#66816b}.choice[aria-pressed=true]{background:#e6eddd;border-color:#4c654d}
.disc{width:26px;height:26px;display:grid;place-items:center;border:1px solid #a7b29e;border-radius:50%;font-size:.61rem;color:#52684f}
.choice[aria-pressed=true] .disc{background:#32533c;border-color:#32533c;color:#fff}
.choice strong,.choice small{display:block}.choice strong{font-size:1rem;margin:0 0 .16rem}.choice small{color:#4c5b4c;font-size:.85rem;line-height:1.45}
.duration{font:.81rem "IBM Plex Mono",Consolas,monospace;color:#5b6958}.footer{margin-top:13px;display:flex;justify-content:space-between;align-items:baseline;gap:1rem}
.footer a{color:#36563f;text-underline-offset:.2em;font-size:.88rem}.footer small{font-size:.78rem;color:#596556}
.axis{display:flex;align-items:baseline;padding:13px 0;gap:17px;border:0;border-bottom:1px solid #ccd0c3}
.axis-name{min-width:6em;flex:none;color:#344738;font-size:.95rem;font-weight:650}
.options{display:flex;gap:7px;flex-wrap:wrap}.option{font-size:.94rem;border:1px solid #bbc3b4;background:#faf9f1;border-radius:7px;padding:9px 13px;color:#334739}
.option:hover{border-color:#58755e}.option[aria-pressed=true]{background:#315440;color:white;border-color:#315440}
.current-desc{color:#becdbf;font-size:.89rem;margin:-10px 0 17px;line-height:1.45}.current-desc:empty{display:none}
.error{color:#ffd6b1;font-size:.87rem}.error:empty{display:none}
button:focus-visible,a:focus-visible{outline:3px solid #b66c26;outline-offset:3px}
@media(max-width:460px){.studio{padding:18px 15px}.transport{gap:9px}.clock{font-size:.72rem}.choice{padding:12px;gap:10px}.sentence{margin:17px 0}.footer{flex-wrap:wrap}}
</style></head><body><main>
<header><span class="brand" lang="en">PyBotTTS</span><span class="category">__CATEGORY__</span></header>
<h1>__TITLE__</h1>
<section class="studio" aria-label="播放器"><div class="reading" id="reading" aria-live="polite"></div>
<p class="sentence" id="sentence">__INITIAL_TEXT__</p>
<p class="current-desc" id="description"></p>
<div class="transport"><button type="button" id="play" aria-label="播放当前读法">播放</button>
<div class="timeline"><canvas id="wave" aria-hidden="true"></canvas><input id="seek" type="range" min="0" max="1" step="0.05" value="0" aria-label="播放位置"></div>
<span class="clock" id="clock"></span></div><p class="error" id="error" role="status"></p><audio id="audio" preload="metadata"></audio></section>
<section class="choices" id="choices" aria-label="选择读法"></section>
<div class="footer"><small>点选读法即可试听</small><a id="download">下载当前读法 WAV</a></div>
<noscript><p>请启用 JavaScript 以试听本页的录音。</p></noscript></main>
<script type="application/json" id="data">__TRACKS__</script>
<script>
const {axes,versions:items}=JSON.parse(document.getElementById('data').textContent);
const el=id=>document.getElementById(id);
const audio=el('audio'),canvas=el('wave'),seek=el('seek'),play=el('play');
const peak=Math.max(0.001,...items.flatMap(v=>v.peaks));
let current=0,frame=0;
function draw(){
  const w=canvas.clientWidth,h=canvas.clientHeight,dpr=window.devicePixelRatio||1;
  if(!w||!h)return;
  if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){
    canvas.width=Math.round(w*dpr); canvas.height=Math.round(h*dpr);
  }
  const ctx=canvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
  const vals=items[current].peaks,n=Math.max(1,Math.min(vals.length,Math.floor(w/3)));
  const position=Math.min(1,audio.currentTime/items[current].duration),spacing=w/n;
  for(let i=0;i<n;i++){
    const a=Math.floor(i*vals.length/n),b=Math.floor((i+1)*vals.length/n);
    const amp=Math.max(...vals.slice(a,b))/peak,bar=Math.max(2,amp*(h-5));
    ctx.fillStyle=(i+.5)/n<position?'#f0c783':'#89a994';
    ctx.fillRect(i*spacing,(h-bar)/2,Math.max(1,spacing-1),bar);
  }
  ctx.fillStyle='#fff0ca';ctx.fillRect(Math.min(w-1,position*w),1,1.5,h-2);
}
function update(){
  seek.value=audio.currentTime;
  seek.setAttribute('aria-valuetext',audio.currentTime.toFixed(1)+' 秒');
  el('clock').textContent=audio.currentTime.toFixed(1)+' / '+items[current].duration.toFixed(1)+' s';
  play.textContent=audio.paused?'播放':'暂停';play.setAttribute('aria-label',play.textContent+'当前读法');draw();
}
function tick(){update();frame=audio.paused?0:requestAnimationFrame(tick)}
function startPlayback(){
  el('error').textContent='';
  audio.play().catch(err=>{if(err.name!=='AbortError')el('error').textContent='无法播放，可下载 WAV 收听。';update()});
}
const buttons=[],axisButtons=[];
function buildChoices(){
  if(axes.length){
    for(const axis of axes){
      const row=document.createElement('div');row.className='axis';row.setAttribute('role','group');row.setAttribute('aria-label',axis.label);
      const label=document.createElement('span');label.className='axis-name';label.textContent=axis.label;
      const options=document.createElement('div');options.className='options';row.append(label,options);
      for(const option of axis.options){
        const b=document.createElement('button');b.type='button';b.className='option';b.textContent=option.label;
        b.addEventListener('click',()=>{
          const choices={...items[current].choices,[axis.id]:option.id};
          const index=items.findIndex(v=>axes.every(a=>v.choices[a.id]===choices[a.id]));
          select(index);startPlayback();
        });
        axisButtons.push({b,axis:axis.id,value:option.id});options.append(b);
      }
      el('choices').append(row);
    }
    return;
  }
  for(const [index,item] of items.entries()){
  const button=document.createElement('button');button.type='button';button.className='choice';
  const icon=document.createElement('span');icon.className='disc';icon.textContent='▶';icon.setAttribute('aria-hidden','true');
  const info=document.createElement('span'),label=document.createElement('strong'),desc=document.createElement('small');
  label.textContent=item.label;desc.textContent=item.description;info.append(label,desc);
  const dur=document.createElement('span');dur.className='duration';dur.textContent=item.duration.toFixed(1)+' s';dur.setAttribute('aria-hidden','true');
  button.append(icon,info,dur);button.addEventListener('click',()=>{select(index);startPlayback()});
  el('choices').append(button);buttons.push(button);
  }
}
function select(i){
  audio.pause();if(frame){cancelAnimationFrame(frame);frame=0}
  current=i;const v=items[i];audio.src=v.wav;audio.load();seek.max=v.duration;
  el('description').textContent=axes.length?v.description:'';
  el('reading').textContent=v.label;el('sentence').replaceChildren(...v.words.map(([text,focus])=>{
    const node=document.createElement(focus?'mark':'span');node.textContent=text;return node;
  }));
  const file=el('download');file.href=v.wav;file.download=v.filename;
  buttons.forEach((button,j)=>button.setAttribute('aria-pressed',String(i===j)));
  axisButtons.forEach(({b,axis,value})=>b.setAttribute('aria-pressed',String(v.choices[axis]===value)));update();
}
play.addEventListener('click',()=>{if(audio.paused){if(audio.ended)audio.currentTime=0;startPlayback()}else audio.pause()});
seek.addEventListener('input',()=>{if(audio.readyState)audio.currentTime=Number(seek.value);update()});
audio.addEventListener('play',()=>{if(!frame)tick()});
['pause','ended','loadedmetadata','timeupdate'].forEach(ev=>audio.addEventListener(ev,update));
window.addEventListener('resize',draw);buildChoices();
select(axes.length?items.findIndex(v=>axes.every(a=>v.choices[a.id]===a.options[0].id)):0);
</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    print(build(args.source_dir, args.dest))
