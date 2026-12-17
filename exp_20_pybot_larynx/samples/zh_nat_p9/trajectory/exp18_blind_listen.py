"""Build a self-contained, balanced, local-only 3-way blind listening page:
   ref9 (zh_p9_clone) vs exp17_event (prior prototype) vs exp18_final (new candidate)

Dev-only speakers (welt, ssb0073, ssb0005, sparkle) and dev prompts
(12 unseen CONVERSATION16 + 4 FRESH12, including hard diagnostic sentences).
Strictly excludes heldout speakers, BZNSYP heldout 20, and ZH_R1_20.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import random
import sys
from pathlib import Path

import soundfile as sf

ROOT_REPO = Path(r"D:\ZaWu\PyBotTTS\PyBot-TTS")
R = ROOT_REPO / "exp_20_pybot_larynx" / "samples" / "zh_nat_p9" / "trajectory"
for p in [str(R), r"D:\ZaWu\PyBotTTS\.venvs\pybot-eval-site", str(ROOT_REPO), str(ROOT_REPO / "legacy")]:
    if p not in sys.path:
        sys.path.insert(0, p)

os.chdir(ROOT_REPO)

from tools.naturalness.zh_nat_p6_bank import _read_24k_pcm
from tools.naturalness.zh_p9_phase2c_eval import _references, _speakers
from tools.naturalness.zh_p9_trajectory_eval import CONVERSATION
import exp17_fresh as fr

SR = 24000


def _uri(path: Path, max_sec: float | None = None) -> str:
    samples, _ = _read_24k_pcm(path)
    if max_sec is not None:
        samples = samples[: int(max_sec * SR)]
    buf = io.BytesIO()
    sf.write(buf, samples, SR, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PyBot-Clone · exp18 三方盲听评测</title>
<style>
*{box-sizing:border-box}
:root{
  --teal:#0f766e;--teal-soft:#e6f4f1;--ink:#132a28;--muted:#526b68;
  --line:#d5e2df;--bg:#f3f6f5;--card:#ffffff;--accent:#d97706;
}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 "Microsoft YaHei","PingFang SC",system-ui,sans-serif}
main{margin:0 auto;max-width:920px;padding:22px 18px 56px}
header{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:8px}
header i{color:var(--teal);font:700 15px/1.4 Consolas,monospace;letter-spacing:.8px}
small{font-size:13px;color:var(--muted)}
h1{font-size:24px;margin:4px 0 6px}
.sub{margin:0 0 14px;color:var(--muted);font-size:14px}
nav{display:grid;grid-template-columns:repeat(16,1fr);gap:5px;margin:14px 0 18px}
nav button{padding:2px 0;font:13px Consolas,monospace;min-height:32px;border-radius:7px}
nav .filled{background:#cbe9e2;border-color:#8bc7b8;color:#0b4f4a;font-weight:600}
nav [aria-current=true]{outline:2px solid var(--teal);outline-offset:1px}
article{border:1px solid var(--line);border-radius:16px;background:var(--card);padding:22px 24px;box-shadow:0 2px 10px rgba(15,40,36,.04)}
.meta-bar{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px}
.badge{display:inline-block;padding:2px 9px;border-radius:999px;background:var(--teal-soft);color:var(--teal);font-size:12px;font-weight:600}
h2{font-size:21px;line-height:1.55;margin:10px 0 16px;overflow-wrap:anywhere}
.players{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.player{background:#f4f8f7;border:1px solid #e1ece9;padding:10px 12px 8px;border-radius:12px;min-width:0;transition:border-color .15s}
.player.playing{border-color:var(--teal);background:#eaf5f2}
.player-head{display:flex;align-items:center;justify-content:space-between;margin-bottom:6px}
.player b{color:var(--teal);font-size:15px}
.kbd{font:11px Consolas,monospace;color:var(--muted);background:#fff;border:1px solid var(--line);border-radius:4px;padding:1px 5px}
audio{display:block;width:100%;height:40px}
.ref{display:flex;align-items:center;gap:12px;margin-top:12px;padding:8px 12px;background:#fafcfb;border:1px dashed #c8dad5;border-radius:10px}
.ref strong{font-size:13px;color:var(--muted);white-space:nowrap}
.ref audio{flex:1;min-width:0;height:36px}
.axes{margin-top:16px}
.row{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:12px 0;border-top:1px solid var(--line)}
.row-label{display:flex;flex-direction:column}
.row-label strong{font-size:15px}
.row-label span{font-size:12px;color:var(--muted)}
.choices{display:flex;gap:6px;flex-wrap:wrap}
button{color:var(--ink);border:1px solid #bed0cb;background:#fff;font:inherit;font-size:14px;min-height:38px;padding:6px 14px;cursor:pointer;border-radius:9px;transition:all .12s}
button:focus-visible{outline:3px solid #f59e0b}
button:hover:enabled{border-color:var(--teal);box-shadow:0 0 0 1px var(--teal)}
button[aria-pressed=true],.action{background:var(--teal);color:#fff;border-color:var(--teal)}
button:disabled{opacity:.48;cursor:default}
.choices button{min-width:68px}
.note-box{margin-top:12px;border-top:1px solid var(--line);padding-top:12px}
.note-box input{width:100%;padding:8px 12px;border:1px solid var(--line);border-radius:8px;font:inherit;font-size:14px;background:#fbfdfc}
.note-box input:focus{outline:2px solid var(--teal);border-color:var(--teal);background:#fff}
footer{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-top:16px;flex-wrap:wrap}
.foot-left,.foot-right{display:flex;gap:8px;flex-wrap:wrap}
#status{margin:10px 0 0;color:var(--muted);font-size:13px}
#result{margin-top:18px;border:2px solid var(--teal)}
#result h3{margin:0 0 10px;color:var(--teal);font-size:18px}
table{width:100%;border-collapse:collapse;font-size:14px;margin:10px 0}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}
th{background:#f2f7f6;color:var(--ink)}
.win{color:var(--teal);font-weight:700}
details{margin-top:12px}
summary{cursor:pointer;color:var(--teal);font-weight:600;font-size:14px}
@media(max-width:740px){
  .players{grid-template-columns:1fr}
  nav{grid-template-columns:repeat(8,1fr)}
  .row{flex-direction:column;align-items:stretch;gap:8px}
  .choices button{flex:1;min-width:0;padding:6px 8px}
}
</style>
<main>
<header><i>PYBOT-CLONE / EXP18 BLIND TEST</i><small id="progress"></small></header>
<nav aria-label="题目导航" id="steps"></nav>
<h1>中文零样本克隆 · 三方盲听评测</h1>
<p class="sub">每题包含 3 段随机乱序样本（A / B / C）及 1 段真人参考音。建议先盲听 A、B、C 评自然度、电声感与清晰度，再对比参考音评音色相似度。快捷键：<b>1/2/3</b> 播放 A/B/C，<b>R</b> 播放参考，<b>空格</b> 暂停。</p>

<article>
  <div class="meta-bar">
    <small id="number"></small>
    <span class="badge" id="tag"></span>
  </div>
  <h2 id="sentence"></h2>
  <div class="players">
    <div class="player" id="box-A"><div class="player-head"><b>样本 A</b><span class="kbd">1</span></div><audio id="A" controls></audio></div>
    <div class="player" id="box-B"><div class="player-head"><b>样本 B</b><span class="kbd">2</span></div><audio id="B" controls></audio></div>
    <div class="player" id="box-C"><div class="player-head"><b>样本 C</b><span class="kbd">3</span></div><audio id="C" controls></audio></div>
  </div>
  <div class="ref">
    <strong>真人参考 <span class="kbd">R</span></strong>
    <audio id="ref" controls></audio>
  </div>
  <div class="axes">
    <div class="row">
      <div class="row-label"><strong>1. 哪段整体最自然、最像真人说话？</strong><span>连读节奏、轻重起伏、不逐字念</span></div>
      <div class="choices" id="natural"></div>
    </div>
    <div class="row">
      <div class="row-label"><strong>2. 哪段嗡鸣与电声感最少？</strong><span>干净通透、无持续机械嗡声或电流感</span></div>
      <div class="choices" id="clean"></div>
    </div>
    <div class="row">
      <div class="row-label"><strong>3. 哪段发音最清晰准确？</strong><span>声母不糊、不吃字变音</span></div>
      <div class="choices" id="clarity"></div>
    </div>
    <div class="row">
      <div class="row-label"><strong>4. 哪段音色最像参考本人？</strong><span>对比上方真人参考音</span></div>
      <div class="choices" id="voice"></div>
    </div>
  </div>
  <div class="note-box">
    <input id="note" type="text" placeholder="可选备注（例如：A 句首略糊 / C 有电声感 / B 尾音自然）">
  </div>
</article>

<footer>
  <div class="foot-left">
    <button id="prev">上一题</button>
    <button id="reset">清空进度</button>
  </div>
  <div class="foot-right">
    <button id="save">导出 JSON 记录</button>
    <button id="next" class="action">下一题</button>
  </div>
</footer>
<p id="status">所有音频内嵌在本机页面，进度自动保存在浏览器。完成全部 16 题后可自动揭晓三方对应关系并汇总得分。</p>
<article id="result" hidden aria-live="polite"></article>
</main>

<script type="application/json" id="data">__DATA__</script>
<script>
const $=id=>document.getElementById(id);
const pack=JSON.parse($('data').textContent), rows=pack.rows, key='PyBot.Clone.Exp18.__VERSION__';
const axes=['natural','clean','clarity','voice'];
const axisNames={natural:'整体自然度',clean:'无嗡鸣/去电声',clarity:'发音清晰度',voice:'音色像本人'};
const sysNames={exp18_final:'exp18_final (新候选)',exp17_event:'exp17_event (上轮原型)',ref9:'ref9 (P9 独立包)'};
const sysOrder=['exp18_final','exp17_event','ref9'];
const audio=['A','B','C','ref'].map($);
let votes={}, revealed=false;
try{votes=JSON.parse(localStorage.getItem(key)||'{}')}catch{}
const done=j=>axes.every(ax=>votes[j]?.[ax]);
let i=Math.max(0,rows.findIndex((_,j)=>!done(j)));

function stopAll(except){
  audio.forEach(p=>{
    if(p!==except) p.pause();
    const box=$('box-'+p.id);
    if(box) box.classList.toggle('playing', p===except && !p.paused);
  });
}
audio.forEach(p=>{
  p.onplay=()=>stopAll(p);
  p.onpause=()=>{const box=$('box-'+p.id); if(box) box.classList.remove('playing');};
  p.onended=()=>{const box=$('box-'+p.id); if(box) box.classList.remove('playing');};
});

const tabs=rows.map((_,j)=>{
  const b=document.createElement('button');
  b.textContent=j+1;
  b.onclick=()=>show(j);
  $('steps').append(b);
  return b;
});

function persist(){
  try{localStorage.setItem(key,JSON.stringify(votes))}
  catch{$('status').textContent='浏览器无法自动保存，请随时点击「导出 JSON 记录」。'}
}

axes.forEach(ax=>{
  for(const val of ['A','B','C','tie']){
    const b=document.createElement('button');
    b.textContent=val==='tie'?'难分':val;
    b.value=val;
    b.onclick=()=>{
      votes[i]={...votes[i],[ax]:val};
      persist();
      update();
    };
    $(ax).append(b);
  }
});

$('note').oninput=e=>{
  votes[i]={...votes[i],note:e.target.value};
  persist();
};

function update(){
  let n=0;
  tabs.forEach((b,j)=>{
    b.setAttribute('aria-current',i===j);
    b.classList.toggle('filled',!!done(j));
    if(done(j)) n++;
  });
  $('progress').textContent='已完成 '+n+' / '+rows.length;
  axes.forEach(ax=>[...$(ax).children].forEach(b=>{
    b.setAttribute('aria-pressed',votes[i]?.[ax]===b.value);
    b.disabled=revealed;
  }));
  $('note').disabled=revealed;
  $('prev').disabled=!i;
  $('next').textContent=revealed
    ? (i===rows.length-1?'已揭晓':'下一题')
    : (n===rows.length?'完成并揭晓结果':(i===rows.length-1?'跳到未答题':'下一题'));
}

function show(j){
  i=j;
  const r=rows[i];
  $('number').textContent='第 '+(i+1)+' 题 / 共 '+rows.length+' 题';
  $('tag').textContent=(r.gender==='M'?'男声':'女声')+' · '+(r.corpus==='conv'?'对话集':'新句集')+(revealed?' · '+r.sp:'');
  $('sentence').textContent=r.text;
  $('note').value=votes[i]?.note||'';
  stopAll(null);
  audio.forEach(p=>{
    p.src = p.id==='ref' ? pack.refs[r.sp] : r.audio[p.id];
    p.currentTime=0;
  });
  update();
}

function tally(subsetIdx){
  const res={};
  axes.forEach(ax=>{
    res[ax]={exp18_final:0,exp17_event:0,ref9:0,tie:0};
    subsetIdx.forEach(j=>{
      const v=votes[j][ax];
      if(v==='tie') res[ax].tie++;
      else res[ax][rows[j].map[v]]++;
    });
  });
  return res;
}

function renderTable(title, subsetIdx){
  const t=tally(subsetIdx);
  let html='<h4>'+title+'（共 '+subsetIdx.length+' 题）</h4><table><thead><tr><th>评测维度</th><th>exp18_final</th><th>exp17_event</th><th>ref9 (P9)</th><th>难分</th></tr></thead><tbody>';
  axes.forEach(ax=>{
    const d=t[ax];
    const mx=Math.max(d.exp18_final,d.exp17_event,d.ref9);
    const cell=k=>'<td'+(d[k]===mx&&mx>0?' class="win"':'')+'>'+d[k]+'</td>';
    html+='<tr><td>'+axisNames[ax]+'</td>'+cell('exp18_final')+cell('exp17_event')+cell('ref9')+'<td>'+d.tie+'</td></tr>';
  });
  return html+'</tbody></table>';
}

function reveal(){
  revealed=true;
  update();
  const allIdx=rows.map((_,j)=>j);
  const maleIdx=allIdx.filter(j=>rows[j].gender==='M');
  const femIdx=allIdx.filter(j=>rows[j].gender==='F');
  let html='<h3>盲听结果揭晓</h3>';
  html+=renderTable('全部 16 题汇总', allIdx);
  html+=renderTable('男声子集（welt / ssb0073）', maleIdx);
  html+=renderTable('女声子集（ssb0005 / sparkle）', femIdx);
  html+='<details><summary>展开逐题映射与投票明细</summary><table><thead><tr><th>#</th><th>说话人</th><th>A / B / C 对应</th><th>自然 / 无电声 / 清晰 / 音色</th><th>备注</th></tr></thead><tbody>';
  rows.forEach((r,j)=>{
    const v=votes[j];
    const mp='A='+r.map.A.replace('exp18_final','18').replace('exp17_event','17e')+', B='+r.map.B.replace('exp18_final','18').replace('exp17_event','17e')+', C='+r.map.C.replace('exp18_final','18').replace('exp17_event','17e');
    const pick=ax=>v[ax]==='tie'?'难分':r.map[v[ax]].replace('exp18_final','18').replace('exp17_event','17e');
    html+='<tr><td>'+(j+1)+'</td><td>'+r.sp+'</td><td>'+mp+'</td><td>'+axes.map(pick).join(' / ')+'</td><td>'+(v.note||'')+'</td></tr>';
  });
  html+='</tbody></table></details>';
  $('result').innerHTML=html;
  $('result').hidden=false;
  $('result').scrollIntoView({behavior:'smooth',block:'nearest'});
  show(i);
}

$('prev').onclick=()=>show(i-1);
$('next').onclick=()=>{
  const missing=rows.findIndex((_,j)=>!done(j));
  if(!revealed && missing===-1){
    reveal();
  }else{
    show(i<rows.length-1 ? i+1 : Math.max(0,missing));
  }
};
$('reset').onclick=()=>{
  if(confirm('确定清空当前盲听进度并重新开始？')){
    votes={}; revealed=false; $('result').hidden=true;
    try{localStorage.removeItem(key)}catch{}
    show(0);
  }
};
$('save').onclick=()=>{
  const report={
    version:key,
    revealed,
    summary: revealed ? {
      all: tally(rows.map((_,j)=>j)),
      male: tally(rows.map((_,j)=>j).filter(j=>rows[j].gender==='M')),
      female: tally(rows.map((_,j)=>j).filter(j=>rows[j].gender==='F')),
    } : null,
    items: rows.map((r,j)=>({
      index:j+1, uid:r.uid, corpus:r.corpus, speaker:r.sp, gender:r.gender, text:r.text,
      votes: votes[j]||{},
      ...(revealed?{mapping:r.map}:{})
    }))
  };
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}));
  a.download='PyBot-Clone-exp18-blind-result.json';
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),3000);
};

document.addEventListener('keydown',e=>{
  if(e.target.tagName==='INPUT') return;
  const map={'1':'A','2':'B','3':'C','r':'ref','R':'ref'};
  if(map[e.key]){
    const p=$(map[e.key]);
    if(p.paused){p.currentTime=0;p.play();}else{p.pause();}
  }else if(e.key===' '){
    e.preventDefault();stopAll(null);
  }
});

show(i);
</script>
</html>
"""


def build(seed: int = 20261213) -> Path:
    rng = random.Random(seed)
    speakers = _speakers("dev")
    gender = {"welt": "M", "ssb0073": "M", "ssb0005": "F", "sparkle": "F"}

    # 16 balanced prompts: 4 per speaker (3 unseen CONVERSATION16 + 1 FRESH12 each),
    # intentionally including hard diagnostic sentences (102 楼上, 105 树叶, talk_05 外套, talk_08 照片, talk_12 温水).
    # Each sentence appears once across the 16 items!
    plan = [
        # (corpus, idx, sp)
        ("fresh", 2, "welt"),       # 102 你听，楼上是不是有人在弹钢琴？
        ("conv", 4, "welt"),        # talk_05 我在楼下等你，穿蓝色外套的那个就是我。
        ("conv", 7, "welt"),        # talk_08 这张照片是什么时候拍的？我怎么一点印象都没有？
        ("conv", 11, "welt"),       # talk_12 给我一杯温水就好，谢谢。
        ("fresh", 5, "ssb0073"),    # 105 雨停了，树叶上还在往下滴水。
        ("conv", 0, "ssb0073"),     # talk_01 慢一点，地上有水，别滑倒了。
        ("conv", 8, "ssb0073"),     # talk_09 小朋友踮起脚尖，悄悄地推开了书房的门。
        ("conv", 12, "ssb0073"),    # talk_13 外面风太大了，窗户一直在响。
        ("fresh", 8, "ssb0005"),    # 108 咱们先坐一会儿吧，等车来了我叫你。
        ("conv", 1, "ssb0005"),     # talk_02 你刚才说的那家店，我好像去过。
        ("conv", 5, "ssb0005"),     # talk_06 要是明天还下雨，我们就改在家里吃饭吧。
        ("conv", 13, "ssb0005"),    # talk_14 这件事没那么简单，我们得坐下来好好商量一下。
        ("fresh", 11, "sparkle"),   # 111 你看那边，穿白衬衫的那个人，是不是很眼熟？
        ("conv", 2, "sparkle"),     # talk_03 早上好，今天想先听哪一首歌？
        ("conv", 9, "sparkle"),     # talk_10 从这里出发，过两个路口，左边就是图书馆。
        ("conv", 15, "sparkle"),    # talk_16 我想再确认一下，周五下午三点开会，对吗？
    ]

    # Interleave speakers cleanly without adjacent repeats
    rng.shuffle(plan)
    for _ in range(40):
        bad = [k for k in range(len(plan) - 1) if plan[k][2] == plan[k + 1][2]]
        if not bad:
            break
        k = bad[0]
        j = rng.randrange(len(plan))
        plan[k], plan[j] = plan[j], plan[k]

    # Reference voice per speaker (trimmed to 8s so HTML stays snappy)
    refs = {sp: _uri(_references(speakers[sp])[0], max_sec=8.0) for sp in gender}

    fresh_list = fr.fresh()
    rows = []
    for corp, idx, sp in plan:
        if corp == "fresh":
            uid = f"fresh_{100 + idx}"
            text = fresh_list[idx]
            paths = {
                "ref9": R / "explore17" / f"{sp}_ref9_{100 + idx}.wav",
                "exp17_event": R / "explore17" / f"{sp}_event_{100 + idx}.wav",
                "exp18_final": R / "explore18" / "final" / f"fresh12_{sp}_exp18_fresh_{100 + idx}.wav",
            }
        else:
            uid = f"talk_{idx + 1:02d}"
            text = CONVERSATION[idx]
            paths = {
                "ref9": R / "explore18" / f"conv_{sp}_ref9_{idx:02d}.wav",
                "exp17_event": R / "explore18" / f"conv_{sp}_exp17_event_{idx:02d}.wav",
                "exp18_final": R / "explore18" / "final" / f"conversation16_{sp}_exp18_talk_{idx + 1:02d}.wav",
            }
        for k, wp in paths.items():
            if not wp.is_file():
                raise FileNotFoundError(f"Missing audio {k}: {wp}")
        systems = ["exp18_final", "exp17_event", "ref9"]
        rng.shuffle(systems)
        mapping = dict(zip(("A", "B", "C"), systems))
        audio_map = {lab: _uri(paths[sys_name]) for lab, sys_name in mapping.items()}
        if len(set(audio_map.values())) != 3:
            raise ValueError(f"Duplicate audio found in {uid}/{sp}")
        rows.append(
            dict(
                uid=uid,
                corpus=corp,
                sp=sp,
                gender=gender[sp],
                text=text,
                map=mapping,
                audio=audio_map,
            )
        )

    payload = json.dumps(dict(rows=rows, refs=refs), ensure_ascii=False).replace("<", r"\u003c")
    version = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    html = HTML_TEMPLATE.replace("__VERSION__", version).replace("__DATA__", payload)
    out = R / "explore18" / "exp18_blind_listen.html"
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    p = build()
    print(f"Built blind listening page: {p} ({p.stat().st_size / (1024*1024):.2f} MB)")
