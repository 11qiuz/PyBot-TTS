"""合并 baseline/release 两轮 Mel-CD 结果，生成同文本 A/B 盲听页。"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
SAMPLES = HERE.parent / "samples"
OUT = HERE.parent / "listen_sametext.html"

b = json.loads((HERE / "clone_melcd_baseline.json").read_text(encoding="utf-8"))
r = json.loads((HERE / "clone_melcd_release.json").read_text(encoding="utf-8"))
r_by = {(x["speaker"], x["id"]): x for x in r["rows"]}

groups = []
for row in b["rows"]:
    key = (row["speaker"], row["id"])
    rr = r_by.get(key, {})
    groups.append({
        "id": row["id"], "speaker": row["speaker"], "lang": row["lang"], "text": row["text"],
        "mel_b": row["mel_lsd_db"], "mel_r": rr.get("mel_lsd_db"),
        "mcd_b": row["mcd_db"], "mcd_r": rr.get("mcd_db"),
    })

payload = json.dumps(groups, ensure_ascii=False)
html = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>同文本克隆 A/B 对照 · Mel-CD 诊断</title>
<style>
*{box-sizing:border-box}
body{font:15px/1.6 "Microsoft YaHei",system-ui,sans-serif;color:#eef1f4;background:#11151c;max-width:1120px;margin:1.6rem auto;padding:0 1rem}
h1{font-size:1.35rem} .hint{color:#9fb0c4;font-size:.9rem}
.card{background:#19202b;border:1px solid #293345;padding:1rem 1.2rem;margin:1rem 0;border-radius:10px}
.card h3{margin:.1rem 0 .5rem;font-size:1rem;color:#cfe0ff}
.text{background:#0f1620;border-left:3px solid #60a5fa;padding:.5rem .8rem;border-radius:4px;margin:.5rem 0;color:#dbeafe}
.row{display:flex;align-items:center;gap:.9rem;padding:.4rem 0;flex-wrap:wrap}
.row b{width:6.2rem;display:inline-block;color:#cbd5e1}
audio{width:min(100%,30rem);height:36px}
.metric{color:#fbbf24;font-size:.82rem} .win{color:#4ade80} .lose{color:#f87171}
</style></head><body>
<h1>同文本音色克隆 A/B 对照</h1>
<p class="hint">每条：<b>真人 Reference</b> 与两个克隆说的是<b>同一句话</b>。先听真人，再切 baseline / release 比较谁更像。
Mel-LSD（dB）越小越接近真人频谱包络；绿色=该条更优。样本已统一 -20 dBFS。</p>
<div id="root"></div>
<script>
const GROUPS = __PAYLOAD__;
function render(){
  const root=document.getElementById('root');
  GROUPS.forEach(g=>{
    const card=document.createElement('div');card.className='card';
    const h=document.createElement('h3');h.textContent=g.speaker+' · '+g.id+' ('+g.lang+')';card.append(h);
    const t=document.createElement('div');t.className='text';t.textContent=g.text;card.append(t);
    [['真人 Reference','ref',null],['baseline 克隆','baseline',g.mel_b],['release 克隆','release',g.mel_r]].forEach(([label,k,mel])=>{
      const row=document.createElement('div');row.className='row';
      const b=document.createElement('b');b.textContent=label;row.append(b);
      const au=document.createElement('audio');au.controls=true;au.preload='none';
      au.src='samples/'+k+'_'+g.id+'.wav';row.append(au);
      if(mel!==null && mel!==undefined){
        const m=document.createElement('span');m.className='metric';
        const other=(k==='baseline')?g.mel_r:g.mel_b;
        const cls=(other!==undefined && mel<other)?'win':((other!==undefined&&mel>other)?'lose':'');
        m.textContent='Mel-LSD '+mel.toFixed(2)+' dB'; if(cls)m.className='metric '+cls; row.append(m);
      }
      card.append(row);
    });
    root.append(card);
  });
}
render();
</script></body></html>
"""
OUT.write_text(html.replace("__PAYLOAD__", payload), encoding="utf-8")
print(f"wrote {OUT} ({len(groups)} groups)")
