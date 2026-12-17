"""Build & evaluate the Unified PyBot Cyber Larynx Interactive Showcase & Benchmark!

Demonstrates ONE zero-NN physical vocal cord (`pybot_cyber_larynx`) powering all 3 modalities:
  1. Cloned Speech (`balanced` & `max_likeness` on Singer P19 wide-glottal Cyber Larynx vs exp21)
  2. Cloned Expressive Acting (`welt`, `sparkle`, `ssb0005` acting with `[委屈/轻笑/叹气/耳语/焦急]` vs native E25)
  3. Cloned Singing (`welt` singing `晚风过桥`, `ssb0005`/`sparkle` singing `窗前的雨` & `风筝` vs native P19)

Outputs:
  - `exp_20_pybot_larynx/samples/cyber_larynx_showcase/benchmark_report.json`
  - `exp_20_pybot_larynx/samples/cyber_larynx_showcase/index.html` (self-contained single-file player!)
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import soundfile as sf

ROOT = Path(r"D:\ZaWu\PyBotTTS\PyBot-TTS")
R = ROOT / "exp_20_pybot_larynx" / "samples" / "zh_nat_p9" / "trajectory"
for p in (str(ROOT), str(ROOT / "legacy"), str(ROOT.parent), str(R), r"D:\ZaWu\PyBotTTS\.venvs\pybot-eval-site"):
    if p not in sys.path:
        sys.path.insert(0, p)

os.chdir(ROOT)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from pybot_cyber_larynx import CyberLarynxStudio
from tools.naturalness.zh_p9_trajectory_eval import _ScoringRig, _speakers, _references, _independent, corpus

OUT_DIR = ROOT / "exp_20_pybot_larynx" / "samples" / "cyber_larynx_showcase"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SPEAKERS = ["welt", "ssb0073", "ssb0005", "sparkle"]


def _wav_data_uri(path: Path, max_sec: float | None = None) -> str:
    y, sr = sf.read(path)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if max_sec is not None and len(y) > int(sr * max_sec):
        y = y[: int(sr * max_sec)]
    buf = io.BytesIO()
    sf.write(buf, y.astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    t0 = time.monotonic()
    meta = _speakers("dev")
    refs = {n: _references(meta[n]) for n in SPEAKERS}
    other = _independent(meta)
    conv8 = corpus("conversation")[:8]

    print("Initializing Unified CyberLarynxStudio & enrolling 4 dev speakers...", flush=True)
    studio = CyberLarynxStudio()
    voices = {sp: studio.enroll_dev(sp) for sp in SPEAKERS}

    # =========================================================================
    # 1. CLONED SPEECH BENCHMARK (`balanced` vs `max_likeness` on CyberLarynx!)
    # =========================================================================
    speech_groups, all_asr_wavs = {}, []
    for preset in ("balanced", "max_likeness"):
        for sp in SPEAKERS:
            d_sub = OUT_DIR / "speech" / preset / sp
            d_sub.mkdir(parents=True, exist_ok=True)
            g = []
            for i, (uid, txt) in enumerate(conv8):
                r = studio.speak(txt, voice=voices[sp], preset=preset, seed_idx=i)
                p = d_sub / f"{uid}.wav"
                sf.write(p, r.wav, r.sr, subtype="PCM_24")
                g.append(dict(id=uid, text=txt, wav=str(p)))
                all_asr_wavs.append((p, txt))
            speech_groups[(preset, sp)] = g

    # =========================================================================
    # 2. CLONED EXPRESSIVE ACTING (Expressive E25 x Clone Voice Identity!)
    # =========================================================================
    acting_scripts = [
        ("act_grieved", "委屈 + 叹气", "[委屈]你真的不打算告诉我吗？[叹气]好吧，那算了。"),
        ("act_chuckle", "轻笑 + 喜悦", "[轻笑]我就知道你会这么说，[喜悦]行吧，那今晚听你的！"),
        ("act_whisper", "耳语 + 紧张", "[耳语]嘘，别出声，门外好像有人过来了。"),
        ("act_angry", "气愤 + 大喊", "[气愤]现在已经来不及了！[大喊]快把门关上！"),
    ]
    acting_cards = []
    d_act = OUT_DIR / "acting"
    d_act.mkdir(parents=True, exist_ok=True)
    for aid, title, script in acting_scripts:
        r_nat, _ = studio.act(script, voice=None)
        p_nat = d_act / f"{aid}_native_e25.wav"
        sf.write(p_nat, r_nat.wav, r_nat.sr, subtype="PCM_24")
        clips = [dict(label="原生 E25 (女声)", speaker="native_e25", wav=str(p_nat))]
        for sp in ("welt", "sparkle", "ssb0005"):
            r_cl, _ = studio.act(script, voice=voices[sp])
            p_cl = d_act / f"{aid}_{sp}.wav"
            sf.write(p_cl, r_cl.wav, r_cl.sr, subtype="PCM_24")
            clips.append(dict(label=f"克隆 {sp}", speaker=sp, wav=str(p_cl)))
        acting_cards.append(dict(id=aid, title=title, script=script, clips=clips))

    # =========================================================================
    # 3. CLONED SINGING (Singer P19 x Clone Voice Identity!)
    # =========================================================================
    singing_plan = [
        ("sing_river_m", "《晚风过桥》(男声主歌)", "river", "shion_male", ["welt", "ssb0073"]),
        ("sing_light_f", "《窗前的雨》(女声抒情)", "light", "hoshishio", ["ssb0005", "sparkle"]),
        ("sing_fast_f", "《风筝》(轻快节奏)", "fast", "sparkle_singer", ["sparkle", "ssb0005"]),
    ]
    singing_cards = []
    d_sing = OUT_DIR / "singing"
    d_sing.mkdir(parents=True, exist_ok=True)
    for sid, title, score_name, nat_pid, sp_list in singing_plan:
        r_nat, _ = studio.sing(score_name, voice=None, persona_id=nat_pid)
        p_nat = d_sing / f"{sid}_native_{nat_pid}.wav"
        sf.write(p_nat, r_nat.wav, r_nat.sr, subtype="PCM_24")
        clips = [dict(label=f"原生 P19 ({nat_pid})", speaker=f"native_{nat_pid}", wav=str(p_nat))]
        for sp in sp_list:
            r_cl, _ = studio.sing(score_name, voice=voices[sp])
            p_cl = d_sing / f"{sid}_{sp}.wav"
            sf.write(p_cl, r_cl.wav, r_cl.sr, subtype="PCM_24")
            clips.append(dict(label=f"克隆演唱 {sp} (移调 {r_cl.meta['transpose_st']:+.0f}st)", speaker=sp, wav=str(p_cl)))
        singing_cards.append(dict(id=sid, title=title, score=score_name, clips=clips))

    # =========================================================================
    # 4. GPU OFFLINE SCORING (Speech benchmark + Acting/Singing speaker identity!)
    # =========================================================================
    print("Scoring unified Cyber Larynx speech presets + acting/singing identity...", flush=True)
    rig = _ScoringRig(load_asr=True)
    rig.transcribe_batch(all_asr_wavs)

    report = {"speech_conv8": {}, "acting_sim": {}, "singing_sim": {}}
    for preset in ("balanced", "max_likeness"):
        print(f"\n=== CYBER LARYNX SPEAK: {preset} (CONV16[:8]) ===", flush=True)
        res = {}
        cers, ecs, cas, iecs, icas = [], [], [], [], []
        for sp in SPEAKERS:
            g = speech_groups[(preset, sp)]
            p1 = rig.score_group(items=g, ref_paths=refs[sp])
            p2 = rig.score_group(items=g, ref_paths=other[sp], run_asr=False) if other[sp] else {}
            r = dict(
                cer=round(p1["cer"] * 100, 2),
                ecapa=round(p1["ecapa_mean"], 4),
                campp=round(p1["campplus_mean"], 4),
                ind_ecapa=round(p2["ecapa_mean"], 4) if "ecapa_mean" in p2 else None,
                ind_campp=round(p2["campplus_mean"], 4) if "campplus_mean" in p2 else None,
            )
            res[sp] = r
            cers.append(r["cer"]); ecs.append(r["ecapa"]); cas.append(r["campp"])
            if r["ind_ecapa"] is not None:
                iecs.append(r["ind_ecapa"]); icas.append(r["ind_campp"])
            ie = f"{r['ind_ecapa']:.4f}" if r["ind_ecapa"] is not None else "N/A   "
            ic = f"{r['ind_campp']:.4f}" if r["ind_campp"] is not None else "N/A   "
            print(f"  {sp:8s}: CER={r['cer']:5.2f}% | ECAPA={r['ecapa']:.4f} (ind {ie}) | CAM++={r['campp']:.4f} (ind {ic})", flush=True)
        means = dict(
            cer=round(float(np.mean(cers)), 2),
            ecapa=round(float(np.mean(ecs)), 4),
            campp=round(float(np.mean(cas)), 4),
            ind_ecapa=round(float(np.mean(iecs)), 4),
            ind_campp=round(float(np.mean(icas)), 4),
        )
        print(f"  --> MEAN: CER={means['cer']:5.2f}% | ECAPA={means['ecapa']:.4f} (ind {means['ind_ecapa']:.4f}) | CAM++={means['campp']:.4f} (ind {means['ind_campp']:.4f})", flush=True)
        report["speech_conv8"][preset] = {"means": means, "per_speaker": res}

    # Score Acting speaker similarity
    print("\n=== CLONED ACTING SPEAKER SIMILARITY (4 expressive scripts) ===", flush=True)
    for sp in ("welt", "sparkle", "ssb0005"):
        g = [dict(id=c["id"], text="", wav=cl["wav"]) for c in acting_cards for cl in c["clips"] if cl["speaker"] == sp]
        t_ref = other[sp] if other[sp] else refs[sp]
        s = rig.score_group(items=g, ref_paths=t_ref, run_asr=False)
        report["acting_sim"][sp] = dict(ecapa=round(s["ecapa_mean"], 4), campp=round(s["campplus_mean"], 4))
        print(f"  {sp:8s}: ECAPA={s['ecapa_mean']:.4f} | CAM++={s['campplus_mean']:.4f}", flush=True)

    # Score Singing speaker similarity (note: singing vs spoken ref naturally has lower score due to melody/vibrato!)
    print("\n=== CLONED SINGING SPEAKER SIMILARITY (vs spoken target ref) ===", flush=True)
    for sp in SPEAKERS:
        g = [dict(id=c["id"], text="", wav=cl["wav"]) for c in singing_cards for cl in c["clips"] if cl["speaker"] == sp]
        if not g:
            continue
        t_ref = other[sp] if other[sp] else refs[sp]
        s = rig.score_group(items=g, ref_paths=t_ref, run_asr=False)
        report["singing_sim"][sp] = dict(ecapa=round(s["ecapa_mean"], 4), campp=round(s["campplus_mean"], 4))
        print(f"  {sp:8s}: ECAPA={s['ecapa_mean']:.4f} | CAM++={s['campplus_mean']:.4f}", flush=True)

    (OUT_DIR / "benchmark_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")

    # =========================================================================
    # 5. BUILD SELF-CONTAINED INTERACTIVE HTML SHOWCASE PAGE!
    # =========================================================================
    ref_uris = {sp: _wav_data_uri(refs[sp][0], max_sec=7.0) for sp in SPEAKERS}
    speech_rows = []
    pick_idxs = [0, 3, 4, 6]
    for sp in SPEAKERS:
        for idx in pick_idxs[:2]:
            uid, txt = conv8[idx]
            speech_rows.append(
                dict(
                    sp=sp,
                    uid=uid,
                    text=txt,
                    ref=ref_uris[sp],
                    clips=[
                        dict(label="CyberLarynx · Balanced (均衡清晰)", uri=_wav_data_uri(OUT_DIR / "speech" / "balanced" / sp / f"{uid}.wav")),
                        dict(label="CyberLarynx · MaxLikeness (极限像真)", uri=_wav_data_uri(OUT_DIR / "speech" / "max_likeness" / sp / f"{uid}.wav")),
                        dict(label="旧版 exp21_final (对比基线)", uri=_wav_data_uri(R / "explore21" / "exp21_final_3corpus" / "conversation16" / sp / f"{uid}.wav")),
                    ],
                )
            )

    for card in acting_cards:
        for cl in card["clips"]:
            cl["uri"] = _wav_data_uri(Path(cl["wav"]))
            del cl["wav"]

    for card in singing_cards:
        for cl in card["clips"]:
            cl["uri"] = _wav_data_uri(Path(cl["wav"]))
            del cl["wav"]

    data_json = json.dumps(
        dict(report=report, refs=ref_uris, speech=speech_rows, acting=acting_cards, singing=singing_cards),
        ensure_ascii=False,
    ).replace("<", r"\u003c")

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>PyBot Unified Cyber Larynx — 一副零神经网络赛博声带：说话 · 克隆 · 演戏 · 唱歌</title>
<style>
  :root {{ --bg:#0b1020; --card:#131b31; --line:#243154; --text:#e8eefc; --muted:#97a6cc; --acc:#5eead4; --acc2:#818cf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); line-height:1.55; }}
  .wrap {{ max-width:1120px; margin:0 auto; padding:28px 20px 64px; }}
  header {{ background:linear-gradient(135deg,#15203d,#1e1b4b); border:1px solid var(--line); border-radius:16px; padding:24px 28px; margin-bottom:22px; }}
  h1 {{ margin:0 0 8px; font-size:24px; letter-spacing:.2px; }}
  .sub {{ color:var(--muted); font-size:14px; margin:0; }}
  .pills {{ display:flex; flex-wrap:wrap; gap:10px; margin-top:14px; }}
  .pill {{ background:rgba(94,234,212,.10); border:1px solid rgba(94,234,212,.35); color:var(--acc); font-size:12px; padding:4px 10px; border-radius:999px; }}
  .tabs {{ display:flex; gap:10px; margin-bottom:18px; flex-wrap:wrap; }}
  .tab {{ background:var(--card); border:1px solid var(--line); color:var(--muted); padding:10px 18px; border-radius:10px; cursor:pointer; font-weight:600; font-size:14px; }}
  .tab.active {{ background:linear-gradient(135deg,#1d4ed8,#4f46e5); color:#fff; border-color:transparent; }}
  .panel {{ display:none; }}
  .panel.active {{ display:block; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:18px 20px; margin-bottom:16px; }}
  .card-hd {{ display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; margin-bottom:10px; }}
  .badge {{ background:rgba(129,140,248,.16); color:#c7d2fe; border:1px solid rgba(129,140,248,.35); padding:2px 10px; border-radius:999px; font-size:12px; font-weight:600; }}
  .txt {{ font-size:15px; color:#f8fafc; margin:6px 0 12px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:12px; }}
  .clip {{ background:#0e1528; border:1px solid #1e2a4a; border-radius:10px; padding:10px 12px; }}
  .clip-lbl {{ font-size:12px; color:var(--acc); font-weight:600; margin-bottom:6px; }}
  audio {{ width:100%; height:36px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; margin-top:8px; }}
  th,td {{ border-bottom:1px solid var(--line); padding:8px 10px; text-align:right; }}
  th:first-child,td:first-child {{ text-align:left; }}
  th {{ color:var(--muted); font-weight:600; }}
  .hi {{ color:var(--acc); font-weight:700; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>PyBot Unified Cyber Larynx · 统一零神经网络赛博声带</h1>
    <p class="sub">Clone (exp30) × Expressive (E25) × Singer (P19) 正式整合于统一 24 kHz / 5 ms <code>LarynxControl</code> 总线：同一副零神经网络物理声带，能说、能换音色、能演戏、能唱歌。</p>
    <div class="pills">
      <span class="pill">零神经网络权重与推理</span>
      <span class="pill">Singer P19 连续相位谐波 + ±14.5 dB 宽动态 Fant-LF</span>
      <span class="pill">Expressive E25 情感/副语言物理脉冲</span>
      <span class="pill">Clone exp30 30秒跨场景音色克隆</span>
    </div>
  </header>

  <div class="tabs">
    <button class="tab active" onclick="showTab('speech',this)">① 克隆说话（CyberLarynx 升级版）</button>
    <button class="tab" onclick="showTab('acting',this)">② 克隆音色演戏与副语言（Expressive × Clone）</button>
    <button class="tab" onclick="showTab('singing',this)">③ 克隆音色唱歌（Singer × Clone）</button>
    <button class="tab" onclick="showTab('refs',this)">④ 真人参考音色库</button>
  </div>

  <div id="tab-speech" class="panel active"></div>
  <div id="tab-acting" class="panel"></div>
  <div id="tab-singing" class="panel"></div>
  <div id="tab-refs" class="panel"></div>
</div>

<script>
const DATA = {data_json};
function showTab(id, btn) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  btn.classList.add('active');
}}
function renderSpeech() {{
  const el = document.getElementById('tab-speech');
  let h = '<div class="card"><div class="card-hd"><strong>CONV16[:8] 客观评测汇总（统一 CyberLarynx 声带）</strong><span class="badge">零神经网络</span></div><table><tr><th>预设</th><th>Mean CER</th><th>ECAPA</th><th>独立 ind_ECAPA</th><th>CAM++</th><th>独立 ind_CAM++</th></tr>';
  for (const [k, v] of Object.entries(DATA.report.speech_conv8)) {{
    const m = v.means;
    h += `<tr><td><b>${{k}}</b></td><td>${{m.cer}}%</td><td class="hi">${{m.ecapa}}</td><td class="hi">${{m.ind_ecapa}}</td><td class="hi">${{m.campp}}</td><td class="hi">${{m.ind_campp}}</td></tr>`;
  }}
  h += '</table></div>';
  for (const r of DATA.speech) {{
    h += `<div class="card"><div class="card-hd"><span class="badge">${{r.sp}} · ${{r.uid}}</span><audio controls src="${{r.ref}}" style="max-width:260px"></audio></div><div class="txt">${{r.text}}</div><div class="grid">`;
    for (const c of r.clips) h += `<div class="clip"><div class="clip-lbl">${{c.label}}</div><audio controls src="${{c.uri}}"></audio></div>`;
    h += '</div></div>';
  }}
  el.innerHTML = h;
}}
function renderActing() {{
  const el = document.getElementById('tab-acting');
  let h = '<div class="card"><div class="card-hd"><strong>克隆音色情感表演相似度（vs 目标说话人独立参考）</strong></div><table><tr><th>说话人</th><th>ECAPA</th><th>CAM++</th></tr>';
  for (const [sp, m] of Object.entries(DATA.report.acting_sim)) h += `<tr><td><b>${{sp}}</b></td><td class="hi">${{m.ecapa}}</td><td class="hi">${{m.campp}}</td></tr>`;
  h += '</table></div>';
  for (const c of DATA.acting) {{
    h += `<div class="card"><div class="card-hd"><strong>${{c.title}}</strong><span class="badge">Expressive E25 × Clone</span></div><div class="txt">${{c.script}}</div><div class="grid">`;
    for (const cl of c.clips) h += `<div class="clip"><div class="clip-lbl">${{cl.label}}</div><audio controls src="${{cl.uri}}"></audio></div>`;
    h += '</div></div>';
  }}
  el.innerHTML = h;
}}
function renderSinging() {{
  const el = document.getElementById('tab-singing');
  let h = '<div class="card"><div class="card-hd"><strong>克隆音色干声演唱（Singer P19 乐谱与精确音高 + Clone 30秒声道/音色）</strong></div><p class="sub">音乐基频与颤音 100% 严格锁拍保真，同时迁移目标说话人的声道共鸣、梨状窝高频缺口与气声质地。</p></div>';
  for (const c of DATA.singing) {{
    h += `<div class="card"><div class="card-hd"><strong>${{c.title}}</strong><span class="badge">Singer P19 × Clone</span></div><div class="grid">`;
    for (const cl of c.clips) h += `<div class="clip"><div class="clip-lbl">${{cl.label}}</div><audio controls src="${{cl.uri}}"></audio></div>`;
    h += '</div></div>';
  }}
  el.innerHTML = h;
}}
function renderRefs() {{
  const el = document.getElementById('tab-refs');
  let h = '<div class="card"><div class="card-hd"><strong>4 位开发测试说话人真人参考（仅用于对比音色）</strong></div><div class="grid">';
  for (const [sp, uri] of Object.entries(DATA.refs)) h += `<div class="clip"><div class="clip-lbl">真人参考 · ${{sp}}</div><audio controls src="${{uri}}"></audio></div>`;
  h += '</div></div>';
  el.innerHTML = h;
}}
renderSpeech(); renderActing(); renderSinging(); renderRefs();
</script>
</body>
</html>"""

    out_html = OUT_DIR / "index.html"
    out_html.write_text(html, encoding="utf8")
    print(f"\nBuilt Unified Showcase -> {out_html} ({out_html.stat().st_size / (1024*1024):.2f} MB) in {time.monotonic()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
