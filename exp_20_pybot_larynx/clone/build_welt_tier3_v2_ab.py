"""Build Tier 3 v2 audition page comparing Tier 2 Female Base vs Tier 3 v1 Muffled vs Tier 3 v2 Crisp Male Base."""
from __future__ import annotations

import base64
import html as html_lib
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.io import wavfile

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import HOP, SR  # noqa: E402
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile  # noqa: E402
from exp_20_pybot_larynx.clone.verify_clone_forensics import measure_physical_forensics  # noqa: E402
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm  # noqa: E402
from exp_20_pybot_larynx.judge import evaluate_utterance  # noqa: E402
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env  # noqa: E402
from exp_20_pybot_larynx.samples.english_buzz_20261127.measure import measures as buzz_measures  # noqa: E402
from exp_v5_eval.metrics import check_wav_sanity  # noqa: E402
from pybot_webui.engine import LarynxStudioEngine, normalize_audio  # noqa: E402
from pybot_webui.presets import VoiceParams  # noqa: E402

NEW_WELT_JSON = REPO_ROOT / "pybot_webui" / "clone_profiles" / "hsr_welt_zh.json"
WELT_REF_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples_stage13_multilingual" / "welt_demo" / "ref_wav"
V1_BACKUP_DIR = Path(
    r"C:\Users\MECHREVO\.gemini\antigravity\brain\0b2ea666-4202-465b-852b-4e56ad0854c1\scratch\welt_tier3_v1_backup"
)
OUT_HTML = REPO_ROOT.parent / "Downloads" / "welt-tier3-v2-ab.html"
OUT_WAV_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "welt_tier3_v2_ab"


def _load_wav(path: Path) -> np.ndarray:
    sr_in, x = wavfile.read(str(path))
    arr = x.astype(np.float64)
    if arr.ndim > 1:
        arr = arr[:, 0]
    if np.issubdtype(x.dtype, np.integer):
        arr /= float(np.iinfo(x.dtype).max)
    if sr_in != SR:
        from scipy.signal import resample_poly
        arr = resample_poly(arr, SR, sr_in)
    return arr


def _write_pcm16_wav(path: Path, wav: np.ndarray, *, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.round(np.asarray(wav, dtype=np.float64) * 32767.0), -32768, 32767).astype("<i2")
    wavfile.write(str(path), sr, pcm)


def _wav_data_uri(path: Path) -> str:
    return "data:audio/wav;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _synth_text(
    eng: LarynxStudioEngine,
    text: str,
    *,
    profile_id: str | None,
    strength: float,
    clone_rate: bool,
    force_female_base: bool,
    force_male_base: bool = False,
    seed: int = 123,
) -> tuple[np.ndarray, float]:
    segs = [s.strip() for s in text.splitlines() if s.strip()]
    gap = np.zeros(int(SR * 0.36), dtype=np.float64)
    chunks: list[np.ndarray] = []
    saved_male_kb = eng._kb_male
    saved_kb = eng._kb
    saved_coh = eng._coh_phasor
    if force_female_base:
        eng._kb_male = None
    elif force_male_base and eng._kb_male is not None:
        eng._kb = eng._kb_male
        eng._coh_phasor = eng._coh_phasor_male
    t0 = time.perf_counter()
    try:
        for i, s_txt in enumerate(segs):
            kw: dict[str, Any] = {
                "preset_id": "female_std",
                "clone_profile_id": profile_id,
                "imitation_strength": strength,
                "clone_f0": True,
                "clone_rate": clone_rate,
                "emotion_mode": "auto",
                "auto_breath": True,
                "seed": seed,
                "target_dbfs": -20.0,
            }
            rec = eng.synthesize_segment(s_txt, VoiceParams(**kw), clip_id=f"v2_{profile_id}_{force_female_base}_{force_male_base}_{i}")
            chunks.append(rec.samples)
            if i + 1 < len(segs):
                chunks.append(gap)
    finally:
        eng._kb_male = saved_male_kb
        eng._kb = saved_kb
        eng._coh_phasor = saved_coh

    elapsed = time.perf_counter() - t0
    wav = normalize_audio(np.concatenate(chunks), target_dbfs=-20.0, max_peak=0.95)
    san = check_wav_sanity(wav, SR, expected_sr=SR)
    if not san["ok"]:
        raise AssertionError(f"Sanity check failed: {san}")
    return wav, elapsed / max(1e-6, len(wav) / float(SR))


def _measure(wav: np.ndarray, mr_ref: dict[str, Any], rtf: float, same_ref_wav: np.ndarray | None = None) -> dict[str, Any]:
    w_n = _rms_norm(wav, -20.0)
    log_env, f0, voiced, _ = analyze_true_harmonic_env(w_n, sr=SR)
    hz = np.linspace(0, SR / 2, log_env.shape[1])
    b_lo = (hz >= 200) & (hz <= 1000)
    b_hi = (hz >= 2000) & (hz <= 8000)
    b_f = (hz >= 250) & (hz <= 3800)
    env_db = log_env * (20.0 / np.log(10.0))
    v = voiced & (f0 > 40.0)
    v_env = env_db[v]
    contr = float(np.mean(np.percentile(v_env[:, b_f], 90, axis=1) - np.percentile(v_env[:, b_f], 10, axis=1)))
    flux = float(np.mean(np.sqrt(np.mean(np.diff(v_env[:, b_f], axis=0) ** 2, axis=1))))
    cep = np.fft.irfft(log_env[v], axis=1)[:, :32]
    vsep = float(np.mean(np.std(cep[:, 1:7], axis=0)))
    dsep = float(np.mean(np.std(cep[:, 7:17], axis=0)))
    n_fr = len(w_n) // HOP
    rms = np.sqrt(np.mean(w_n[: n_fr * HOP].reshape(n_fr, HOP) ** 2, axis=1) + 1e-12)
    t_len = min(len(rms), len(f0))
    uv_act = (~v[:t_len]) & (rms[:t_len] > np.percentile(rms[:t_len], 30))
    uv_hl = float(np.mean(np.mean(env_db[:t_len][uv_act][:, b_hi], axis=1) - np.mean(env_db[:t_len][uv_act][:, b_lo], axis=1))) if np.any(uv_act) else 0.0

    bm = buzz_measures(w_n)
    fm = measure_physical_forensics(w_n, sr=SR)
    bz = max(0.0, float(bm["rho_mid"]) - 0.50) + max(0.0, float(bm["rho_high"]) - 0.35)
    out: dict[str, Any] = {
        "dur": round(len(w_n) / float(SR), 2),
        "f0_p50": round(float(fm.get("f0_p50_hz", 0.0)), 1),
        "contr": round(contr, 2),
        "flux": round(flux, 2),
        "vsep": round(vsep, 4),
        "dsep": round(dsep, 4),
        "uv_hl": round(uv_hl, 2),
        "b2_hz": round(float(fm["b1_4_hz"][1]), 1),
        "p12_ratio": round(float(fm["p90_p25_1_2k_db"]) / max(1e-6, float(mr_ref["p90_p25_1_2k_db"])), 3),
        "bz": round(bz, 3),
        "rtf": round(rtf, 4),
    }
    if same_ref_wav is not None:
        ev = evaluate_utterance(w_n, same_ref_wav, rtf=rtf, sr=SR)
        out.update({
            "mel_lsd_db": round(float(ev["mel_lsd_db"]), 3),
            "mcd_cmn_db": round(float(ev["mcd_cmn_db"]), 3),
            "f0_mae_st": round(float(ev["f0_mae_st"]), 3),
        })
    return out


def main() -> None:
    eng = LarynxStudioEngine()
    eng.ensure_ready()
    assert eng._kb_male is not None and eng._base_profile_male is not None, "Male Stage 7 KB failed to load!"
    eng._clone_profiles["hsr_welt_zh"] = VoiceCloneProfile.from_json(NEW_WELT_JSON.read_text(encoding="utf-8"))

    ref_clip1 = _rms_norm(_active_slice(_load_wav(WELT_REF_DIR / "VO_ZH_Archive_Welt_1.wav"), None, None), -20.0)
    mr_clip1 = measure_physical_forensics(ref_clip1, sr=SR)

    OUT_WAV_DIR.mkdir(parents=True, exist_ok=True)

    # Trial 0: Direct comparison of uncloned BZNSYP Female Base vs Male Base v2
    base_txt = "星穹列车的旅途从不是为了逃避过去，而是为了在浩瀚星海之中，找到守护未来的答案。"
    base_f_wav, base_f_rtf = _synth_text(eng, base_txt, profile_id=None, strength=0.0, clone_rate=False, force_female_base=True)
    base_m_wav, base_m_rtf = _synth_text(eng, base_txt, profile_id=None, strength=0.0, clone_rate=False, force_female_base=False, force_male_base=True)
    p_base_f = OUT_WAV_DIR / "trial0_base_female.wav"
    p_base_m = OUT_WAV_DIR / "trial0_base_male_v2.wav"
    _write_pcm16_wav(p_base_f, base_f_wav)
    _write_pcm16_wav(p_base_m, base_m_wav)
    m_base_f = _measure(base_f_wav, mr_clip1, base_f_rtf)
    m_base_m = _measure(base_m_wav, mr_clip1, base_m_rtf)
    print(f"[Base FEMALE]: {m_base_f}")
    print(f"[Base MALE v2]: {m_base_m}")

    trials = [
        (
            "welt_clip1",
            "1. 同文本对照 · 自我介绍（对比真人 VO_ZH_Archive_Welt_1）",
            "你好，我是瓦尔特·杨。遇到任何困难，欢迎随时来找我。",
            True,
        ),
        (
            "welt_monologue",
            "2. 未见长独白 · 星穹列车台词风（冷静叙事）",
            "星穹列车的旅途从不平坦，但在做出选择之前，请先冷静地看清前方的局势。真正的力量，从来不是用来炫耀的，而是用来守护你在乎的人。",
            False,
        ),
        (
            "welt_story",
            "3. 未见长文摘选 · 《看不见的女朋友》前两段",
            "有一年圣诞节，室友和女朋友约会去了，我一个人在房间里。\n我把浴室的灯打开，把热水打开，浴室里就雾气腾腾透出光亮，像一个神迹显现。",
            False,
        ),
    ]

    trial_rows: list[dict[str, Any]] = []
    conds = [
        ("tier2_fem_v9", "Tier 2: V9 女声底座 (95%)", False),
        ("tier3_v1_old", "Tier 3 v1: 旧版男声底座（含糊对照）", None),
        ("tier3_v2_new", "Tier 3 v2: 清晰男声底座 + 同性保真 V9 (95%)", True),
    ]

    for key, title, text, same_txt in trials:
        row: dict[str, Any] = {"key": key, "title": title, "text": text, "uris": {}, "metrics": {}}
        # Tier 2 Female Base
        w_t2, r_t2 = _synth_text(eng, text, profile_id="hsr_welt_zh", strength=0.95, clone_rate=True, force_female_base=True)
        p_t2 = OUT_WAV_DIR / f"{key}_tier2_fem_v9.wav"
        _write_pcm16_wav(p_t2, w_t2)
        row["uris"]["tier2_fem_v9"] = _wav_data_uri(p_t2)
        row["metrics"]["tier2_fem_v9"] = _measure(w_t2, mr_clip1, r_t2, same_ref_wav=ref_clip1 if same_txt else None)

        # Tier 3 v1 Backup
        v1_path = V1_BACKUP_DIR / f"{key}_tier3_male_v9.wav"
        w_v1 = _load_wav(v1_path)
        p_v1 = OUT_WAV_DIR / f"{key}_tier3_v1_old.wav"
        _write_pcm16_wav(p_v1, w_v1)
        row["uris"]["tier3_v1_old"] = _wav_data_uri(p_v1)
        row["metrics"]["tier3_v1_old"] = _measure(w_v1, mr_clip1, 0.0, same_ref_wav=ref_clip1 if same_txt else None)

        # Tier 3 v2 Crisp Male Base
        w_v2, r_v2 = _synth_text(eng, text, profile_id="hsr_welt_zh", strength=0.95, clone_rate=True, force_female_base=False)
        p_v2 = OUT_WAV_DIR / f"{key}_tier3_v2_new.wav"
        _write_pcm16_wav(p_v2, w_v2)
        row["uris"]["tier3_v2_new"] = _wav_data_uri(p_v2)
        row["metrics"]["tier3_v2_new"] = _measure(w_v2, mr_clip1, r_v2, same_ref_wav=ref_clip1 if same_txt else None)

        for cid, _, _ in conds:
            print(f"[{key} | {cid}]: {row['metrics'][cid]}")
        trial_rows.append(row)

    ref_prev_uri = _wav_data_uri(WELT_REF_DIR / "welt_ref_preview.wav")
    ref_c1_uri = _wav_data_uri(WELT_REF_DIR / "VO_ZH_Archive_Welt_1.wav")
    base_f_uri = _wav_data_uri(p_base_f)
    base_m_uri = _wav_data_uri(p_base_m)

    cards_html = []
    tr_html = [
        f"<tr><td>base · <b>BZNSYP 女声纯净底座</b></td><td>{m_base_f['dur']:.2f}s</td><td>{m_base_f['f0_p50']:.1f} Hz</td>"
        f"<td>{m_base_f['contr']:.2f} dB</td><td>{m_base_f['flux']:.2f}</td><td>{m_base_f['vsep']:.4f}</td><td>{m_base_f['dsep']:.4f}</td>"
        f"<td>{m_base_f['uv_hl']:+.2f} dB</td><td>{m_base_f['b2_hz']:.1f} Hz</td><td>{m_base_f['p12_ratio']:.3f}</td><td>{m_base_f['bz']:.3f}</td><td>—</td><td>—</td></tr>",
        f"<tr><td>base · <b>Male v2 男声纯净底座</b></td><td>{m_base_m['dur']:.2f}s</td><td>{m_base_m['f0_p50']:.1f} Hz</td>"
        f"<td>{m_base_m['contr']:.2f} dB</td><td>{m_base_m['flux']:.2f}</td><td>{m_base_m['vsep']:.4f}</td><td>{m_base_m['dsep']:.4f}</td>"
        f"<td>{m_base_m['uv_hl']:+.2f} dB</td><td>{m_base_m['b2_hz']:.1f} Hz</td><td>{m_base_m['p12_ratio']:.3f}</td><td>{m_base_m['bz']:.3f}</td><td>—</td><td>—</td></tr>",
    ]

    for r in trial_rows:
        c1_extra = (
            f'<label class="player ref"><span>真人原声（Clip 1 同台词）</span><audio controls preload="metadata" src="{ref_c1_uri}"></audio></label>'
            if r["key"] == "welt_clip1" else ""
        )
        cards_html.append(f"""
<article class="card trial">
  <h3>{html_lib.escape(r['title'])}</h3>
  <p class="transcript">{html_lib.escape(r['text']).replace(chr(10), '<br>')}</p>
  <div class="players">
    {c1_extra}
    <div class="ab-box" style="display:grid;gap:8px">
      <label class="player t2" data-role="tier2_fem_v9"><span>Tier 2: V9 女声底座 (95%)</span><audio controls preload="metadata" src="{r['uris']['tier2_fem_v9']}"></audio></label>
      <label class="player v1" data-role="tier3_v1_old"><span>Tier 3 v1: 旧版男声底座（含糊对照）</span><audio controls preload="metadata" src="{r['uris']['tier3_v1_old']}"></audio></label>
      <label class="player new" data-role="tier3_v2_new"><span>Tier 3 v2: 清晰男声底座 + 同性保真 V9 (95%)</span><audio controls preload="metadata" src="{r['uris']['tier3_v2_new']}"></audio></label>
    </div>
  </div>
</article>""")
        for cid, clabel, _ in conds:
            m = r["metrics"][cid]
            mel_s = f"{m['mel_lsd_db']:.3f}" if "mel_lsd_db" in m else "—"
            mcd_s = f"{m['mcd_cmn_db']:.3f}" if "mcd_cmn_db" in m else "—"
            tr_html.append(
                f"<tr><td>{html_lib.escape(r['key'])} · <b>{html_lib.escape(clabel)}</b></td>"
                f"<td>{m['dur']:.2f}s</td><td>{m['f0_p50']:.1f} Hz</td><td>{m['contr']:.2f} dB</td><td>{m['flux']:.2f}</td>"
                f"<td>{m['vsep']:.4f}</td><td>{m['dsep']:.4f}</td><td>{m['uv_hl']:+.2f} dB</td>"
                f"<td>{m['b2_hz']:.1f} Hz</td><td>{m['p12_ratio']:.3f}</td><td>{m['bz']:.3f}</td>"
                f"<td>{mel_s}</td><td>{mcd_s}</td></tr>"
            )

    html_doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PyBotTTS · Tier 3 v2 男声底座清晰度调优三方对照</title>
<style>
:root {{ color-scheme:light; --paper:#f3f5f8; --ink:#0f172a; --muted:#475569; --line:#dce3ec; --accent:#0f766e; --card:#ffffff; --refbg:#eff6ff; }}
* {{ box-sizing:border-box }}
body {{ margin:0; color:var(--ink); background:var(--paper); font:15px/1.6 "Source Sans 3","Microsoft YaHei",system-ui,sans-serif }}
main {{ max-width:1120px; margin:auto; padding:28px 16px }}
h1 {{ margin:0 0 .4rem; color:#115e59; font-size:1.75rem }}
.sub {{ color:var(--muted); margin:0 0 1rem; font-size:.93rem }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px; margin:1rem 0; box-shadow:0 2px 10px rgba(0,0,0,.03) }}
.transcript {{ background:#f8fafc; border-left:3px solid var(--accent); padding:.55rem .8rem; border-radius:6px; margin:.5rem 0 .8rem }}
.player {{ display:grid; grid-template-columns:20.5em minmax(0,1fr); align-items:center; gap:10px; padding:6px 10px; border-radius:8px }}
.player.ref {{ background:var(--refbg) }}
.player.t2 {{ background:#fefce8; border:1px solid #fde68a }}
.player.v1 {{ background:#fef2f2; border:1px solid #fecaca }}
.player.new {{ background:#ecfdf5; border:1px solid #a7f3d0 }}
.player span {{ font-weight:700; font-size:.88rem }}
audio {{ width:100%; height:36px }}
button {{ font:inherit; padding:.4rem .9rem; border-radius:8px; border:1px solid #5eead4; background:white; color:var(--accent); font-weight:600; cursor:pointer }}
button.primary {{ background:var(--accent); color:white; border-color:var(--accent) }}
table {{ width:100%; border-collapse:collapse; font-size:.82rem }}
th,td {{ padding:.42rem .48rem; border-bottom:1px solid var(--line); text-align:left; white-space:nowrap }}
th {{ background:#f0fdfa; color:#115e59 }}
@media (max-width:720px) {{ .player {{ grid-template-columns:1fr }} }}
</style>
</head>
<body>
<main>
  <h1>PyBotTTS · Tier 3 v2 男声底座清晰度调优三方对照</h1>
  <p class="sub">针对“说话含糊不清，不如女生了”的问题定位并修复了 5 个根因：(1) 合并 <code>SSB0073 + SSB0139</code> 双男声（930 训练句），切回与女声底座一致的 <code>analyze_v9 + _patch_unsmoothed_uv_env</code>（<code>is_trueenv=False</code>）；(2) 裁掉浊韵母前清辅音拖尾並过滤异常对齐（保留 95.2% 纯净韵母）；(3) 用 <code>0.90</code> 男声腔道缩放移植 BZNSYP 清辅音起音与时序，并用 4 共振峰 PCHIP 补全长尾稀有音节（<code>exact_oft</code> 与 <code>on_of</code> 100% 命中）；(4) 用 16 句标点散文回采对齐合成空间的 <code>base_speaker_profile_male.json</code>；(5) 在 <code>adapter.py</code> 加入同性男声 V9 保真分支（<code>k_top=3</code>、适度 LSF 保留与 <code>lsf_cep_cw</code> 共振峰对比度恢复）。严格 <b>0.0 MB</b> 神经网络。</p>

  <article class="card">
    <h3>0. 底座纯净直出对照（未套任何音色克隆）</h3>
    <p class="transcript">{html_lib.escape(base_txt)}</p>
    <div style="display:grid;gap:8px">
      <label class="player ref"><span>瓦尔特原声参考（6 句混剪）</span><audio controls preload="metadata" src="{ref_prev_uri}"></audio></label>
      <label class="player t2"><span>BZNSYP 女声底座（纯净直出）</span><audio controls preload="metadata" src="{base_f_uri}"></audio></label>
      <label class="player new"><span>原生男声底座 v2（纯净直出）</span><audio controls preload="metadata" src="{base_m_uri}"></audio></label>
    </div>
  </article>

  <section class="card">
    <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
      <button type="button" id="blind-btn">切换盲听乱序（当前：已标明版本）</button>
    </div>
  </section>

  {"".join(cards_html)}

  <section class="card" style="overflow-x:auto">
    <h3 style="margin-top:0">清晰度与物理声学对比表（真人 Clip 1 标尺：B2=150.4 Hz, F0=107.8 Hz）</h3>
    <table>
      <thead><tr><th>样本 · 版本</th><th>时长</th><th>F0 p50</th><th>对比度</th><th>flux</th><th>元音分离 vsep</th><th>微细节 dsep</th><th>清音高频比</th><th>B2 带宽</th><th>1-2k 对比比</th><th>buzz</th><th>Mel-LSD</th><th>MCD-CMN</th></tr></thead>
      <tbody>{"".join(tr_html)}</tbody>
    </table>
  </section>
</main>
<script>
(function(){{
  const btn = document.getElementById('blind-btn');
  const labels = {{
    tier2_fem_v9: 'Tier 2: V9 女声底座 (95%)',
    tier3_v1_old: 'Tier 3 v1: 旧版男声底座（含糊对照）',
    tier3_v2_new: 'Tier 3 v2: 清晰男声底座 + 同性保真 V9 (95%)',
  }};
  let blind = false;
  btn.addEventListener('click', () => {{
    blind = !blind;
    document.querySelectorAll('.ab-box').forEach(box => {{
      const rows = Array.from(box.children);
      if (blind) {{
        rows.sort(() => Math.random() - 0.5).forEach((el, i) => {{
          box.appendChild(el);
          el.querySelector('span').textContent = '盲听样本 ' + String.fromCharCode(65 + i);
          el.classList.remove('new', 't2', 'v1');
        }});
      }} else {{
        const ord = ['tier2_fem_v9', 'tier3_v1_old', 'tier3_v2_new'];
        rows.sort((a, b) => ord.indexOf(a.dataset.role) - ord.indexOf(b.dataset.role));
        rows.forEach(el => {{
          box.appendChild(el);
          const role = el.dataset.role;
          el.querySelector('span').textContent = labels[role];
          if (role === 'tier2_fem_v9') el.classList.add('t2');
          if (role === 'tier3_v1_old') el.classList.add('v1');
          if (role === 'tier3_v2_new') el.classList.add('new');
        }});
      }}
    }});
    btn.textContent = blind ? '揭晓答案（还原三版本名称）' : '切换盲听乱序（当前：已标明版本）';
    btn.classList.toggle('primary', blind);
  }});
}})();
</script>
</body>
</html>
"""
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html_doc, encoding="utf-8")
    print(f"\nSaved Tier 3 v2 A/B HTML: {OUT_HTML} ({OUT_HTML.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
