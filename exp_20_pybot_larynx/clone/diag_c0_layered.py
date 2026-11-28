"""C0 式分层诊断：真人 / C0-oracle 重合成 / 当前克隆，同句对照。

用户 2026-11-26："做一个像之前 C0 一样的操作，比较一下" + "音色像就是一切"。
目的：把"音色不像"拆成两层——
  L0 Real          真人原声
  L1 C0-oracle     从真人提 f0/env/bap 直接重合成（合成器音色上界，与文本无关）
  L2 TTS-clone     当前文本->control->profile 迁移流程（demo 已有的同句 wav）
若 L1 像真人而 L2 不像 => 瓶颈在"文本->control/迁移"，不在声码器。
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
import sys
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from exp_20_pybot_larynx import SAMPLES_DIR, SR  # noqa: E402
from exp_20_pybot_larynx.judge import evaluate_utterance  # noqa: E402
from exp_20_pybot_larynx.larynx.synth import LarynxControl, synthesize_larynx  # noqa: E402
from exp_v9_clarity_pro.hnm_v9 import analyze_v9  # noqa: E402
from exp_v12_natural_vocoder.v12_bank import _patch_unsmoothed_uv_env  # noqa: E402
from exp_v15_bznsyp_tts.index_bznsyp_v15 import load_speaker_assets_v15  # noqa: E402
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm, _write_pcm16_wav  # noqa: E402
from exp_v6_vocoder import vocoder as v6_voc  # noqa: E402

REF_DIR = REPO / "exp_20_pybot_larynx/samples_stage13_multilingual/welt_demo/ref_wav"
DEMO_DIR = REPO / "exp_20_pybot_larynx/samples_stage13_multilingual/hsr_clone_demo"
OUT_SAMPLES = SAMPLES_DIR / "c0_diag"
OUT_PAGE = REPO / "exp_20_pybot_larynx/listen_c0_diag.html"


def _trim(x: np.ndarray) -> np.ndarray:
    pk = float(np.max(np.abs(x))) if x.size else 0.0
    if pk <= 1e-6:
        return x
    idx = np.where(np.abs(x) >= 0.02 * pk)[0]
    if idx.size == 0:
        return x
    return x[max(0, int(idx[0]) - 480): min(len(x), int(idx[-1]) + 480)]


def run() -> dict:
    OUT_SAMPLES.mkdir(parents=True, exist_ok=True)
    assets = load_speaker_assets_v15()
    coh = np.asarray(assets["glottal_bank"].coherent_phasor, dtype=np.complex128)
    groups = []

    refs = sorted(REF_DIR.glob("VO_ZH_Archive_Welt_*.wav"))
    for i, p in enumerate(refs[:4]):
        stem = p.stem
        x, sr = v6_voc.read_wav_mono(str(p))
        assert sr == SR
        ref = _rms_norm(_trim(x), target_dbfs=-20.0)

        fv9, bgt8 = analyze_v9(ref, sr=SR)
        feats = _patch_unsmoothed_uv_env(ref, fv9, sr=SR, n_fft=1024)
        bap6 = np.concatenate([feats.bap[:, :4], bgt8], axis=1)
        ctrl = LarynxControl(
            f0_hz=feats.f0_hz, voiced=feats.voiced, log_env=feats.log_env, bap=bap6, n_samples=len(ref)
        )
        t0 = time.perf_counter()
        c0 = _rms_norm(synthesize_larynx(ctrl, glottal_mode="parametric_lf", seed=1), target_dbfs=-20.0)
        rtf = (time.perf_counter() - t0) / max(1e-6, len(c0) / SR)

        ev_c0 = evaluate_utterance(c0, ref, rtf=rtf, sr=SR)
        _write_pcm16_wav(OUT_SAMPLES / f"{stem}_real.wav", ref, sr=SR)
        _write_pcm16_wav(OUT_SAMPLES / f"{stem}_c0.wav", c0, sr=SR)
        groups.append({
            "stem": stem, "text": "(该句为 Welt 游戏原声台词)",
            "c0_mel": ev_c0["mel_lsd_db"], "c0_mcd": ev_c0["mcd_db"], "c0_hnr": ev_c0["hnr_voiced_db"],
            "has_tts": False, "tts_file": None,
        })
        print(f"{stem}: C0 mel={ev_c0['mel_lsd_db']} mcd={ev_c0['mcd_db']}", flush=True)

    # Existing V4 same-text demo (clip1) mapped to Welt_1 if present
    v4_clip = DEMO_DIR / "welt_v4_clip1_same_text.wav"
    if v4_clip.exists():
        (OUT_SAMPLES / "welt_v4_clip1_same_text.wav").write_bytes(v4_clip.read_bytes())
        # compare against Welt_1 reference
        ref1, _ = v6_voc.read_wav_mono(str(REF_DIR / "VO_ZH_Archive_Welt_1.wav"))
        ref1 = _rms_norm(_trim(ref1), target_dbfs=-20.0)
        tts, _ = v6_voc.read_wav_mono(str(v4_clip))
        tts = _rms_norm(tts, target_dbfs=-20.0)
        if abs(len(tts) - len(ref1)) < SR * 2:  # roughly same length
            ev_tts = evaluate_utterance(tts, ref1, rtf=0.0, sr=SR)
            for g in groups:
                if g["stem"] == "VO_ZH_Archive_Welt_1":
                    g["has_tts"] = True
                    g["tts_file"] = "welt_v4_clip1_same_text.wav"
                    g["tts_mel"] = ev_tts["mel_lsd_db"]
                    g["tts_mcd"] = ev_tts["mcd_db"]
                    print(f"V4-clip1 vs real1: mel={ev_tts['mel_lsd_db']} mcd={ev_tts['mcd_db']}", flush=True)

    payload = json.dumps(groups, ensure_ascii=False)
    html = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>C0 分层诊断：真人 vs C0-oracle vs 当前克隆</title>
<style>
*{box-sizing:border-box}
body{font:15px/1.6 "Microsoft YaHei",system-ui,sans-serif;color:#eef1f4;background:#11151c;max-width:1000px;margin:1.6rem auto;padding:0 1rem}
h1{font-size:1.3rem}.hint{color:#9fb0c4;font-size:.9rem}
.card{background:#19202b;border:1px solid #293345;padding:1rem 1.2rem;margin:1rem 0;border-radius:10px}
.card h3{margin:.1rem 0 .6rem;font-size:1rem;color:#cfe0ff}
.row{display:flex;align-items:center;gap:.9rem;padding:.4rem 0;flex-wrap:wrap}
.row b{width:8rem;display:inline-block;color:#cbd5e1}
audio{width:min(100%,30rem);height:36px}
.metric{color:#fbbf24;font-size:.82rem}
</style></head><body>
<h1>C0 分层诊断 · Welt 音色</h1>
<p class="hint">逐句同段对照：<b>真人</b> / <b>C0-oracle</b>（从真人提 f0/包络/BAP 直接重合成，合成器音色上界）/ <b>V4 克隆</b>（仅 clip1 有同句）。
Mel-LSD（dB）越小越接近真人。若 C0-oracle 听起来就像真人，说明声码器没问题、瓶颈在"文本→声学/音色迁移"。</p>
<div id="root"></div>
<script>
const G=__PAYLOAD__;
function render(){const r=document.getElementById('root');
 G.forEach(g=>{const c=document.createElement('div');c.className='card';const h=document.createElement('h3');h.textContent=g.stem;c.append(h);
  [['真人 Real','real',null],['C0-oracle 重合成','c0',g.c0_mel]].forEach(([lb,k,m])=>{const row=document.createElement('div');row.className='row';
   const b=document.createElement('b');b.textContent=lb;row.append(b);const a=document.createElement('audio');a.controls=true;a.preload='none';a.src='samples/c0_diag/'+g.stem+'_'+k+'.wav';row.append(a);
   if(m!==null){const s=document.createElement('span');s.className='metric';s.textContent='Mel-LSD '+m+' dB';row.append(s);}c.append(row);});
  if(g.has_tts){const row=document.createElement('div');row.className='row';const b=document.createElement('b');b.textContent='V4 克隆(同句)';row.append(b);
   const a=document.createElement('audio');a.controls=true;a.preload='none';a.src='samples/c0_diag/'+g.tts_file;row.append(a);
   const s=document.createElement('span');s.className='metric';s.textContent='Mel-LSD '+g.tts_mel+' dB';row.append(s);c.append(row);}
  r.append(c);});}
render();
</script></body></html>
"""
    OUT_PAGE.write_text(html.replace("__PAYLOAD__", payload), encoding="utf-8")
    print("wrote", OUT_PAGE)
    return {"groups": groups}


if __name__ == "__main__":
    run()
