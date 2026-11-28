"""同文本 Mel-CD 克隆诊断：用真人原文合成克隆，衡量频谱包络层面的“像不像”。

与 verify_clone.py 的区别（用户 2026-11-26 反馈“指标找错了”）：
- verify_clone.py 只用 F0/tilt/HNR 单点误差 + 已饱和的识别率，区分度为零；
- 本脚本用项目现成的 judge.evaluate_utterance 计算 Mel-LSD / MCD（DTW 对齐），
  并且强制“同文本”——只在有真实文本的目标上做，否则 Mel-CD 无意义。

支持 PYBOT_CEILING=baseline|release 环境变量切换克隆预设，结果落盘到：
  clone_melcd_{preset}.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import SAMPLES_DIR, SR  # noqa: E402
from exp_20_pybot_larynx.acoustics.knowledge_stage5 import AcousticKnowledgeStage5  # noqa: E402
from exp_20_pybot_larynx.arbiter import Arbiter  # noqa: E402
from exp_20_pybot_larynx.clone import (  # noqa: E402
    apply_clone_to_control,
    extract_clone_profile_from_wavs,
    load_base_speaker_profile,
)
from exp_20_pybot_larynx.judge import evaluate_utterance, summarize_condition  # noqa: E402
from exp_20_pybot_larynx.larynx.synth import synthesize_larynx  # noqa: E402
from exp_20_pybot_larynx.rules import default_stage5_rules  # noqa: E402
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm, _write_pcm16_wav  # noqa: E402
from exp_v15_bznsyp_tts.index_bznsyp_v15 import load_speaker_assets_v15  # noqa: E402
from pybot_webui.crossling import build_utterance_control  # noqa: E402
from pybot_webui.presets import VoiceParams  # noqa: E402

MANIFEST_PATH = REPO_ROOT / "legacy" / "exp_v8_data" / "corpus" / "manifest.json"
EXT_INDEX_PATH = REPO_ROOT / "legacy" / "pybot_tts_v2_recorded" / "extended" / "index.json"
OUT_DIR = Path(__file__).parent
CEILING_PRESET = os.environ.get("PYBOT_CEILING", "release")


def _index_path(raw: str) -> Path:
    """Resolve a corpus path, including Windows paths recorded in a different checkout."""
    p = Path(raw)
    if p.exists():
        return p
    parts = Path(raw.replace("\\", "/")).parts
    if "pybot_tts_v2_recorded" in parts:
        tail = Path(*parts[parts.index("pybot_tts_v2_recorded"):])
        for base in (REPO_ROOT / "legacy", REPO_ROOT):
            if (base / tail).exists():
                return base / tail
    return p


def _read_wav(path: Path) -> np.ndarray:
    from exp_v6_vocoder import vocoder as v6_voc

    x, sr = v6_voc.read_wav_mono(str(path))
    assert sr == SR, f"{path}: sr={sr}"
    return x


def _active_slice(x: np.ndarray, start: int | None, stop: int | None) -> np.ndarray:
    if start is not None and stop is not None:
        return x[start:stop]
    pk = float(np.max(np.abs(x))) if x.size else 0.0
    if pk <= 1e-6:
        return x
    idx = np.where(np.abs(x) >= 0.02 * pk)[0]
    if idx.size == 0:
        return x
    lo, hi = int(idx[0]), int(idx[-1]) + 1
    margin = int(0.02 * SR)
    return x[max(0, lo - margin): min(len(x), hi + margin)]


def _synth_same_text(
    text: str,
    utt_id: str,
    kb5: AcousticKnowledgeStage5,
    arbiter: Arbiter,
    rules5: list[Any],
    base_prof,
    tgt_prof,
    coh_phasor: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    vp = VoiceParams(glottal_mode="speaker_coherent", crossling_mode="auto", seed=seed)
    base_ctrl, _ = build_utterance_control(text, utt_id, kb5, arbiter, rules5, vp)
    cloned, eff_ph, diag = apply_clone_to_control(
        base_ctrl, base_prof, tgt_prof, strength=0.90, clone_f0=True, clone_glottal=True,
        base_coherent_phasor=coh_phasor, ceiling=CEILING_PRESET,
    )
    wav = synthesize_larynx(cloned, glottal_mode="speaker_coherent", coherent_phasor=eff_ph, seed=seed)
    dt = time.perf_counter() - t0
    rtf = dt / max(1e-6, len(wav) / float(SR))
    return _rms_norm(wav, target_dbfs=-20.0), rtf


def _render_ab_page(rows: list[dict[str, Any]], out_path: Path) -> None:
    """同文本逐条 A/B 试听页：真人 Reference 与 baseline/release 克隆说的是同一句话。"""
    groups = [
        {"id": r["id"], "speaker": r["speaker"], "lang": r["lang"], "text": r["text"],
         "mel_b": r["mel_lsd_db"], "mel_r": None}
        for r in rows
    ]
    payload = json.dumps(groups, ensure_ascii=False)
    html = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>同文本克隆 A/B 对照 · Mel-CD 诊断</title>
<style>
*{box-sizing:border-box}
body{font:15px/1.6 "Microsoft YaHei",system-ui,sans-serif;color:#eef1f4;background:#11151c;max-width:1080px;margin:1.6rem auto;padding:0 1rem}
h1{font-size:1.35rem} .hint{color:#9fb0c4;font-size:.9rem}
.card{background:#19202b;border:1px solid #293345;padding:1rem 1.2rem;margin:1rem 0;border-radius:10px}
.card h3{margin:.1rem 0 .5rem;font-size:1rem;color:#cfe0ff}
.text{background:#0f1620;border-left:3px solid #60a5fa;padding:.5rem .8rem;border-radius:4px;margin:.5rem 0;color:#dbeafe}
.row{display:flex;align-items:center;gap:.9rem;padding:.4rem 0}
.row b{width:5.5rem;display:inline-block;color:#cbd5e1}
audio{width:min(100%,32rem);height:36px}
.metric{color:#fbbf24;font-size:.82rem}
.bad{color:#f87171} .good{color:#4ade80}
</style></head><body>
<h1>同文本音色克隆 A/B 对照</h1>
<p class="hint">每条：<b>真人 Reference</b> 与两个克隆说的是<b>同一句话</b>。先听真人，再切 baseline / release 比较谁更像。
mel 数字越小越接近真人频谱包络（Mel-LSD, dB）。样本已统一 -20 dBFS。</p>
<div id="root"></div>
<script>
const GROUPS = __PAYLOAD__;
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function render(){
  const root=document.getElementById('root');
  GROUPS.forEach(g=>{
    const card=document.createElement('div');card.className='card';
    const h=document.createElement('h3');h.textContent=g.speaker+' · '+g.id+' ('+g.lang+')';card.append(h);
    const t=document.createElement('div');t.className='text';t.textContent=g.text;card.append(t);
    [['真人 Reference','ref'],['baseline 克隆','baseline'],['release 克隆','release']].forEach(([label,k])=>{
      const row=document.createElement('div');row.className='row';
      const b=document.createElement('b');b.textContent=label;row.append(b);
      const au=document.createElement('audio');au.controls=true;au.preload='none';
      au.src='samples/'+k+'_'+g.id+'.wav';row.append(au);
      if(k==='baseline'){const m=document.createElement('span');m.className='metric';m.textContent='Mel-LSD '+g.mel_b.toFixed(2)+' dB';row.append(m);}
      card.append(row);
    });
    root.append(card);
  });
}
render();
</script></body></html>
"""
    out_path.write_text(html.replace("__PAYLOAD__", payload), encoding="utf-8")


def run() -> dict[str, Any]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ext = json.loads(EXT_INDEX_PATH.read_text(encoding="utf-8"))
    kb5 = AcousticKnowledgeStage5.load()
    arbiter = Arbiter()
    rules5 = default_stage5_rules()
    base_prof = load_base_speaker_profile()
    assets = load_speaker_assets_v15()
    coh_phasor = np.asarray(assets["glottal_bank"].coherent_phasor, dtype=np.complex128)

    # Collect targets WITH real text: extended ZH (SSB0502/1593) + EN (bdl/slt).
    targets: list[dict[str, Any]] = []
    for u in ext["utterances"]:
        if u.get("speaker") in ("SSB0502", "SSB1593") and u.get("text"):
            targets.append({
                "speaker": u["speaker"], "id": u["id"], "text": u["text"],
                "path": _index_path(u["path"]), "start": int(u["active_start"]), "stop": int(u["active_stop"]),
                "lang": "zh",
            })
    en_by_spk: dict[str, list[dict[str, Any]]] = {}
    for u in manifest["english"]["utterances"]:
        if u["speaker"] in ("bdl", "slt") and u.get("text"):
            en_by_spk.setdefault(u["speaker"], []).append(u)
    for spk, rows in en_by_spk.items():
        rows.sort(key=lambda r: r["id"])
        # prompt = first 3, heldout text = index 3 (never used as prompt)
        u = rows[3]
        targets.append({
            "speaker": spk, "id": u["id"], "text": u["text"],
            "path": REPO_ROOT / "legacy" / u["path"], "start": None, "stop": None,
            "lang": "en", "prompt_paths": [REPO_ROOT / "legacy" / r["path"] for r in rows[:3]],
        })
    for spk in ("SSB0502", "SSB1593"):
        spk_rows = [t for t in targets if t["speaker"] == spk]
        spk_rows.sort(key=lambda r: r["id"])
        # first 3 as prompt, rest as heldout text (never mix)
        prompts = [r["path"] for r in spk_rows[:3]]
        for t in spk_rows[3:]:
            t["prompt_paths"] = prompts
    targets = [t for t in targets if len(t.get("prompt_paths", [])) >= 1]

    rows: list[dict[str, Any]] = []
    for i, t in enumerate(targets):
        prof = extract_clone_profile_from_wavs(
            [str(p) for p in t["prompt_paths"]], name=f"{t['speaker']}_melcd", profile_id=f"{t['speaker']}_melcd"
        )
        ref = _active_slice(_read_wav(t["path"]), t["start"], t["stop"])
        ref = _rms_norm(ref, target_dbfs=-20.0)
        syn, rtf = _synth_same_text(
            t["text"], f"melcd_{t['speaker']}_{t['id']}", kb5, arbiter, rules5, base_prof, prof, coh_phasor, seed=7000 + i
        )
        SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
        _write_pcm16_wav(SAMPLES_DIR / f"{CEILING_PRESET}_{t['id']}.wav", syn, sr=SR)
        if not (SAMPLES_DIR / f"ref_{t['id']}.wav").exists():
            _write_pcm16_wav(SAMPLES_DIR / f"ref_{t['id']}.wav", ref, sr=SR)
        ev = evaluate_utterance(syn, ref, rtf=rtf, sr=SR)
        rows.append({
            "speaker": t["speaker"], "id": t["id"], "lang": t["lang"],
            "text": t["text"], "rtf": round(rtf, 4),
            "mel_lsd_db": ev["mel_lsd_db"], "mcd_db": ev["mcd_db"], "mcd_cmn_db": ev["mcd_cmn_db"],
            "f0_mae_st": ev["f0_mae_st"], "hnr_voiced_db": ev["hnr_voiced_db"],
            "sanity_ok": ev["sanity_ok"],
        })
        print(f"[{i+1}/{len(targets)}] {t['speaker']}/{t['id']} mel_lsd={ev['mel_lsd_db']} mcd={ev['mcd_db']}", flush=True)

    summary = summarize_condition(rows)
    doc = {"ceiling": CEILING_PRESET, "n": len(rows), "summary": summary, "rows": rows}
    out = OUT_DIR / f"clone_melcd_{CEILING_PRESET}.json"
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)
    return doc


if __name__ == "__main__":
    run()
