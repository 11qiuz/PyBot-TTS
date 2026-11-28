"""HSR 角色长句音色克隆 A/B：baseline vs 共振峰迁移(release)。

用户 2026-11-26："做点长句对比……可以继续做 hsr 的对比，那个音色比较显著"。
同一段长文本、同一 HSR profile，唯一变量是 ceiling preset：
  - baseline: formant_xfer=0（原冻结共振峰）
  - release:  formant_xfer=0.5（按帧迁移目标 codebook 的共振峰）
Welt(男声~108Hz) / Sparkle(女声~280Hz) 两个角色音色差异显著。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from exp_20_pybot_larynx import SAMPLES_DIR, SR  # noqa: E402
from exp_20_pybot_larynx.clone import VoiceCloneProfile, apply_clone_to_control, load_base_speaker_profile  # noqa: E402
from exp_20_pybot_larynx.clone.profile import decode_manifold_codebook_b64  # noqa: E402
from exp_20_pybot_larynx.acoustics.knowledge_stage7 import (  # noqa: E402
    DEFAULT_UV_LEVEL_BOOST_DB_S7,
    STAGE7_KNOWLEDGE_PATH,
    AcousticKnowledgeStage7,
)
from exp_20_pybot_larynx.arbiter import Arbiter  # noqa: E402
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2  # noqa: E402
from exp_20_pybot_larynx.rules import default_stage5_rules  # noqa: E402
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm, _write_pcm16_wav  # noqa: E402
from exp_v15_bznsyp_tts.index_bznsyp_v15 import load_speaker_assets_v15  # noqa: E402
from pybot_webui.crossling import build_utterance_control  # noqa: E402
from pybot_webui.presets import VoiceParams  # noqa: E402

PROFILE_DIR = REPO / "pybot_webui" / "clone_profiles"
OUT_DIR = SAMPLES_DIR / "hsr_long_ab"
OUT_PAGE = REPO / "exp_20_pybot_larynx" / "listen_hsr_long.html"

LONG_TEXT = (
    "有一年圣诞节，室友和女朋友约会去了，我一个人在房间里。"
    "我把浴室的灯打开，把热水打开，浴室里就雾气腾腾透出光亮，像一个神迹显现。"
    "我在隔着一个客厅的房间里上网，发帖子，发微博，假装自己正在等一个女人洗完澡，"
    "出来陪我做爱，但其实水是我开的，浴室里没人。"
)
# 保守节选：仅前两段，跳过成人向内容
SAFE_TEXT = (
    "有一年圣诞节，室友和女朋友约会去了，我一个人在房间里。"
    "我把浴室的灯打开，把热水打开，浴室里就雾气腾腾透出光亮，像一个神迹显现。"
)

ROLES = {
    "welt": ("hsr_welt_zh", "瓦尔特·杨 (Welt, CV彭博) 深沉男中低音"),
    "sparkle": ("hsr_sparkle_zh", "花火 (Sparkle, CV赵爽) 清亮女高音"),
}


def _synth(text: str, profile: VoiceCloneProfile, base_prof, kb7, arbiter, rules5, coh, ceiling: str, seed: int):
    vp = VoiceParams(glottal_mode="dynamic_coherent", crossling_mode="auto", seed=seed,
                     imitation_strength=0.88, clone_f0=True)
    t0 = time.perf_counter()
    base_ctrl, meta = build_utterance_control(text, f"hsr_{ceiling}_{seed}", kb7, arbiter, rules5, vp)
    cloned, eff_ph, diag = apply_clone_to_control(
        base_ctrl, base_prof, profile, strength=0.88, clone_f0=True, clone_glottal=True,
        base_coherent_phasor=coh, ceiling=ceiling,
    )
    subh = float(max(float(meta.get("subharm_strength", 0.0)), float(diag.get("recommended_subharm_strength", 0.0))))
    wav = synthesize_larynx_v2(
        cloned,
        glottal_mode="dynamic_coherent",
        coherent_phasor=eff_ph,
        subharm_strength=subh,
        uv_level_boost_db=DEFAULT_UV_LEVEL_BOOST_DB_S7,
        seed=seed,
    )
    rtf = (time.perf_counter() - t0) / max(1e-6, len(wav) / SR)
    return _rms_norm(wav, target_dbfs=-20.0), rtf, diag


def run() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    kb7 = AcousticKnowledgeStage7.load(STAGE7_KNOWLEDGE_PATH)
    arbiter = Arbiter()
    rules5 = default_stage5_rules()
    base_prof = load_base_speaker_profile()
    assets = load_speaker_assets_v15()
    coh = np.asarray(assets["glottal_bank"].coherent_phasor, dtype=np.complex128)

    results = []
    for role, (pid, desc) in ROLES.items():
        prof = VoiceCloneProfile.from_json((PROFILE_DIR / f"{pid}.json").read_text(encoding="utf-8"))
        cb_v, cb_b, cb_u, tv_std = decode_manifold_codebook_b64(prof.manifold_codebook_b64)
        info = {
            "role": role, "desc": desc, "f0": prof.f0_median_hz,
            "f1": prof.f1_median_hz, "f2": prof.f2_median_hz, "f3": prof.f3_median_hz,
            "kv": len(cb_v), "ku": len(cb_u), "text": SAFE_TEXT,
        }
        for ceiling in ("baseline", "release"):
            wav, rtf, diag = _synth(SAFE_TEXT, prof, base_prof, kb7, arbiter, rules5, coh, ceiling, seed=8801)
            fn = f"{role}_{ceiling}.wav"
            _write_pcm16_wav(OUT_DIR / fn, wav, sr=SR)
            info[f"{ceiling}_rtf"] = round(rtf, 4)
            info[f"{ceiling}_diag"] = {k: diag.get(k) for k in ("vtln_mode", "manifold_mode", "lsf_xfer", "codebook_kv")}
            print(f"{role}/{ceiling}: rtf={rtf:.4f} diag={info[f'{ceiling}_diag']}", flush=True)
        results.append(info)

    payload = json.dumps(results, ensure_ascii=False)
    html = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HSR 角色长句音色克隆 A/B · 共振峰迁移</title>
<style>
*{box-sizing:border-box}
body{font:15px/1.65 "Microsoft YaHei",system-ui,sans-serif;color:#eef1f4;background:#11151c;max-width:1040px;margin:1.6rem auto;padding:0 1rem}
h1{font-size:1.35rem}.hint{color:#9fb0c4;font-size:.9rem}
.card{background:#19202b;border:1px solid #293345;padding:1rem 1.2rem;margin:1rem 0;border-radius:10px}
.card.welt{border-color:#60a5fa}.card.sparkle{border-color:#fb7185}
.card h3{margin:.1rem 0 .5rem;font-size:1.05rem;color:#f8fafc}
.meta{color:#93c5fd;font-size:.85rem;margin:.3rem 0}
.text{background:#0f1620;border-left:3px solid #60a5fa;padding:.5rem .8rem;border-radius:4px;margin:.5rem 0;color:#dbeafe;font-size:.92rem}
.row{display:flex;align-items:center;gap:.9rem;padding:.45rem 0;flex-wrap:wrap}
.row b{width:7.5rem;display:inline-block;color:#cbd5e1}
audio{width:min(100%,34rem);height:36px}
</style></head><body>
<h1>HSR 角色长句 · 音色克隆 A/B</h1>
<p class="hint">同一段长文本、同一角色 profile，唯一变量是<b>共振峰迁移</b>：baseline = 冻结（旧），release = 按帧迁移目标 codebook 的共振峰（新）。
两个角色音色差异显著（Welt 深沉男声 / Sparkle 清亮女声）。先听 baseline 再听 release，比音色像不像角色。</p>
<div id="root"></div>
<script>
const R=__PAYLOAD__;
function render(){const root=document.getElementById('root');
 R.forEach(g=>{const card=document.createElement('div');card.className='card '+g.role;
  const h=document.createElement('h3');h.textContent=g.desc;card.append(h);
  const m=document.createElement('div');m.className='meta';
  m.textContent=`F0 ${g.f0}Hz · F1/F2/F3 ${g.f1}/${g.f2}/${g.f3}Hz · 码本 ${g.kv}V/${g.ku}U · RTF ${g.baseline_rtf}/${g.release_rtf}`;card.append(m);
  const t=document.createElement('div');t.className='text';t.textContent='台词：'+g.text;card.append(t);
  const rr=document.createElement('div');rr.className='row';const rb=document.createElement('b');rb.textContent='🎯 真人音色锚点';rr.append(rb);
  const ra=document.createElement('audio');ra.controls=true;ra.preload='none';ra.src='samples/hsr_long_ab/real_'+g.role+'.wav';rr.append(ra);
  const rt=document.createElement('span');rt.className='meta';rt.textContent='(不同台词，仅供音色对照)';rr.append(rt);card.append(rr);
  [['baseline (V4旧)','baseline'],['release V5 LSF共振峰迁移(新)','release']].forEach(([lb,k])=>{
   const row=document.createElement('div');row.className='row';const b=document.createElement('b');b.textContent=lb;row.append(b);
   const a=document.createElement('audio');a.controls=true;a.preload='none';a.src='samples/hsr_long_ab/'+g.role+'_'+k+'.wav';row.append(a);card.append(row);});
  root.append(card);});}
render();
</script></body></html>
"""
    OUT_PAGE.write_text(html.replace("__PAYLOAD__", payload), encoding="utf-8")
    print("wrote", OUT_PAGE)
    return {"results": results}


if __name__ == "__main__":
    run()
