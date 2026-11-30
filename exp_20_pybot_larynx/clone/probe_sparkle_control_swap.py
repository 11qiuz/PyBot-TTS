"""Cross V10 and same-utterance recorded controls on a fixed reference clock.

python -m exp_20_pybot_larynx.clone.probe_sparkle_control_swap
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import fields
import json
from pathlib import Path

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.acoustics.knowledge_stage7 import AcousticKnowledgeStage7, STAGE7_KNOWLEDGE_PATH
from exp_20_pybot_larynx.clone.probe_english_envelope import log_level
from exp_20_pybot_larynx.clone.probe_english_resynthesis_gap import path_positions, retime
from exp_20_pybot_larynx.clone.probe_zh_final_coverage import DEMO, listen_levels, load_clips, plan
from exp_20_pybot_larynx.clone.profile import extract_clone_profile, load_base_speaker_profile
from exp_20_pybot_larynx.clone.unit_selection import dtw_align_real_to_tts
from exp_20_pybot_larynx.clone.verify_clone_melcd import _rms_norm
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
from exp_v15_bznsyp_tts.index_bznsyp_v15 import load_speaker_assets_v15
from exp_v5_eval.metrics import check_wav_sanity, compute_spectral_distances
from pybot_webui.engine import encode_wav_bytes

TRAIN = ("s2_a", "s4_g", "s6_d")
ANCHOR = "s10_b"
TEST = ("s1_c", "s3_b")
ORDER = (("RR", "TR", "TT", "RT"), ("TT", "RT", "RR", "TR"))
# First letter is the origin of spectral shape, second is that of the three measured excitation fields.
MEASURED = ("f0_hz", "voiced", "bap")
LABEL = {"RR": "原声谱形 + C0 音高与激励参数（完整 C0）", "RT": "原声谱形 + 文字音高与激励参数",
         "TR": "文字谱形 + C0 音高与激励参数", "TT": "文字谱形 + 文字音高与激励参数（共用原声时轴和能量）"}


def equal(a, b):
    return np.array_equal(a, b)


def prepare_controls(clip, profile, kb, bp, phase):
    tts, _, settings, native = plan(clip, profile, kb, bp, phase)
    e, f, v, b = analyze_true_harmonic_env(_rms_norm(clip.wav), bap_scale=1.)
    ref = LarynxControl(f, v, e, b, n_samples=len(clip.wav))
    ir, it = dtw_align_real_to_tts(ref.log_env, ref.voiced, tts.log_env, tts.voiced)
    pos = path_positions(ir, it, len(f))
    mapped = retime(tts, pos, len(clip.wav))
    common = {**settings, "uv_level_boost_db": 0., "subharm_strength": 0.}
    levels = log_level(ref.log_env)
    text_shape = mapped.log_env + (levels - log_level(mapped.log_env))
    return ref, mapped, text_shape, common, native


def render_conditions(clip, profile, kb, bp, phase):
    ref, mapped, text_shape, common, native = prepare_controls(clip, profile, kb, bp, phase)
    c0 = synthesize_larynx_v2(ref, **common)
    levels = log_level(ref.log_env)
    wavs, scores = {"native": native, "real": clip.wav}, {}
    for k in LABEL:
        excitation = ref if k[1] == "R" else mapped
        ctrl = ref.copy()
        for name in MEASURED:
            setattr(ctrl, name, getattr(excitation, name).copy())
        ctrl.log_env = (ref.log_env if k[0] == "R" else text_shape).copy()
        assert all(equal(getattr(ctrl, x.name), getattr(excitation if x.name in MEASURED else ref, x.name))
                   for x in fields(ctrl) if x.name != "log_env")
        assert np.allclose(log_level(ctrl.log_env), levels, rtol=0, atol=2e-12)
        wavs[k] = synthesize_larynx_v2(ctrl, **common)
        assert len(wavs[k]) == len(clip.wav)
        assert check_wav_sanity(wavs[k], SR, expected_sr=SR)["ok"]
    assert equal(wavs["RR"], c0)
    assert len({encode_wav_bytes(wavs[k]) for k in LABEL}) == 4
    wavs = listen_levels(wavs)
    for k in ("native", *LABEL):
        scores[k] = round(compute_spectral_distances(wavs["real"], wavs[k], SR)["mel_lsd_db"], 4)
    return wavs, dict(text=clip.text, native_samples=len(native), reference_samples=len(clip.wav),
                      real_voiced_agreement=float(np.mean(ref.voiced == mapped.voiced)),
                      reference_clock_origin="same-utterance raw recording", mel_lsd=scores)


def player(name, wav):
    encoded = base64.b64encode(encode_wav_bytes(wav, SR)).decode("ascii")
    return f'<label class="audio"><span>{name}</span><audio controls preload="none" aria-label="{name}" src="data:audio/wav;base64,{encoded}"></audio></label>'


def radio(name, question, opts):
    return "<fieldset><legend>"+question+"</legend>"+"".join(
        f'<label><input type="radio" name="{name}" value="{v}">{v}</label>' for v in opts)+"</fieldset>"


def build(dest, audit):
    clips = {c.uid:c for c in load_clips(DEMO / "sparkle_manifest.json")}
    assert len({clips[k].source for k in (*TRAIN, *TEST, ANCHOR)}) == 6
    kb = AcousticKnowledgeStage7.load(STAGE7_KNOWLEDGE_PATH)
    bp = load_base_speaker_profile()
    phase = load_speaker_assets_v15()["glottal_bank"].coherent_phasor
    profile = extract_clone_profile([_rms_norm(clips[k].wav) for k in TRAIN],name="花火",profile_id="test_0")
    cards, native_examples, keys, reports = [], [], [], []
    anchor = player("花火原声", _rms_norm(clips[ANCHOR].wav, -21.5))
    for sentence, (uid, order) in enumerate(zip(TEST, ORDER),1):
        wavs, info = render_conditions(clips[uid], profile, kb, bp, phase)
        reports.append(info)
        panels=[]
        for letter,k in zip("ABCD", order):
            i = str(len(keys)+1)
            panels.append(f'<div class="trial" data-no="{i}">'+player(letter,wavs[k])+
                   radio("i"+i,"像花火吗？",["像","有点像","不像","拿不准"])+
                   radio("a"+i,"合成痕迹有多明显？",["没有","轻微","明显","拿不准"])+'</div>')
            keys.append([f"第{sentence}句 {letter}", LABEL[k]])
        cards.append(f'<section><h2>第{sentence}句 · {clips[uid].text}</h2>'+"".join(panels)+'</section>')
        native_examples.append(f'<h3>第{sentence}句 · {clips[uid].text}</h3>'+
                               player("真人录音",wavs["real"])+player("原生 V10",wavs["native"]))
    page=PAGE.replace("__ANCHOR__", anchor).replace("__TRIALS__","".join(cards)).replace(
        "__KEYS__",json.dumps(keys,ensure_ascii=False)).replace("__ENDPOINTS__","".join(native_examples))
    dest.write_text(page,encoding="utf-8")
    audit.parent.mkdir(parents=True, exist_ok=True)
    audit.write_text(json.dumps(dict(train=TRAIN,anchor=ANCHOR,tests=TEST,order=ORDER,sentences=reports),
                                ensure_ascii=False,indent=2),encoding="utf-8")
    return reports


PAGE=r"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>花火 · 同一句换发声参数</title><style>*{box-sizing:border-box}body{background:#f3f5f1;color:#1c2922;font:16px/1.5 "Microsoft YaHei",system-ui,sans-serif;margin:0}main{max-width:740px;margin:auto;padding:18px 14px}
h1{font-size:1.7rem}h2{font-size:1.2rem}h3{font-size:1rem}aside,section,.results{background:white;border:1px solid #c5d0c9;padding:12px 16px;border-radius:9px;margin:1rem 0}aside{border-left:4px solid #3c7558}.trial{border-top:1px solid #d4dbd4;padding:9px 0}.audio{display:flex;align-items:center;gap:.6rem;font-weight:bold;margin:.25rem 0}.audio span{min-width:4.6em}audio{width:min(78%,420px);height:35px}fieldset{border:0;display:inline-block;padding:0 .75rem 0 0;margin:.45rem 0 .05rem;vertical-align:top}fieldset label{display:inline-block;padding:.12rem .38rem .12rem 0;white-space:nowrap}legend{font-size:.93rem;font-weight:600}button{font:inherit;padding:.38rem .65rem;background:#e4eee7;border:1px solid #8da696;border-radius:6px;margin:.32rem .3rem .32rem 0}button:disabled{opacity:.45}textarea{width:100%;height:11em;font:inherit}details{margin:.7rem 0}small{display:block;color:#47594f}</style></head>
<body><main><h1>花火 · 同一句换发声参数</h1><p>先听花火说另一句，再听下面两组。每组的 A 到 D 说同一句话、时长相同。请分别记录声音像不像她，以及听到的合成痕迹有多明显。可以只做第一组，再复制记录。</p><aside>__ANCHOR__</aside>
__TRIALS__<div class="results"><p id="progress" aria-live="polite"></p><button id="copy">复制判断</button><button id="reveal" disabled>揭晓已完成的组</button><p id="message" aria-live="polite"></p><textarea id="record" aria-label="我的判断" readonly></textarea>
<details><summary>听独立端点：真人同句录音和原生 V10</summary><p>建议完成判断后再听。这里的 V10 保留自己的时长、逐帧能量、频谱倾斜、声门形状、周期和振幅抖动，并按原有设置渲染清音增益与次谐波。四格对照统一关闭这两个渲染选项。</p>__ENDPOINTS__</details>
<details><summary>怎么理解四种组合</summary><p>第一项改变逐帧频谱形状。第二项一起改变音高、清浊和六个频带的非周期度。各项的数值可以来自文字生成或同句原声分析。两项都来自原声的一格，输出与单独生成的完整 C0 重合成逐样本相同。</p><p>四项共用原声时轴和逐帧包络能量。文字参数通过同一条时间对齐路径映射到这条时轴。频谱倾斜、声门形状 Rd、周期和振幅抖动均固定为 C0 默认，渲染器的相位与随机种子一致。因此双文字的一项也是受控版本。真人频谱包络还带有声源和录音的特征，这个实验能定位合成器在哪一组输入上丢了信息。</p></details></div></main>
<script>const key=__KEYS__,done=new Set();const node=id=>document.getElementById(id);const val=n=>document.querySelector('input[name="'+n+'"]:checked')?.value||'未选';
function ready(s){return [1,2,3,4].every(j=>{const n=s*4+j;return val('i'+n)!=='未选'&&val('a'+n)!=='未选'})}
function update(){const lines=[],nums=[0,1];let votes=0;for(let n=1;n<=8;n++){const who=val('i'+n),fake=val('a'+n),s=Math.floor((n-1)/4);if(who!=='未选'&&fake!=='未选')votes++;if(who!=='未选'||fake!=='未选')lines.push(key[n-1][0]+'　身份 '+who+'　合成痕迹 '+fake+(done.has(s)?'　'+key[n-1][1]:''))}node('record').value=lines.join('\n');node('progress').textContent='已判断 '+votes+' / 8';node('reveal').disabled=!nums.some(s=>ready(s)&&!done.has(s))}
document.addEventListener('change',update);document.addEventListener('play',e=>document.querySelectorAll('audio').forEach(a=>{if(a!==e.target)a.pause()}),true);
node('reveal').onclick=()=>{for(const s of [0,1])if(ready(s)&&!done.has(s)){done.add(s);for(let j=1;j<=4;j++){const n=s*4+j;document.querySelectorAll('input[name="i'+n+'"], input[name="a'+n+'"]').forEach(b=>b.disabled=true)}}update()};
node('copy').onclick=async()=>{update();if(!node('record').value)return;try{await navigator.clipboard.writeText(node('record').value);node('message').textContent='已复制。'}catch{node('record').focus();node('record').select();node('message').textContent='记录已选中，可以复制。'}};update()</script></body></html>"""


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--page", type=Path, default=EXP_DIR.parents[1] / "PyBotTTS-Sparkle-Control-Swap.html")
    ap.add_argument("--audit", type=Path, default=EXP_DIR / "samples" / "sparkle_control_swap" / "audit.json")
    opts=ap.parse_args()
    print(json.dumps(build(opts.page,opts.audit),ensure_ascii=False,indent=2))
