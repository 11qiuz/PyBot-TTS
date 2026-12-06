"""V1 Vocoder / C0 Cliff Audit: separate PyBot analysis vs synthesis loss using pure-DSP WORLD.

Commands:
    run                    render 10 diagnostic/ablation conditions x 8 probe sentences (80 WAVs) and score UTMOS22 + Mel-LSD
    listen --html PATH     build a 24-pair (20 main + 4 swapped repeats) blind A/B HTML page
    import ANSWERS.json    import exported v1_vocoder_answers.json into human.json
    report                 summarize blind A/B wins, Wilson CIs, binomial p-values, and UTMOS22 deltas
"""

from __future__ import annotations

import argparse
import base64
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
from scipy.fft import rfftfreq

from exp_20_pybot_larynx import EXP_DIR, HOP, N_FFT, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.larynx.synth import BAND_CENTERS_6, LarynxControl, _smooth_bap_batch
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2

from .m14_probe import seed_for
from .m14_ruler import decode
from .m15_lj import analyze, save_wave, speech_file
from .m15_lj_data import read_json, write_json
from .m15_lj_model import base_control, render
from .m16_study import pcm_distance
from .ruler_r1_data import SAMPLES, dumps, file_sha
from .ruler_r1_stats import wilson
from .ruler_r2_diag import _factor_cases, _factor_wav_path, one_sided_binomial_p

OUT = SAMPLES / "v1_vocoder_audit"
SEED = 202612064
CACHE = REPO_ROOT.parent / ".cache"

NEW_MODES = (
    "world_c0",
    "pybot_ana_world_syn",
    "world_ana_pybot_syn",
    "w_syn_pybot_f0",
    "w_syn_pybot_env",
    "w_syn_pybot_bap",
    "pybot_c0_bap05",
    "pybot_c0_clean_src",
    "pybot_c0_zero_disp_mod",
    "stage10_base_world_syn",
)
ANCHOR_MODES = ("human", "pybot_c0", "baseline")

CONTRASTS = (
    ("world_c0_vs_pybot_c0", "world_c0", "pybot_c0"),
    ("human_vs_world_c0", "human", "world_c0"),
    ("pybot_ana_world_syn_vs_pybot_c0", "pybot_ana_world_syn", "pybot_c0"),
    ("world_ana_pybot_syn_vs_pybot_c0", "world_ana_pybot_syn", "pybot_c0"),
    ("stage10_world_vs_baseline", "stage10_base_world_syn", "baseline"),
)
REPEAT_GROUPS = (
    "world_c0_vs_pybot_c0",
    "pybot_ana_world_syn_vs_pybot_c0",
    "world_ana_pybot_syn_vs_pybot_c0",
    "stage10_world_vs_baseline",
)


def align_frames(arr: np.ndarray, target_len: int) -> np.ndarray:
    """Trim or edge-pad ``arr`` along axis 0 to match ``target_len`` frames."""
    a = np.asarray(arr)
    if target_len <= 0:
        return a[:0]
    if len(a) == target_len:
        return a.copy()
    if len(a) > target_len:
        return a[:target_len].copy()
    pad = np.repeat(a[-1:], target_len - len(a), axis=0)
    return np.concatenate([a, pad], axis=0)


def pybot_to_world_features(ctrl: LarynxControl, sr: int = SR, n_fft: int = N_FFT) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a ``LarynxControl`` into WORLD ``(f0, sp, ap)`` float64 arrays."""
    freqs = rfftfreq(n_fft, 1.0 / sr)
    f0 = np.where(ctrl.voiced & (ctrl.f0_hz > 40.0), ctrl.f0_hz, 0.0).astype(np.float64)
    sp = np.maximum(np.exp(2.0 * np.asarray(ctrl.log_env, dtype=np.float64)), 1e-24)
    ap = _smooth_bap_batch(np.clip(ctrl.bap, 0.0, 1.0), freqs, BAND_CENTERS_6)
    ap[~ctrl.voiced] = 1.0
    ap = np.clip(ap, 1e-6, 1.0)
    return (
        np.ascontiguousarray(f0, dtype=np.float64),
        np.ascontiguousarray(sp, dtype=np.float64),
        np.ascontiguousarray(ap, dtype=np.float64),
    )


def world_to_pybot_control(
    f0: np.ndarray,
    sp: np.ndarray,
    ap: np.ndarray,
    n_samples: int,
    sr: int = SR,
    hop: int = HOP,
    n_fft: int = N_FFT,
) -> LarynxControl:
    """Convert WORLD ``(f0, sp, ap)`` into a PyBot ``LarynxControl``."""
    f0_arr = np.asarray(f0, dtype=np.float64).ravel()
    voiced = f0_arr > 40.0
    f0_out = np.where(voiced, f0_arr, 0.0)
    log_env = np.clip(0.5 * np.log(np.maximum(np.asarray(sp, dtype=np.float64), 1e-24)), -16.0, 6.0)

    freqs = rfftfreq(n_fft, 1.0 / sr)
    n_bins = len(freqs)
    ap_arr = np.asarray(ap, dtype=np.float64)
    bap6 = np.empty((len(f0_arr), len(BAND_CENTERS_6)), dtype=np.float64)
    for j, fc in enumerate(BAND_CENTERS_6):
        c = int(round(float(fc) * n_fft / sr))
        lo, hi = max(0, c - 2), min(n_bins, c + 3)
        bap6[:, j] = np.mean(ap_arr[:, lo:hi], axis=1)
    bap6 = np.clip(bap6, 0.004, 0.995)
    bap6[~voiced] = 0.995

    return LarynxControl(
        f0_hz=f0_out,
        voiced=voiced,
        log_env=log_env,
        bap=bap6,
        n_samples=int(n_samples),
        sr=sr,
        hop=hop,
        n_fft=n_fft,
    )


def world_analyze(wave: np.ndarray, sr: int = SR, frame_period: float = 5.0, fft_size: int = N_FFT) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import pyworld

    x = np.ascontiguousarray(wave, dtype=np.float64)
    f0, t = pyworld.harvest(x, sr, frame_period=frame_period)
    f0 = pyworld.stonemask(x, f0, t, sr)
    sp = pyworld.cheaptrick(x, f0, t, sr, fft_size=fft_size)
    ap = pyworld.d4c(x, f0, t, sr, fft_size=fft_size)
    return f0, sp, ap


def world_synthesize(
    f0: np.ndarray,
    sp: np.ndarray,
    ap: np.ndarray,
    n_samples: int,
    sr: int = SR,
    frame_period: float = 5.0,
) -> np.ndarray:
    import pyworld

    y = pyworld.synthesize(
        np.ascontiguousarray(f0, dtype=np.float64),
        np.ascontiguousarray(sp, dtype=np.float64),
        np.ascontiguousarray(ap, dtype=np.float64),
        sr,
        frame_period=frame_period,
    )
    if len(y) >= n_samples:
        return y[:n_samples]
    return np.pad(y, (0, n_samples - len(y)))


def _wav_path(out: Path, uid: str, mode: str) -> Path:
    if mode == "human":
        return _factor_wav_path(uid, "human")
    if mode == "pybot_c0":
        return _factor_wav_path(uid, "c0")
    if mode == "baseline":
        return _factor_wav_path(uid, "baseline")
    return out / "wavs" / uid / f"{mode}.wav"


def run(out: Path = OUT, log=print):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TORCH_HOME", str(CACHE / "ruler_r1/torch"))

    from .ruler_r1_judges import UTMOS22

    r2 = {r["id"]: r["utmos22"] for r in read_json(SAMPLES / "ruler_r2_diag/factor_utmos22.json")["rows"]}
    ref_rows = {
        r["id"]: r
        for r in read_json(SAMPLES / "m17_vowel_trajectory/reference_control/result.json")["rows"]
    }
    short, long = _factor_cases()
    cases = short + long

    judge = UTMOS22()
    rows = []
    for uid in cases:
        text = ref_rows[uid]["text"]
        seed = seed_for(uid)
        original = decode(speech_file(uid))
        n_samp = len(original)

        ref = analyze(original)
        f0_w, sp_w, ap_w = world_analyze(original)
        n_w = len(f0_w)

        f0_p, sp_p, ap_p = pybot_to_world_features(ref)
        f0_pa = align_frames(f0_p, n_w)
        sp_pa = align_frames(sp_p, n_w)
        ap_pa = align_frames(ap_p, n_w)

        ctrl_w = world_to_pybot_control(f0_w, sp_w, ap_w, n_samp)

        env_05, f0_05, v_05, bap_05 = analyze_true_harmonic_env(original, bap_scale=0.50)
        ctrl_bap05 = LarynxControl(f0_05, v_05, env_05, bap_05, n_samples=n_samp)

        ctrl_clean = ref.copy()
        ctrl_clean.jitter_frac = np.zeros(len(ref.voiced), dtype=np.float64)
        ctrl_clean.shimmer_frac = np.zeros(len(ref.voiced), dtype=np.float64)

        _, _, base_ctrl, base_subharm = base_control(text, seed)
        base_n_samp = int(base_ctrl.n_samples or len(base_ctrl.voiced) * HOP)
        f0_b, sp_b, ap_b = pybot_to_world_features(base_ctrl)

        waves = {
            "world_c0": world_synthesize(f0_w, sp_w, ap_w, n_samp),
            "pybot_ana_world_syn": world_synthesize(f0_pa, sp_pa, ap_pa, n_samp),
            "world_ana_pybot_syn": render(ctrl_w, seed, 0.0),
            "w_syn_pybot_f0": world_synthesize(f0_pa, sp_w, ap_w, n_samp),
            "w_syn_pybot_env": world_synthesize(f0_w, sp_pa, ap_w, n_samp),
            "w_syn_pybot_bap": world_synthesize(f0_w, sp_w, ap_pa, n_samp),
            "pybot_c0_bap05": render(ctrl_bap05, seed, 0.0),
            "pybot_c0_clean_src": synthesize_larynx_v2(
                ctrl_clean, seed=seed, phase_dispersion=False, ap_glottal_mod=0.0, glottal_mode="zero_phase"
            ),
            "pybot_c0_zero_disp_mod": synthesize_larynx_v2(
                ref, seed=seed, phase_dispersion=False, ap_glottal_mod=0.0
            ),
            "stage10_base_world_syn": world_synthesize(f0_b, sp_b, ap_b, base_n_samp),
        }

        mel_ref = mel_frames(visible_wave(decode(_factor_wav_path(uid, "human"))), SR)
        utmos_scores = {
            "human": float(r2[uid]["human"]),
            "pybot_c0": float(r2[uid]["c0"]),
            "baseline": float(r2[uid]["baseline"]),
        }
        mel_scores = {
            "pybot_c0": pcm_distance(mel_ref, _factor_wav_path(uid, "c0")),
            "baseline": pcm_distance(mel_ref, _factor_wav_path(uid, "baseline")),
        }

        folder = out / "wavs" / uid
        wav_shas = {}
        for mode, w in waves.items():
            dst = folder / f"{mode}.wav"
            save_wave(dst, w)
            wav_shas[mode] = file_sha(dst)
            val = float(judge(dst, {"ref": None, "group": "v1_vocoder"}))
            if not np.isfinite(val):
                raise ValueError(f"Non-finite UTMOS22 score for {uid}/{mode}")
            utmos_scores[mode] = val
            mel_scores[mode] = pcm_distance(mel_ref, dst)

        rows.append({
            "id": uid,
            "stratum": "short" if uid in short else "long",
            "utmos22": utmos_scores,
            "mel_lsd_db": mel_scores,
            "wav_sha256": wav_shas,
        })
        log(
            f"{uid}: human={utmos_scores['human']:.3f} world_c0={utmos_scores['world_c0']:.3f} "
            f"pb_ana+w_syn={utmos_scores['pybot_ana_world_syn']:.3f} w_ana+pb_syn={utmos_scores['world_ana_pybot_syn']:.3f} "
            f"pb_c0={utmos_scores['pybot_c0']:.3f} | s10_base={utmos_scores['baseline']:.3f} s10_w={utmos_scores['stage10_base_world_syn']:.3f}"
        )

    pb_c0_mean = float(np.mean([r["utmos22"]["pybot_c0"] for r in rows]))
    human_mean = float(np.mean([r["utmos22"]["human"] for r in rows]))
    cliff = human_mean - pb_c0_mean

    summary = []
    for mode in (*ANCHOR_MODES, *NEW_MODES):
        u_vals = [r["utmos22"][mode] for r in rows]
        m_vals = [r["mel_lsd_db"][mode] for r in rows if mode in r["mel_lsd_db"]]
        u_mean = float(np.mean(u_vals))
        summary.append({
            "mode": mode,
            "utmos22_mean": u_mean,
            "utmos22_sd": float(np.std(u_vals, ddof=1)),
            "delta_vs_pybot_c0": u_mean - pb_c0_mean,
            "pct_of_c0_to_human_cliff": 100.0 * (u_mean - pb_c0_mean) / cliff if cliff > 0 else None,
            "mel_lsd_mean": float(np.mean(m_vals)) if m_vals else None,
        })
    summary.sort(key=lambda s: s["utmos22_mean"], reverse=True)

    by_m = {s["mode"]: s for s in summary}
    decomp = {
        "human_minus_pybot_c0": cliff,
        "world_c0_minus_pybot_c0": by_m["world_c0"]["utmos22_mean"] - pb_c0_mean,
        "synth_effect_pybot_ana_world_syn_minus_pybot_c0": by_m["pybot_ana_world_syn"]["utmos22_mean"] - pb_c0_mean,
        "ana_effect_world_ana_pybot_syn_minus_pybot_c0": by_m["world_ana_pybot_syn"]["utmos22_mean"] - pb_c0_mean,
        "stage10_world_minus_baseline": by_m["stage10_base_world_syn"]["utmos22_mean"] - by_m["baseline"]["utmos22_mean"],
    }

    payload = {
        "schema": "v1-vocoder-audit-v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "decomposition": decomp,
        "summary": summary,
        "rows": rows,
    }
    write_json(out / "result.json", payload)

    lines = [
        "| Mode | UTMOS22 Mean (SD) | Δ vs PyBot C0 | % of C0→Human Cliff | Mel-LSD ↓ |",
        "|---|---:|---:|---:|---:|",
    ]
    for s in summary:
        mel = "—" if s["mel_lsd_mean"] is None else f"{s['mel_lsd_mean']:.3f}"
        lines.append(
            f"| {s['mode']} | {s['utmos22_mean']:.3f} ({s['utmos22_sd']:.3f}) | "
            f"{s['delta_vs_pybot_c0']:+.3f} | {s['pct_of_c0_to_human_cliff']:+.1f}% | {mel} |"
        )
    lines += [
        "",
        f"- Total `human - pybot_c0` cliff: **{decomp['human_minus_pybot_c0']:+.3f}**; `world_c0 - pybot_c0`: **{decomp['world_c0_minus_pybot_c0']:+.3f}**",
        f"- Pure Synthesizer swap (`pybot_ana_world_syn - pybot_c0`): **{decomp['synth_effect_pybot_ana_world_syn_minus_pybot_c0']:+.3f}**",
        f"- Pure Analyzer swap (`world_ana_pybot_syn - pybot_c0`): **{decomp['ana_effect_world_ana_pybot_syn_minus_pybot_c0']:+.3f}**",
        f"- Text-only Stage 10 Synthesizer swap (`stage10_base_world_syn - baseline`): **{decomp['stage10_world_minus_baseline']:+.3f}**",
    ]
    text_md = "\n".join(lines)
    (out / "result.md").write_text(text_md + "\n", encoding="utf-8")
    log("\n" + text_md)
    return payload


def build_pairs_from_cases(factor_short: list[str], factor_long: list[str], seed: int = SEED) -> tuple[list[dict], dict]:
    """Build 20 main pairs (4 x 5 contrasts) + 4 swapped repeats in the second half."""
    rng = np.random.default_rng(seed)
    if len(factor_short) != 4 or len(factor_long) != 4:
        raise ValueError("V1 Vocoder Audit expects 4 short and 4 long IDs")

    pairs = []
    for group, target_mode, base_mode in CONTRASTS:
        s_idx = sorted(int(i) for i in rng.choice(len(factor_short), size=2, replace=False))
        l_idx = sorted(int(i) for i in rng.choice(len(factor_long), size=2, replace=False))
        for uid in [factor_short[i] for i in s_idx] + [factor_long[i] for i in l_idx]:
            t_key, b_key = f"{uid}/{target_mode}", f"{uid}/{base_mode}"
            pairs.append({
                "group": group,
                "case": uid,
                "a": t_key,
                "b": b_key,
                "target": t_key,
                "target_mode": target_mode,
                "base_mode": base_mode,
                "stratum": "short" if uid in factor_short else "long",
            })

    if len(pairs) != 20:
        raise ValueError(f"Expected 20 main pairs, got {len(pairs)}")
    for i, p in enumerate(pairs):
        p["id"] = f"p{i:02d}"

    sides = np.array([True] * 10 + [False] * 10, dtype=bool)
    rng.shuffle(sides)
    for p, flag in zip(pairs, sides):
        p["left_is_a"] = bool(flag)

    main = [pairs[i] for i in rng.permutation(len(pairs))]

    repeats = []
    for i, group in enumerate(REPEAT_GROUPS):
        pool = [p for p in pairs if p["group"] == group]
        src = pool[int(rng.integers(len(pool)))]
        r = dict(src)
        r["id"] = f"r{i}"
        r["repeat_of"] = src["id"]
        r["left_is_a"] = not src["left_is_a"]
        repeats.append(r)

    half = len(main) // 2
    tail = main[half:]
    for r in repeats:
        tail.insert(int(rng.integers(len(tail) + 1)), r)
    return main[:half] + tail, {"short": factor_short, "long": factor_long}


def spec(out: Path = OUT) -> dict:
    short, long = _factor_cases()
    pairs, meta = build_pairs_from_cases(short, long, seed=SEED)
    audio_paths = {}
    for p in pairs:
        for key in (p["a"], p["b"]):
            if key in audio_paths:
                continue
            uid, mode = key.split("/", 1)
            wav = _wav_path(out, uid, mode)
            if not wav.is_file():
                raise FileNotFoundError(f"Missing audio for {key}: {wav}")
            audio_paths[key] = wav

    keys = sorted(audio_paths)
    rng = np.random.default_rng(SEED + 1)
    audio_ids = {k: f"a{i:03d}" for i, k in zip(rng.permutation(len(keys)), keys)}

    presented = []
    for p in pairs:
        left, right = (p["a"], p["b"]) if p["left_is_a"] else (p["b"], p["a"])
        presented.append({
            **p,
            "left": left,
            "right": right,
            "left_audio": audio_ids[left],
            "right_audio": audio_ids[right],
        })

    payload = {
        "schema": "v1-vocoder-listen-v1",
        "seed": SEED,
        "meta": meta,
        "pairs": presented,
        "audio": {aid: audio_paths[k].relative_to(EXP_DIR).as_posix() for k, aid in audio_ids.items()},
    }
    payload["fingerprint"] = file_fingerprint(payload)
    return payload


def file_fingerprint(payload: dict) -> str:
    core = {k: payload[k] for k in ("seed", "meta", "pairs", "audio")}
    return sha256(dumps(core).encode("utf-8")).hexdigest()[:16]


PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>PyBotTTS V1 声码器与 C0 上限盲听</title>
<style>
body{font-family:system-ui,"Microsoft YaHei",sans-serif;max-width:760px;margin:2em auto;padding:0 1em;color:#222}
h1{font-size:1.3em}.card{border:1px solid #ccc;border-radius:10px;padding:1.2em;margin:1em 0}
.row{display:flex;gap:1em;margin:1em 0}.row>div{flex:1;text-align:center}
button{font-size:1.05em;padding:.6em 1.2em;border-radius:8px;border:1px solid #888;background:#f6f6f6;cursor:pointer}
button.choice{width:100%;padding:1em}button:disabled{opacity:.45;cursor:not-allowed}
.played{background:#e6f4ea}.muted{color:#777;font-size:.92em}#bar{height:8px;background:#eee;border-radius:4px}
#fill{height:8px;background:#4a8;border-radius:4px;width:0}
</style></head><body>
<h1>PyBotTTS V1 声码器与 C0 上限盲听（__N__ 对）</h1>
<p>每题两段录音，内容相同。请回答：<b>哪一段更像真人在自然地说话？</b>两段都要听过才能选。
可以反复听。没把握时凭第一感觉选，不要求有把握。进度自动保存在本浏览器，刷新不丢。</p>
<p class="muted">快捷键：1 / 2 播放左 / 右，← / → 选择左 / 右。</p>
<div id="bar"><div id="fill"></div></div>
<div class="card" id="task">
 <div id="title"></div>
 <div class="row"><div><button id="pl">▶ 播放 左</button></div><div><button id="pr">▶ 播放 右</button></div></div>
 <div class="row"><div><button class="choice" id="cl" disabled>左边更自然</button></div>
 <div><button class="choice" id="cr" disabled>右边更自然</button></div></div>
 <div class="muted"><button id="back">上一题</button></div>
</div>
<div class="card" id="done" style="display:none">
 <p>全部完成，谢谢！请点下面按钮导出答案文件，放到 <code>D:\\ZaWu\\PyBotTTS\\Downloads\\</code>。</p>
 <button id="export">导出答案 JSON</button> <button id="review">返回检查</button>
</div>
<audio id="player"></audio>
<script>
const FP="__FP__", PAIRS=__PAIRS__, AUDIO=__AUDIO__;
const store="v1-vocoder-"+FP;
let st=JSON.parse(localStorage.getItem(store)||"null")||{i:0,answers:{},started:new Date().toISOString()};
let played={l:0,r:0}, shownAt=0;
const $=id=>document.getElementById(id), player=$("player");
function save(){localStorage.setItem(store,JSON.stringify(st));}
function play(side){const p=PAIRS[st.i];player.src=AUDIO[side==="l"?p[1]:p[2]];player.play();
 played[side]++;$(side==="l"?"pl":"pr").classList.add("played");
 $("cl").disabled=$("cr").disabled=!(played.l&&played.r);}
function show(){
 $("fill").style.width=(100*Object.keys(st.answers).length/PAIRS.length)+"%";
 if(st.i>=PAIRS.length){$("task").style.display="none";$("done").style.display="";return;}
 $("task").style.display="";$("done").style.display="none";
 played={l:0,r:0};shownAt=performance.now();
 $("pl").classList.remove("played");$("pr").classList.remove("played");
 $("cl").disabled=$("cr").disabled=true;player.pause();
 $("title").textContent="第 "+(st.i+1)+" / "+PAIRS.length+" 题";}
function choose(side){if($("cl").disabled)return;const p=PAIRS[st.i];
 st.answers[p[0]]={choice:side==="l"?"left":"right",plays_left:played.l,plays_right:played.r,
   ms:Math.round(performance.now()-shownAt),at:new Date().toISOString()};
 st.i++;save();show();}
$("pl").onclick=()=>play("l");$("pr").onclick=()=>play("r");
$("cl").onclick=()=>choose("l");$("cr").onclick=()=>choose("r");
$("back").onclick=()=>{if(st.i>0){st.i--;save();show();}};
$("review").onclick=()=>{st.i=0;save();show();};
document.onkeydown=e=>{if(e.key==="1")play("l");else if(e.key==="2")play("r");
 else if(e.key==="ArrowLeft")choose("l");else if(e.key==="ArrowRight")choose("r");};
$("export").onclick=()=>{const out={schema:"v1-vocoder-answers-v1",fingerprint:FP,started:st.started,
  finished:new Date().toISOString(),user_agent:navigator.userAgent,answers:st.answers};
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:"application/json"}));
 a.download="v1_vocoder_answers.json";a.click();};
show();
</script></body></html>
"""


def page(out: Path, html_path: Path):
    payload = spec(out)
    write_json(out / "listen_spec.json", payload)
    audio = {
        aid: "data:audio/wav;base64," + base64.b64encode((EXP_DIR / rel).read_bytes()).decode("ascii")
        for aid, rel in payload["audio"].items()
    }
    pairs = [[p["id"], p["left_audio"], p["right_audio"]] for p in payload["pairs"]]
    html = (
        PAGE.replace("__N__", str(len(pairs)))
        .replace("__FP__", payload["fingerprint"])
        .replace("__PAIRS__", json.dumps(pairs))
        .replace("__AUDIO__", json.dumps(audio))
    )
    html_path = Path(html_path)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(html, encoding="utf-8")
    print(
        f"Wrote {html_path} ({html_path.stat().st_size / 1e6:.1f} MB, {len(pairs)} pairs, "
        f"{len(audio)} clips, fingerprint {payload['fingerprint']})",
        flush=True,
    )


def import_answers(out: Path, answers_path: Path):
    payload = read_json(out / "listen_spec.json")
    if payload["fingerprint"] != file_fingerprint(payload):
        raise ValueError("Listening spec fingerprint is invalid")
    answers = json.loads(Path(answers_path).read_text(encoding="utf-8"))
    if answers.get("schema") != "v1-vocoder-answers-v1" or answers.get("fingerprint") != payload["fingerprint"]:
        raise ValueError("Answer file belongs to a different listening page")
    rows = []
    for p in payload["pairs"]:
        a = answers["answers"].get(p["id"])
        if a is None:
            raise ValueError(f"Unanswered pair {p['id']}")
        preferred = p["left"] if a["choice"] == "left" else p["right"]
        rows.append({
            "id": p["id"],
            "group": p["group"],
            "case": p["case"],
            "a": p["a"],
            "b": p["b"],
            "target": p["target"],
            "target_mode": p["target_mode"],
            "base_mode": p["base_mode"],
            "repeat_of": p.get("repeat_of"),
            "preferred": preferred,
            "plays": a["plays_left"] + a["plays_right"],
            "ms": a["ms"],
        })
    result = {
        "schema": "v1-vocoder-human-v1",
        "fingerprint": payload["fingerprint"],
        "answers_sha256": file_sha(answers_path),
        "started": answers["started"],
        "finished": answers["finished"],
        "imported": datetime.now(timezone.utc).isoformat(),
        "rows": rows,
    }
    write_json(out / "human.json", result)
    print(f"Imported {len(rows)} answers", flush=True)
    return result


def report(out: Path = OUT):
    human = read_json(out / "human.json")
    rows = human["rows"]
    originals = {r["id"]: r for r in rows if not r["repeat_of"]}
    repeats = [r for r in rows if r["repeat_of"]]
    inconsistent = [
        {"repeat_id": r["id"], "original_id": r["repeat_of"], "group": r["group"], "case": r["case"]}
        for r in repeats
        if originals[r["repeat_of"]]["preferred"] != r["preferred"]
    ]

    audit = read_json(out / "result.json") if (out / "result.json").is_file() else None
    utmos_by_case = {r["id"]: r["utmos22"] for r in audit["rows"]} if audit else {}

    by_group = defaultdict(list)
    for r in originals.values():
        by_group[r["group"]].append(r)

    groups = {}
    for group, target_mode, base_mode in CONTRASTS:
        g_rows = by_group.get(group, [])
        n = len(g_rows)
        wins = sum(r["preferred"] == r["target"] for r in g_rows)
        lo, hi = wilson(wins, n)
        entry = {
            "target_mode": target_mode,
            "base_mode": base_mode,
            "wins": wins,
            "n": n,
            "rate": wins / n if n else None,
            "wilson95": [lo, hi],
            "p_one_sided": one_sided_binomial_p(wins, n),
        }
        if utmos_by_case and g_rows:
            deltas = [utmos_by_case[r["case"]][target_mode] - utmos_by_case[r["case"]][base_mode] for r in g_rows]
            all_deltas = [scores[target_mode] - scores[base_mode] for scores in utmos_by_case.values()]
            entry["utmos22_mean_delta_sampled"] = float(np.mean(deltas))
            entry["utmos22_mean_delta_all8"] = float(np.mean(all_deltas))
        groups[group] = entry

    payload = {
        "schema": "v1-vocoder-report-v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "listener": {
            "pairs": len(originals),
            "repeats": len(repeats),
            "consistent_repeats": len(repeats) - len(inconsistent),
            "inconsistent": inconsistent,
            "median_ms": float(np.median([r["ms"] for r in rows])),
        },
        "groups": groups,
    }
    write_json(out / "report.json", payload)

    lines = [
        f"Listener: {payload['listener']['consistent_repeats']}/{payload['listener']['repeats']} repeats consistent; "
        f"median {payload['listener']['median_ms'] / 1000:.1f} s/pair.",
        "",
        "| Contrast (Target vs Base) | Wins / N | Rate [Wilson 95%] | One-sided p | UTMOS22 Δ (sampled / all 8) |",
        "|---|---:|---:|---:|---:|",
    ]
    for group, s in groups.items():
        lo, hi = s["wilson95"]
        u = "—"
        if "utmos22_mean_delta_sampled" in s:
            u = f"{s['utmos22_mean_delta_sampled']:+.3f} / {s['utmos22_mean_delta_all8']:+.3f}"
        lines.append(
            f"| {group} (`{s['target_mode']}` vs `{s['base_mode']}`) | {s['wins']}/{s['n']} | "
            f"{s['rate']:.0%} [{lo:.0%}, {hi:.0%}] | {s['p_one_sided']:.4f} | {u} |"
        )
    text = "\n".join(lines)
    (out / "report.md").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("run", "listen", "import", "report"))
    parser.add_argument("answers", nargs="?", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        run(args.out)
    elif args.action == "listen":
        if args.html is None:
            parser.error("listen requires --html")
        page(args.out, args.html)
    elif args.action == "import":
        if args.answers is None:
            parser.error("import requires the exported answers path")
        import_answers(args.out, args.answers)
    else:
        report(args.out)


if __name__ == "__main__":
    main()
