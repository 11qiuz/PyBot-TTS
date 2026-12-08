"""Stage P6 Broadcast Zero-Accent Male Bank (`f5_zh_male_v2_500`) + Dual-Gender Complete Audition."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import html as html_lib
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import REPO_ROOT, SR
from exp_20_pybot_larynx.clone.profile import extract_clone_profile, extract_clone_profile_from_wavs
from exp_20_pybot_larynx.clone.xling_profile import XlingCloneConfig
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine

from .en_nat_p4_welt_demo import STORY_PAIRS, _build_welt_ref_preview, _concat_with_pauses, _synth_paras
from .en_nat_step2_clone_ab import _band_stats_wav
from .invisible_gf_zh_demo import _build_sparkle_ref_preview
from .m14_probe import equalized_wavs
from .m15_lj_data import read_json, write_json
from .zh_nat_p6_bank import (
    OUT_ROOT,
    _audio_data_uri,
    _bank_patches,
    _human_ref_acoustic_stats,
    _materialize_baseline_refs,
    _read_24k_pcm,
    _run_stage_b_controls,
    _score_zh_arms,
    _xling_override_patch,
    build_p6_zh_bank,
    load_p6_zh_eval_texts,
)
from .zh_nat_p6_male_diag import _ceiling_override_patch, _skip_refine_hq_patch, _stage1_clone_patch
from .zh_nat_p6_studio_male import audit_s_sh_separation

BANK_NAME = "f5_zh_male_v2_500"
V2_F5_DIR = REPO_ROOT.parent / ".cache" / "cloud_out" / "p6_f5_zh_male_v2"


def build_p6_male_v2_bank(
    *,
    f5_dir: Path = V2_F5_DIR,
    out_root: Path = OUT_ROOT,
    workers: int = 6,
    min_delta_hz: float = 1800.0,
    log=print,
) -> dict[str, Any]:
    """Build `f5_zh_male_v2_500` (`0.0 MB` ML weights) & enforce `s` vs `ʂ` gate."""
    from . import zh_nat_p6_bank as _p6b

    with patch("tools.naturalness.zh_nat_p6_bank.BANKS", (*_p6b.BANKS, BANK_NAME)):
        summary = build_p6_zh_bank(BANK_NAME, f5_dir=f5_dir, out_root=out_root, workers=workers, log=log)
    kb_path = Path(summary["kb_path"])
    s_sh_audit = audit_s_sh_separation(kb_path, min_delta_hz=min_delta_hz)
    if not s_sh_audit["passed"]:
        raise RuntimeError(f"s vs sh gate FAILED for {BANK_NAME}: {s_sh_audit}")
    summary = {**summary, "s_sh_audit": s_sh_audit}
    write_json(out_root / BANK_NAME / "build_summary.json", summary)
    log(
        f"[P6-Male-V2-Gate] PASS s={s_sh_audit['s_centroid_hz']}Hz "
        f"sh={s_sh_audit['sh_centroid_hz']}Hz delta=+{s_sh_audit['delta_s_minus_sh_hz']}Hz",
        flush=True,
    )
    return summary


def _v2_arm_patches(out_root: Path, arm_name: str) -> tuple[str, list[Any]]:
    v2_patches = _bank_patches(out_root, BANK_NAME, "male")
    cfg_no_coral = XlingCloneConfig(mel_coral_ot=False)
    if arm_name == "v2_default_hq":
        return "hq", v2_patches
    if arm_name == "v2_coral_med_hq":
        return "hq", [
            *v2_patches,
            _ceiling_override_patch({"coral_lsf_xfer": 0.45, "coral_res_weight": 0.35, "coral_gap_sharpen": 0.70, "coral_cep_contrast_w": 0.35}),
            _stage1_clone_patch(apply_husky_bap=True),
        ]
    if arm_name == "v2_coral_hi_no_refine":
        return "hq", [
            *v2_patches,
            _ceiling_override_patch({"coral_lsf_xfer": 0.65, "coral_res_weight": 0.60, "coral_gap_sharpen": 1.10, "coral_cep_contrast_w": 0.50}),
            _stage1_clone_patch(apply_husky_bap=True),
            _xling_override_patch(cfg=cfg_no_coral),
            _skip_refine_hq_patch(),
        ]
    if arm_name == "v2_v5_medoid_no_coral":
        return "hq", [
            *v2_patches,
            _stage1_clone_patch(bypass_coral_vit=True),
            _xling_override_patch(cfg=cfg_no_coral),
            _skip_refine_hq_patch(),
        ]
    raise ValueError(f"Unknown v2 male arm: {arm_name!r}")


def eval_p6_male_v2_bank(*, out_root: Path = OUT_ROOT, skip_judge: bool = False, log=print) -> dict[str, Any]:
    """Evaluate `f5_zh_male_v2_500` on `ZH_DEV10` + `8/8` Stage B controls + `s/ʂ` audit."""
    out_root.mkdir(parents=True, exist_ok=True)
    dev10, _ = load_p6_zh_eval_texts()
    ref_map = _materialize_baseline_refs(out_root)
    human_stats = {sp: _human_ref_acoustic_stats(ps) for sp, ps in ref_map.items()}

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    ssb73_prof = extract_clone_profile_from_wavs(ref_map["ssb0073"], name="p6_ssb0073", profile_id="p6_eval_ssb0073")
    with eng._clone_lock:
        eng._clone_profiles[ssb73_prof.profile_id] = ssb73_prof
        welt_prof = eng._clone_profiles["hsr_welt_zh"]

    v2_patches = _bank_patches(out_root, BANK_NAME, "male")
    paired_arms = ("v2_default_hq", "v2_coral_med_hq", "v2_coral_hi_no_refine", "v2_v5_medoid_no_coral")

    arms: list[dict[str, Any]] = [
        {"speaker": "ssb0073", "foil": "welt", "arm": "bare_f5_zh_male_v2_500", "mode": "s13", "pid": None, "policy": "male_s16", "quality_tier": "realtime", "deep_habit": False, "patches": v2_patches},
        {"speaker": "welt", "foil": "ssb0073", "arm": "prod_s13_male_s16", "mode": "s13", "pid": "hsr_welt_zh", "policy": "male_s16", "quality_tier": "hq", "deep_habit": False},
    ]
    for sp, foil, pid in (("welt", "ssb0073", "hsr_welt_zh"), ("ssb0073", "welt", "p6_eval_ssb0073")):
        for an in paired_arms:
            qt, ps = _v2_arm_patches(out_root, an)
            arms.append({"speaker": sp, "foil": foil, "arm": an, "mode": "s13", "pid": pid, "policy": "male_s16", "quality_tier": qt, "deep_habit": False, "patches": ps})

    scored_arms, human_sim = _score_zh_arms(eng, arms, dev10, ref_map, human_stats, skip_judge=skip_judge, log=log)
    controls = _run_stage_b_controls(eng, welt_prof, base_policy="male_s16", patches=v2_patches)
    if not controls["all_ok"]:
        raise RuntimeError(f"Stage B controls FAILED for {BANK_NAME}: {controls}")

    s_sh_audit = audit_s_sh_separation(out_root / BANK_NAME / f"knowledge_{BANK_NAME}.npz", min_delta_hz=1800.0)
    f5_v1_kb = out_root / "f5_zh_male_500" / "knowledge_f5_zh_male_500.npz"
    f5_v1_audit = audit_s_sh_separation(f5_v1_kb, min_delta_hz=1800.0) if f5_v1_kb.is_file() else None

    joint_rank: list[dict[str, Any]] = []
    for an in paired_arms:
        rw, rs = scored_arms[f"welt/{an}"], scored_arms[f"ssb0073/{an}"]
        if "sim_target" not in rw or "sim_target" not in rs:
            continue
        m_sim = 0.5 * (float(rw["sim_target"]) + float(rs["sim_target"]))
        m_mar = 0.5 * (float(rw["margin"]) + float(rs["margin"]))
        m_cer = 0.5 * (float(rw["cer"]) + float(rs["cer"]))
        m_c17 = 0.5 * (float(rw["c1_7"]["temporal_std_db"]) + float(rs["c1_7"]["temporal_std_db"]))
        sc = m_sim + 0.35 * m_mar - 0.80 * m_cer + 0.04 * m_c17
        joint_rank.append({"arm": an, "score": round(sc, 4), "mean_sim": round(m_sim, 4), "mean_margin": round(m_mar, 4), "mean_cer": round(m_cer, 4), "mean_c1_7_std": round(m_c17, 3)})
    joint_rank.sort(key=lambda x: x["score"], reverse=True)
    best_arm = joint_rank[0]["arm"] if joint_rank else "v2_coral_med_hq"
    non_def = [r["arm"] for r in joint_rank if r["arm"] != "v2_default_hq"]
    best_non_default = non_def[0] if non_def else "v2_coral_med_hq"

    doc = {
        "schema": "zh-nat-p6-male-v2-eval-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "s_sh_audit": s_sh_audit,
        "old_f5_s_sh_audit": f5_v1_audit,
        "controls": controls,
        "best_arm": best_arm,
        "best_non_default_arm": best_non_default,
        "joint_ranking": joint_rank,
        "human_reference": {sp: {**human_stats[sp], **human_sim.get(sp, {})} for sp in ref_map},
        "arms": scored_arms,
    }
    write_json(out_root / "p6_male_v2_eval.json", doc)

    md = [
        f"# Stage P6 广播级无口音男声基座评测（`{BANK_NAME}` · `0.0 MB` 权重）",
        "",
        f"- 平翘舌质心门禁（`s − ʂ >= +1,800 Hz`）：**{s_sh_audit['passed']}**（`s={s_sh_audit['s_centroid_hz']} Hz`, `ʂ={s_sh_audit['sh_centroid_hz']} Hz`, 差值 **`+{s_sh_audit['delta_s_minus_sh_hz']} Hz`**；对比旧版带口音 F5 男声：`{f5_v1_audit['delta_s_minus_sh_hz'] if f5_v1_audit else '-'} Hz`）",
        f"- 可控性 Stage B (`8/8`)：**{controls['all_ok']}**",
        f"- 联合排名推荐：`best={best_arm}`（非默认最佳：`{best_non_default}`）",
        "",
        "| 目标 / 方案 | FB | `F0` (`Δst`) | `c1..7` std/flux | `CER_norm` (`ed/113`) | `CER_raw` | `sim_target` | `sim_foil` | `margin` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, r in scored_arms.items():
        cer_n = f"{r['cer']} ({r['total_edits']})" if "cer" in r else "-"
        cer_r = f"{r['raw_cer']} ({r['raw_edits']})" if "raw_cer" in r else "-"
        md.append(
            f"| `{key}` | {r.get('dp_fallbacks', '-')} | {r['f0_med_hz']} (`{r['delta_f0_st']:+.2f}`) | "
            f"{r['c1_7']['temporal_std_db']}/{r['c1_7']['frame_flux_db']} | {cer_n} | {cer_r} | "
            f"{r.get('sim_target', '-')} | {r.get('sim_foil', '-')} | {r.get('margin', '-')} |"
        )
    (out_root / "p6_male_v2_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return doc


def _concat_f5_story(f5_dir: Path, subset: str) -> np.ndarray:
    clips = [_read_24k_pcm(f5_dir / subset / f"story_{i + 1:02d}.flac")[0] for i in range(6)]
    return _concat_with_pauses(clips, pause_s=0.45)


def build_p6_complete_preview_html(
    *,
    f5_dir: Path = V2_F5_DIR,
    out_root: Path = OUT_ROOT,
    best_arm: str | None = None,
    log=print,
) -> Path:
    """Build complete dual-gender preview HTML (`REF / 335M F5 Ceiling / PROD / 0.0 MB P6`)."""
    out_root.mkdir(parents=True, exist_ok=True)
    wav_dir = out_root / "p6_v2_complete_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    eval_p = out_root / "p6_male_v2_eval.json"
    eval_doc = read_json(eval_p) if eval_p.is_file() else {}
    if not best_arm:
        best_arm = str(eval_doc.get("best_non_default_arm") or "v2_coral_med_hq")

    zh_ex = [zh for zh, _ in STORY_PAIRS[:6]]
    ref_map = _materialize_baseline_refs(out_root)
    eng = LarynxStudioEngine()
    eng.ensure_ready()
    sparkle_waves = [_read_24k_pcm(p)[0] for p in ref_map["sparkle"]]
    sparkle_pool_prof = extract_clone_profile(sparkle_waves, name="p6_sparkle_pool", profile_id="p6_sparkle_pool", orig_sr_hint=SR)
    with eng._clone_lock:
        eng._clone_profiles[sparkle_pool_prof.profile_id] = sparkle_pool_prof

    welt_ref_p = wav_dir / "welt_ref_preview.wav"
    sparkle_ref_p = wav_dir / "sparkle_ref_preview.wav"
    welt_ref_dur = _build_welt_ref_preview(welt_ref_p)
    sparkle_ref_dur = _build_sparkle_ref_preview(sparkle_ref_p)

    def _run_pl(pid: str, policy: str, qt: str, patches: list[Any]) -> np.ndarray:
        pl = {
            "engine_mode": "multilingual_s13",
            "quality_tier": qt,
            "base_voice_policy": policy,
            "deep_habit": False,
            "clone_profile_id": pid,
            "clone_f0": True,
            "clone_rate": False,
        }
        with ExitStack() as stack:
            for cm in patches:
                stack.enter_context(cm)
            return _synth_paras(eng, zh_ex, pl)

    f_patches = _bank_patches(out_root, "f5_zh_female_500", "sf")
    v2_def_qt, v2_def_ps = _v2_arm_patches(out_root, "v2_default_hq")
    v2_best_qt, v2_best_ps = _v2_arm_patches(out_root, best_arm)

    log(f"[P6-V2-Preview] Synthesizing Welt (best={best_arm}) + Sparkle + F5 ceilings...", flush=True)
    raw_waves = {
        "welt_f5_ceiling": _concat_f5_story(f5_dir, "f5_story_welt"),
        "welt_prod": _run_pl("hsr_welt_zh", "male_s16", "hq", []),
        "welt_v2_def": _run_pl("hsr_welt_zh", "male_s16", v2_def_qt, v2_def_ps),
        "welt_v2_best": _run_pl("hsr_welt_zh", "male_s16", v2_best_qt, v2_best_ps),
        "sparkle_f5_ceiling": _concat_f5_story(f5_dir, "f5_story_sparkle"),
        "sparkle_prod": _run_pl("hsr_sparkle_zh", "female_sf", "hq", []),
        "sparkle_p6_nopool": _run_pl("hsr_sparkle_zh", "female_sf", "hq", f_patches),
        "sparkle_p6_pool": _run_pl("p6_sparkle_pool", "female_sf", "hq", f_patches),
    }
    equalized_wavs(wav_dir, raw_waves, target_db=-20.0)

    uris = {"welt_ref": _audio_data_uri(welt_ref_p), "sparkle_ref": _audio_data_uri(sparkle_ref_p)}
    meta_stats: dict[str, dict[str, Any]] = {}
    for k in raw_waves:
        p = wav_dir / f"{k}.wav"
        arr, _ = sf.read(p, dtype="float64")
        if not check_wav_sanity(arr, SR)["ok"]:
            raise RuntimeError(f"Preview WAV sanity failed: {p}")
        bs = _band_stats_wav(arr)
        meta_stats[k] = {
            "duration_s": round(len(arr) / float(SR), 2),
            "c1_7_std": bs["c1_7"]["temporal_std_db"],
            "c1_7_flux": bs["c1_7"]["frame_flux_db"],
        }
        uris[k] = _audio_data_uri(p)

    def _card(title: str, sub: str, key: str, badge: str) -> str:
        st = meta_stats.get(key)
        st_s = f" | {st['duration_s']}s | c1..7 std/flux={st['c1_7_std']}/{st['c1_7_flux']}" if st else ""
        return (
            f"<div class='card'><div class='row'><span class='badge'>{html_lib.escape(badge)}</span>"
            f"<b>{html_lib.escape(title)}</b><span class='meta'>{html_lib.escape(sub + st_s)}</span></div>"
            f"<audio controls preload='metadata' src='{uris[key]}'></audio></div>"
        )

    sa = eval_doc.get("s_sh_audit") or {}
    fa = eval_doc.get("old_f5_s_sh_audit") or {}
    ev_rows = []
    for k, r in (eval_doc.get("arms") or {}).items():
        ev_rows.append(
            f"<tr><td><code>{html_lib.escape(k)}</code></td>"
            f"<td>{r.get('f0_med_hz', '-')} ({r.get('delta_f0_st', 0):+.2f})</td>"
            f"<td>{r['c1_7']['temporal_std_db']}/{r['c1_7']['frame_flux_db']}</td>"
            f"<td>{r.get('cer', '-')} ({r.get('total_edits', '-')})</td>"
            f"<td>{r.get('sim_target', '-')}</td><td>{r.get('margin', '-')}</td></tr>"
        )

    paras_html = "".join(f"<li>{html_lib.escape(t)}</li>" for t in zh_ex)
    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>Stage P6 完整男女声 0.0 MB 新基座 vs 335M F5 上限试听（Welt + Sparkle）</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f141a; color: #e6edf3; max-width: 980px; margin: 28px auto; padding: 0 18px; line-height: 1.55; }}
  h1, h2 {{ color: #79c0ff; }}
  .panel {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px; margin-bottom: 18px; }}
  .card {{ background: #0d1117; border: 1px solid #2b313a; border-radius: 8px; padding: 12px; margin: 10px 0; }}
  .row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 8px; }}
  .badge {{ background: #1f6feb; color: #fff; padding: 2px 8px; border-radius: 999px; font-size: 12px; }}
  .meta {{ color: #8b949e; font-size: 13px; }}
  audio {{ width: 100%; height: 38px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #2b313a; padding: 6px 8px; text-align: left; }}
  th {{ color: #79c0ff; }}
</style>
</head>
<body>
<h1>Stage P6 中文《看不见的女朋友》完整对比（前6段 · 等响度 -20 dBFS）</h1>
<p class="meta">生成时间：{datetime.now(timezone.utc).isoformat()} | 运行时 0.0 MB 权重 vs 335M F5 上限参照 | 男声调参最佳：<code>{html_lib.escape(best_arm)}</code></p>

<div class="panel">
  <h2>一、平翘舌 (`s` vs `ʂ`) 频谱质心对照</h2>
  <ul>
    <li>旧 F5 带口音男声：<code>s={fa.get('s_centroid_hz', '-')} Hz</code> vs <code>ʂ={fa.get('sh_centroid_hz', '-')} Hz</code>（差值：<b>{fa.get('delta_s_minus_sh_hz', '-')} Hz</b>）</li>
    <li>新版无口音男声（<code>{BANK_NAME}</code>）：<code>s={sa.get('s_centroid_hz', '-')} Hz</code> vs <code>ʂ={sa.get('sh_centroid_hz', '-')} Hz</code>（差值：<b>+{sa.get('delta_s_minus_sh_hz', '-')} Hz</b>，门禁：{sa.get('passed', '-')}）</li>
  </ul>
</div>

<div class="panel">
  <h2>二、瓦尔特·杨（Welt / hsr_welt_zh）5路试听</h2>
  {_card("真人原声参考（Welt 干声）", f"{welt_ref_dur}s", "welt_ref", "REF")}
  {_card("335M F5-TTS 上限参照（F5 直接克隆 Welt）", "神经网络上限对比基准", "welt_f5_ceiling", "F5-335M")}
  {_card("现役生产基线（male_s16 HQ）", "旧男声基座", "welt_prod", "PROD")}
  {_card(f"P6 无口音新男声默认 HQ（{BANK_NAME}）", "0.0 MB 纯参数声码器", "welt_v2_def", "P6-V2-DEF")}
  {_card(f"P6 无口音新男声调参（{best_arm}）", f"quality_tier={v2_best_qt}", "welt_v2_best", "P6-V2-BEST")}
</div>

<div class="panel">
  <h2>三、花火（Sparkle / hsr_sparkle_zh）5路试听</h2>
  {_card("真人原声参考（Sparkle 干声）", f"{sparkle_ref_dur}s", "sparkle_ref", "REF")}
  {_card("335M F5-TTS 上限参照（F5 直接克隆 Sparkle）", "神经网络上限对比基准", "sparkle_f5_ceiling", "F5-335M")}
  {_card("现役生产基线（female_sf HQ）", "旧女声基座", "sparkle_prod", "PROD")}
  {_card("P6 新女声无池默认 HQ（f5_zh_female_500）", "0.0 MB 纯参数声码器", "sparkle_p6_nopool", "P6-F-NOPOOL")}
  {_card("P6 新女声有池默认 HQ（f5_zh_female_500 + pool）", "0.0 MB 纯参数声码器", "sparkle_p6_pool", "P6-F-POOL")}
</div>

<div class="panel">
  <h2>四、f5_zh_male_v2_500 ZH_DEV10 客观评测</h2>
  <table>
    <thead><tr><th>方案</th><th>F0 (Δst)</th><th>c1..7 std/flux</th><th>CER_norm (ed)</th><th>sim_target</th><th>margin</th></tr></thead>
    <tbody>{''.join(ev_rows)}</tbody>
  </table>
</div>

<div class="panel">
  <h2>五、试听文本（前 6 段）</h2>
  <ol>{paras_html}</ol>
</div>
</body>
</html>
"""
    out_html = out_root / "p6_zh_v2_complete_preview.html"
    out_html.write_text(html_text, encoding="utf-8")
    log(f"[P6-V2-Preview] Wrote {out_html} ({out_html.stat().st_size / (1024.0 * 1024.0):.2f} MB)", flush=True)
    return out_html


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage P6 broadcast Mandarin male v2 bank builder & evaluator.")
    ap.add_argument("action", choices=("build", "eval", "preview-html", "all"))
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--f5-dir", type=Path, default=V2_F5_DIR)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--best-arm", type=str, default=None)
    args = ap.parse_args()

    if args.action in ("build", "all"):
        build_p6_male_v2_bank(f5_dir=args.f5_dir, out_root=args.out_root, workers=args.workers)
    if args.action in ("eval", "all"):
        eval_p6_male_v2_bank(out_root=args.out_root, skip_judge=args.skip_judge)
        print((args.out_root / "p6_male_v2_eval.md").read_text(encoding="utf-8"), flush=True)
    if args.action in ("preview-html", "all"):
        build_p6_complete_preview_html(f5_dir=args.f5_dir, out_root=args.out_root, best_arm=args.best_arm)


if __name__ == "__main__":
    main()
