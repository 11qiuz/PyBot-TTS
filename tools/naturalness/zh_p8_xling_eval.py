"""Track X1 Bilingual ZH+EN Code-Switch Evaluation & `-20 dBFS` HTML Preview.

Compares baseline cross-lingual P3c (`zh_p7_preset="off"`) against Track X1 Stage P8
bridge (`zh_p7_preset="p8_full"`) across 8 realistic ZH+EN code-switch sentences on
`welt`, `ssb0073`, and `sparkle`.

Strictly `0.0 MB` runtime neural network weights (`allow_pickle=False`).
Outputs under `exp_20_pybot_larynx/samples/zh_nat_p8/`:
  - `p8_xling_eval.json`
  - `p8_xling_eval.md`
  - `p8_xling_preview.html`
  - `p8_xling_wavs/*.wav`
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html as html_lib
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.clone.profile import extract_clone_profile_from_wavs
from exp_20_pybot_larynx.clone.zh_p7_runtime import _AW2, enroll_zh_p7_speaker
from exp_20_pybot_larynx.multilingual.renderer import DEFAULT_SEAM_PARAMS, register_default_frontends, synthesize_multilingual_native
from exp_v5_eval.metrics import check_wav_sanity

from .en_nat_p4_welt_demo import _build_welt_ref_preview, _concat_with_pauses
from .en_nat_step1 import STUDIO_SEED
from .en_nat_step2_clone_ab import _l2_norm, _to_16k
from .invisible_gf_zh_demo import _build_sparkle_ref_preview
from .m14_probe import equalized_wavs
from .m15_lj_data import write_json
from .zh_nat_p6_bank import _audio_data_uri, _read_24k_pcm
from .zh_p7_highorder_clone import _materialize_p7_refs
from .zh_p7_phase3_eval import audit_audio_realism
from .zh_p8_diag import P8_OUT_ROOT

XLING_TARGETS: tuple[str, ...] = ("welt", "ssb0073", "sparkle")

XLING_SENTENCES: tuple[tuple[str, str], ...] = (
    ("x1_01", "今天我们用 PyBot 测试 welcome to Beijing。"),
    ("x1_02", "请先 review 这个 pull request，确认没问题后再上线。"),
    ("x1_03", "下午两点有个 online meeting，记得提前打开 benchmark 报告。"),
    ("x1_04", "这套系统完全 zero weights，在 CPU 上也能保持 realtime 合成。"),
    ("x1_05", "周末去 coffee shop 喝杯拿铁，顺便聊一聊 next release 的计划。"),
    ("x1_06", "如果 audio quality 不达标，请先检查 baseline config 的参数。"),
    ("x1_07", "刚刚跑完 validation suite，整体 naturalness 提升非常明显。"),
    ("x1_08", "欢迎来到 voice studio 工作台，今天重点对比 cross lingual 一致性。"),
)


def _merge_lang_wav(wav: np.ndarray, events: list[Any], lang_code: str) -> np.ndarray:
    """Extract concatenated waveform intervals belonging to `lang_code` non-pause events."""
    spans: list[tuple[int, int]] = []
    n_smp = len(wav)
    for ev in events:
        if getattr(ev, "is_pause", False):
            continue
        if str(getattr(ev, "lang", "") or "").strip().lower() != lang_code:
            continue
        a = max(0, int(ev.start_fr) * HOP)
        b = min(n_smp, int(ev.end_fr) * HOP)
        if b > a:
            if spans and a <= spans[-1][1]:
                spans[-1] = (spans[-1][0], max(spans[-1][1], b))
            else:
                spans.append((a, b))
    if not spans:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate([wav[a:b] for a, b in spans]).astype(np.float64, copy=False)


def _active_rms_db(wav: np.ndarray) -> float:
    x = np.asarray(wav, dtype=np.float64).ravel()
    if len(x) < 64:
        return -60.0
    n_fr = len(x) // HOP
    if n_fr <= 0:
        return float(10.0 * np.log10(np.mean(x * x) + 1e-18))
    fr_e = np.mean(x[: n_fr * HOP].reshape(n_fr, HOP) ** 2, axis=1)
    peak_e = float(np.max(fr_e)) if len(fr_e) else 0.0
    act = fr_e > max(1e-10, peak_e * 0.02)
    sel = fr_e[act] if np.any(act) else fr_e
    return float(10.0 * np.log10(float(np.mean(sel)) + 1e-18))


def _pad_for_ecapa(wav_24k: np.ndarray, min_s: float = 0.60) -> np.ndarray:
    min_n = int(round(min_s * SR))
    if len(wav_24k) >= min_n or len(wav_24k) == 0:
        return wav_24k
    reps = int(np.ceil(float(min_n) / float(len(wav_24k))))
    return np.tile(wav_24k, reps)[:min_n]


def run_xling_benchmark(
    *,
    out_root: Path = P8_OUT_ROOT,
    log=print,
) -> dict[str, Any]:
    """Run bilingual ZH+EN Track X1 evaluation and write JSON/MD/HTML deliverables."""
    from tools.judge.judge_cli import JudgeModels, _edit_distance, compute_asr_error_simp, load_audio_16k_mono

    out_root.mkdir(parents=True, exist_ok=True)
    wav_dir = out_root / "p8_xling_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    register_default_frontends()
    ref_map = _materialize_p7_refs()
    ref_wavs = {sp: [_read_24k_pcm(p)[0] for p in ref_map[sp]] for sp in XLING_TARGETS}
    profs: dict[str, Any] = {}
    for sp in XLING_TARGETS:
        prof = extract_clone_profile_from_wavs(ref_map[sp], name=sp, profile_id=f"x1_{sp}")
        prof.p7_data = enroll_zh_p7_speaker(ref_wavs[sp], prof)
        profs[sp] = prof

    jm = JudgeModels(load_asr=True)
    centroids = {
        sp: _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in ref_map[sp]], axis=0), axis=0))
        for sp in XLING_TARGETS
    }

    # Build speaker concatenated references for preview & realism comparison
    ref_concat: dict[str, np.ndarray] = {}
    ref_preview_uris: dict[str, str] = {}
    welt_ref_p = wav_dir / "welt_ref.wav"
    sparkle_ref_p = wav_dir / "sparkle_ref.wav"
    _build_welt_ref_preview(welt_ref_p)
    _build_sparkle_ref_preview(sparkle_ref_p)
    ref_concat["welt"] = sf.read(welt_ref_p, dtype="float64")[0]
    ref_concat["sparkle"] = sf.read(sparkle_ref_p, dtype="float64")[0]
    ssb73_ref_p = wav_dir / "ssb0073_ref.wav"
    sf.write(ssb73_ref_p, _concat_with_pauses(ref_wavs["ssb0073"][:4], pause_s=0.35), SR)
    ref_concat["ssb0073"] = sf.read(ssb73_ref_p, dtype="float64")[0]
    for sp, rp in (("welt", welt_ref_p), ("ssb0073", ssb73_ref_p), ("sparkle", sparkle_ref_p)):
        ref_preview_uris[sp] = _audio_data_uri(rp)

    arms_cfg = (
        ("off_p3c", "off"),
        ("p8_full_x1", "p8_full"),
    )

    raw_preview_waves: dict[str, np.ndarray] = {}
    speaker_arm_results: dict[str, dict[str, Any]] = {}
    arm_summaries: dict[str, dict[str, Any]] = {}

    for arm_name, preset in arms_cfg:
        log(f"[X1-Eval] Synthesizing & scoring arm={arm_name} (zh_p7_preset={preset})...", flush=True)
        arm_rows: list[dict[str, Any]] = []
        for sp in XLING_TARGETS:
            prof = profs[sp]
            cent = centroids[sp]
            utt_waves: list[np.ndarray] = []
            rows: list[dict[str, Any]] = []
            tot_edits = 0
            tot_ref_len = 0

            for idx, (uid, txt) in enumerate(XLING_SENTENCES):
                wav, ctrl, meta = synthesize_multilingual_native(
                    txt,
                    target_profile=prof,
                    clone_strength=0.90,
                    seam_params=DEFAULT_SEAM_PARAMS,
                    xling_clone=True,
                    base_policy="auto",
                    quality_tier="realtime",
                    clone_f0=True,
                    clone_rate=False,
                    zh_p7_preset=preset,
                    return_events=True,
                    seed=STUDIO_SEED + idx,
                )
                if not check_wav_sanity(wav, SR, expected_sr=SR)["ok"]:
                    raise RuntimeError(f"Sanity check failed for {sp}/{arm_name}/{uid}")

                events = list(meta.get("events") or [])
                zh_wav = _merge_lang_wav(wav, events, "zh")
                en_wav = _merge_lang_wav(wav, events, "en")

                emb_full = jm.embed(_to_16k(wav))
                emb_zh = jm.embed(_to_16k(_pad_for_ecapa(zh_wav))) if len(zh_wav) > 0 else emb_full
                emb_en = jm.embed(_to_16k(_pad_for_ecapa(en_wav))) if len(en_wav) > 0 else emb_full

                sim_tgt = float(np.dot(emb_full, cent))
                sim_zh = float(np.dot(emb_zh, cent))
                sim_en = float(np.dot(emb_en, cent))
                sim_zh_en = float(np.dot(emb_zh, emb_en))

                rms_diff_db = abs(_active_rms_db(zh_wav) - _active_rms_db(en_wav))

                n_fr = len(ctrl.f0_hz)
                zh_m = np.zeros(n_fr, dtype=bool)
                en_m = np.zeros(n_fr, dtype=bool)
                for ev in events:
                    if getattr(ev, "is_pause", False):
                        continue
                    a, b = max(0, int(ev.start_fr)), min(n_fr, int(ev.end_fr))
                    lg = str(getattr(ev, "lang", "") or "").strip().lower()
                    if lg == "zh":
                        zh_m[a:b] = True
                    elif lg == "en":
                        en_m[a:b] = True
                voi = np.asarray(ctrl.voiced, dtype=bool) & (np.asarray(ctrl.f0_hz, dtype=np.float64) > 40.0)
                f0_zh = float(np.median(ctrl.f0_hz[zh_m & voi])) if np.any(zh_m & voi) else 0.0
                f0_en = float(np.median(ctrl.f0_hz[en_m & voi])) if np.any(en_m & voi) else 0.0
                f0_diff_st = abs(12.0 * np.log2(max(f0_zh, 40.0) / max(f0_en, 40.0))) if (f0_zh > 40 and f0_en > 40) else 0.0

                aw_zh = np.sum(np.exp(2.0 * np.clip(ctrl.log_env[zh_m & voi], -16.0, 5.0)) * _AW2[None, :], axis=1)
                aw_en = np.sum(np.exp(2.0 * np.clip(ctrl.log_env[en_m & voi], -16.0, 5.0)) * _AW2[None, :], axis=1)
                aw_diff_db = (
                    abs(10.0 * np.log10(max(float(np.mean(aw_zh)), 1e-18) / max(float(np.mean(aw_en)), 1e-18)))
                    if (len(aw_zh) > 0 and len(aw_en) > 0)
                    else 0.0
                )

                hyp = jm.transcribe(_to_16k(wav), "mixed")
                _, cer = compute_asr_error_simp(txt, hyp, "mixed")
                from tools.judge.judge_cli import normalize_for_cer, to_simplified_zh

                ref_seq = normalize_for_cer(to_simplified_zh(txt))
                hyp_seq = normalize_for_cer(to_simplified_zh(hyp))
                eds = _edit_distance(ref_seq, hyp_seq)
                tot_edits += eds
                tot_ref_len += max(1, len(ref_seq))

                row = {
                    "id": uid,
                    "text": txt,
                    "hyp": hyp,
                    "cer": round(cer, 4),
                    "edits": int(eds),
                    "sim_target": round(sim_tgt, 4),
                    "sim_zh": round(sim_zh, 4),
                    "sim_en": round(sim_en, 4),
                    "sim_zh_en": round(sim_zh_en, 4),
                    "rms_diff_db": round(rms_diff_db, 3),
                    "aw_diff_db": round(aw_diff_db, 3),
                    "f0_diff_st": round(f0_diff_st, 3),
                    "bridge_active": bool(meta.get("zh_p8_xling_bridge", False)),
                }
                rows.append(row)
                utt_waves.append(wav)

            concat_wav = _concat_with_pauses(utt_waves, pause_s=0.40)
            prev_key = f"{sp}_{arm_name}"
            raw_preview_waves[prev_key] = concat_wav
            real_aud = audit_audio_realism(concat_wav, ref_concat[sp])

            sp_summary = {
                "speaker": sp,
                "arm": arm_name,
                "preset": preset,
                "sim_target": round(float(np.mean([r["sim_target"] for r in rows])), 4),
                "sim_zh": round(float(np.mean([r["sim_zh"] for r in rows])), 4),
                "sim_en": round(float(np.mean([r["sim_en"] for r in rows])), 4),
                "sim_zh_en": round(float(np.mean([r["sim_zh_en"] for r in rows])), 4),
                "rms_diff_db": round(float(np.mean([r["rms_diff_db"] for r in rows])), 3),
                "aw_diff_db": round(float(np.mean([r["aw_diff_db"] for r in rows])), 3),
                "f0_diff_st": round(float(np.mean([r["f0_diff_st"] for r in rows])), 3),
                "cer": round(float(tot_edits) / float(max(1, tot_ref_len)), 4),
                "total_edits": int(tot_edits),
                "drop18": int(real_aud["drop18"]),
                "drop24": int(real_aud["drop24"]),
                "crest_db": float(real_aud["crest_db"]),
                "hi_lo_err_db": float(real_aud["hi_lo_err_db"]),
                "realism_ok": bool(real_aud["realism_ok"]),
                "loudness_ok": bool(real_aud["loudness_ok"]),
                "utterances": rows,
            }
            speaker_arm_results[f"{sp}/{arm_name}"] = sp_summary
            arm_rows.append(sp_summary)

        arm_summaries[arm_name] = {
            "arm": arm_name,
            "preset": preset,
            "mean_sim_target": round(float(np.mean([r["sim_target"] for r in arm_rows])), 4),
            "mean_sim_zh": round(float(np.mean([r["sim_zh"] for r in arm_rows])), 4),
            "mean_sim_en": round(float(np.mean([r["sim_en"] for r in arm_rows])), 4),
            "mean_sim_zh_en": round(float(np.mean([r["sim_zh_en"] for r in arm_rows])), 4),
            "mean_rms_diff_db": round(float(np.mean([r["rms_diff_db"] for r in arm_rows])), 3),
            "mean_aw_diff_db": round(float(np.mean([r["aw_diff_db"] for r in arm_rows])), 3),
            "mean_f0_diff_st": round(float(np.mean([r["f0_diff_st"] for r in arm_rows])), 3),
            "mean_cer": round(float(np.mean([r["cer"] for r in arm_rows])), 4),
            "total_drop18": int(sum(r["drop18"] for r in arm_rows)),
            "total_drop24": int(sum(r["drop24"] for r in arm_rows)),
        }

    equalized_wavs(wav_dir, raw_preview_waves, target_db=-20.0)
    uris = {**{f"{sp}_ref": u for sp, u in ref_preview_uris.items()}}
    for k in raw_preview_waves:
        uris[k] = _audio_data_uri(wav_dir / f"{k}.wav")

    def _card(title: str, sub: str, key: str, badge: str) -> str:
        return (
            f"<div class='card'><div class='row'><span class='badge'>{html_lib.escape(badge)}</span>"
            f"<b>{html_lib.escape(title)}</b><span class='meta'>{html_lib.escape(sub)}</span></div>"
            f"<audio controls preload='metadata' src='{uris[key]}'></audio></div>"
        )

    panels = []
    for sp, sp_label in (("welt", "Welt (hsr_welt_zh)"), ("ssb0073", "SSB0073"), ("sparkle", "Sparkle (hsr_sparkle_zh)")):
        r_off = speaker_arm_results[f"{sp}/off_p3c"]
        r_on = speaker_arm_results[f"{sp}/p8_full_x1"]
        sub_off = (
            f"sim={r_off['sim_target']} (zh={r_off['sim_zh']}, en={r_off['sim_en']}, zh<->en={r_off['sim_zh_en']}) | "
            f"|ΔRMS|={r_off['rms_diff_db']}dB |ΔF0|={r_off['f0_diff_st']}st | CER={r_off['cer']} | drop18={r_off['drop18']} crest={r_off['crest_db']}dB"
        )
        sub_on = (
            f"sim={r_on['sim_target']} (zh={r_on['sim_zh']}, en={r_on['sim_en']}, zh<->en={r_on['sim_zh_en']}) | "
            f"|ΔRMS|={r_on['rms_diff_db']}dB |ΔF0|={r_on['f0_diff_st']}st | CER={r_on['cer']} | drop18={r_on['drop18']} crest={r_on['crest_db']}dB"
        )
        panels.append(
            f"<div class='panel'><h2>{html_lib.escape(sp_label)}</h2>"
            + _card("Human Reference", "干声参考", f"{sp}_ref", "REF")
            + _card("Baseline (zh_p7_preset=off)", sub_off, f"{sp}_off_p3c", "OFF-P3C")
            + _card("Track X1 (zh_p7_preset=p8_full)", sub_on, f"{sp}_p8_full_x1", "X1-P8FULL")
            + "</div>"
        )

    html_doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>Track X1 双语 ZH+EN 桥接对比试听（off vs p8_full）</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f141a; color: #e6edf3; max-width: 1080px; margin: 28px auto; padding: 0 18px; line-height: 1.55; }}
  h1, h2 {{ color: #79c0ff; }}
  .panel {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px; margin-bottom: 18px; }}
  .card {{ background: #0d1117; border: 1px solid #2b313a; border-radius: 8px; padding: 12px; margin: 10px 0; }}
  .row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 8px; }}
  .badge {{ background: #238636; color: #fff; padding: 2px 8px; border-radius: 999px; font-size: 12px; }}
  .meta {{ color: #8b949e; font-size: 13px; }}
  audio {{ width: 100%; height: 38px; }}
</style>
</head>
<body>
<h1>Track X1 双语 ZH+EN Stage P8 桥接评测（-20 dBFS）</h1>
<p class="meta">生成时间：{datetime.now(timezone.utc).isoformat()} | 运行时 0.0 MB 权重 | 8句 ZH+EN 混读 x 3说话人</p>
{''.join(panels)}
</body>
</html>
"""
    out_html = out_root / "p8_xling_preview.html"
    out_html.write_text(html_doc, encoding="utf-8")

    doc = {
        "schema": "zh-nat-p8-xling-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "sentences": [{"id": uid, "text": txt} for uid, txt in XLING_SENTENCES],
        "summary": arm_summaries,
        "speakers": speaker_arm_results,
        "preview_html": str(out_html),
    }
    write_json(out_root / "p8_xling_eval.json", doc)

    md = [
        "# Track X1 双语 ZH+EN Stage P8 桥接评测报告（`0.0 MB` 权重）",
        "",
        "## 3说话人均值汇总（8句 ZH+EN 混读）",
        "| 方案 | `sim_target` | `sim_zh` | `sim_en` | `sim(ZH,EN)` | `|ΔRMS|_dB` | `|ΔAW|_dB` | `|ΔF0|_st` | `CER` | `drop18` | `drop24` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_name, _ in arms_cfg:
        s = arm_summaries[arm_name]
        md.append(
            f"| `{arm_name}` | {s['mean_sim_target']} | {s['mean_sim_zh']} | {s['mean_sim_en']} | "
            f"{s['mean_sim_zh_en']} | {s['mean_rms_diff_db']} | {s['mean_aw_diff_db']} | "
            f"{s['mean_f0_diff_st']} | {s['mean_cer']} | {s['total_drop18']} | {s['total_drop24']} |"
        )
    md.extend([
        "",
        "## 分说话人明细",
        "| 目标 / 方案 | `sim_target` | `sim_zh` | `sim_en` | `sim(ZH,EN)` | `|ΔRMS|_dB` | `|ΔF0|_st` | `CER` (`ed`) | `drop18` | `drop24` | `crest_db` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for sp in XLING_TARGETS:
        for arm_name, _ in arms_cfg:
            r = speaker_arm_results[f"{sp}/{arm_name}"]
            md.append(
                f"| `{sp}/{arm_name}` | {r['sim_target']} | {r['sim_zh']} | {r['sim_en']} | "
                f"{r['sim_zh_en']} | {r['rms_diff_db']} | {r['f0_diff_st']} | "
                f"{r['cer']} ({r['total_edits']}) | {r['drop18']} | {r['drop24']} | {r['crest_db']} |"
            )
    (out_root / "p8_xling_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log(f"[X1-Eval] Wrote {out_root / 'p8_xling_eval.md'} & {out_html}", flush=True)
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description="Track X1 bilingual ZH+EN Stage P8 bridge benchmark.")
    ap.add_argument("--out-root", type=Path, default=P8_OUT_ROOT)
    args = ap.parse_args()
    doc = run_xling_benchmark(out_root=args.out_root)
    print("summary=", doc["summary"])


if __name__ == "__main__":
    main()
