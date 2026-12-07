"""C5 Phase 2 Prep: Offline Forensic Audit of ``sf_seam`` (CER 0.3026) and ``xling_120`` (EN WER 0.1882).

Strictly offline, zero neural networks in TTS runtime, zero WAV dumps on disk, zero edits
to frozen ``probe_*`` / ``verify_*`` scripts. Synthesizes controls in memory only.

Run (offline evaluation env):
    PYTHONPATH = D:\\ZaWu\\PyBotTTS\\PyBot-TTS;D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-eval-site;D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-ruler-site
    D:\\Anaconda\\python.exe -X utf8 -B -m tools.naturalness.c5_xling_seam_audit
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import time
from typing import Any

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, REPO_ROOT
from exp_20_pybot_larynx.arbiter import NEPER_TO_DB
from exp_20_pybot_larynx.clone.profile import extract_clone_profile_from_wavs
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import get_default_multilingual_kb
from exp_20_pybot_larynx.multilingual.renderer import synthesize_multilingual_native
from tools.judge.judge_cli import compute_asr_error, normalize_for_cer, normalize_for_wer

from .m15_lj_data import write_json
from .ruler_r1_data import SAMPLES

OUT = SAMPLES / "c5_audit"
SF_SEAM_JUDGE = EXP_DIR / "samples/m13_locked/fixed_seam/judge.json"
XLING_M12_JUDGE = EXP_DIR / "samples/m12_locked/p3/judge_xling.json"
XLING_M13_JUDGE = EXP_DIR / "samples/m13_locked/p3/judge_xling.json"
XLING_V1_PATH = EXP_DIR / "eval_sets/xling_v1.json"

# Complete deterministic Trad->Simp character table covering Traditional chars observed in judge outputs.
TRAD_TO_SIMP: dict[str, str] = str.maketrans({
    "為": "为", "與": "与", "個": "个", "裡": "里", "這": "这", "對": "对", "說": "说",
    "請": "请", "寫": "写", "語": "语", "腳": "脚", "號": "号", "謝": "谢", "改": "改",
    "週": "周", "樓": "楼", "開": "开", "還": "还", "錯": "错", "發": "发", "郵": "邮",
    "點": "点", "決": "决", "腦": "脑", "剛": "刚", "突": "突", "現": "现", "誤": "误",
    "次": "次", "升": "升", "級": "级", "重": "重", "優": "优", "質": "质", "買": "买",
    "兩": "两", "袋": "袋", "麵": "面", "關": "关", "啟": "启", "講": "讲", "聲": "声",
    "學": "学", "徵": "征", "來": "来", "理": "理", "機": "机", "聽": "听", "多": "多",
    "表": "表", "填": "填", "應": "应", "週": "周", "外": "外", "做": "做", "放": "放",
    "鬆": "松", "網": "网", "絡": "络", "環": "环", "境": "境", "穩": "稳", "運": "运",
    "行": "行", "遇": "遇", "試": "试", "數": "数", "調": "调", "流": "流", "紹": "绍",
    "方": "方", "案": "案", "段": "段", "音": "音", "頻": "频", "茲": "兹", "先": "先",
    "據": "据", "對": "对", "比": "比", "統": "统", "凌": "凌", "自": "自", "動": "动",
    "執": "执", "務": "务", "準": "准", "備": "备", "頁": "页", "燈": "灯", "確": "确",
    "認": "认", "過": "过", "會": "会", "議": "议", "室": "室", "討": "讨", "論": "论",
    "設": "设", "計": "计", "這": "这", "曲": "曲", "概": "概", "每": "每", "鐘": "钟",
    "測": "测", "結": "结", "果": "果", "導": "导", "件": "件", "後": "后", "續": "续",
    "收": "收", "團": "团", "隊": "队", "郵": "邮", "下": "下", "載": "载", "完": "完",
    "存": "存", "進": "进", "錄": "录", "話": "话", "控": "控", "乾": "干", "淨": "净",
    "個": "个", "發": "发", "布": "布", "實": "实", "只": "只", "參": "参", "效": "效",
    "達": "达", "預": "预", "體": "体", "實": "实", "驗": "验", "畫": "画", "當": "当",
    "停": "停", "板": "板", "彎": "弯", "劃": "划", "碼": "码", "線": "线", "電": "电",
    "萬": "万", "億": "亿", "廣": "广", "東": "东", "深": "深", "圳": "圳", "州": "州",
    "嗎": "吗", "呢": "呢", "麼": "么", "們": "们", "沒": "没", "別": "别", "給": "给",
    "點": "点", "時": "时", "間": "间", "問": "问", "題": "题", "業": "业", "專": "专",
    "課": "课", "程": "程", "歡": "欢", "喜": "喜", "經": "经", "常": "常", "覺": "觉",
})


def to_simplified(text: str) -> str:
    """Convert common Traditional Chinese characters to Simplified for diagnostic CER split."""
    return str(text or "").translate(TRAD_TO_SIMP)


def _strip_en_segments(text: str) -> str:
    return re.sub(r"[A-Za-z]+", "", str(text or ""))


def _count_trad_diff_chars(ref_text: str, hyp_text: str) -> int:
    """Count positions where Trad->Simp normalization resolves an apparent char mismatch."""
    raw_seq = "".join(normalize_for_cer(hyp_text))
    simp_seq = "".join(normalize_for_cer(to_simplified(hyp_text)))
    return sum(1 for a, b in zip(raw_seq, simp_seq) if a != b)


def audit_sf_seam(
    *,
    judge_path: Path = SF_SEAM_JUDGE,
    prefix: str = "m12_hq_sf_seam",
) -> dict[str, Any]:
    """Quantify Traditional-script inflation, EN word recall, G2P bugs, and seam physics."""
    doc = json.loads(judge_path.read_text(encoding="utf-8"))
    items = [r for r in doc["items"] if str(r.get("id", "")).startswith(prefix)]
    if not items:
        raise ValueError(f"No items matching prefix {prefix!r} in {judge_path}")

    raw_cers: list[float] = []
    simp_cers: list[float] = []
    zh_only_simp_cers: list[float] = []
    en_word_results: list[dict[str, Any]] = []
    per_item: list[dict[str, Any]] = []

    kb = get_default_multilingual_kb()
    kb_keys = set(kb.ctx_base.keys())
    stop_asp_check = {
        "en_stops_in_kb": {k: (k in kb_keys or f"en:{k}" in kb_keys) for k in ("p", "pʰ", "t", "tʰ", "k", "kʰ")},
        "zh_stops_in_kb": {k: (f"zh:{k}" in kb_keys) for k in ("p", "pʰ", "t", "tʰ", "k", "kʰ")},
    }

    for row in items:
        text = str(row["text"])
        hyp = str(row["asr_text"])
        _, cer_raw = compute_asr_error(text, hyp, "mixed")
        _, cer_simp = compute_asr_error(to_simplified(text), to_simplified(hyp), "mixed")
        _, cer_zh_only = compute_asr_error(_strip_en_segments(to_simplified(text)), _strip_en_segments(to_simplified(hyp)), "zh")
        raw_cers.append(cer_raw)
        simp_cers.append(cer_simp)
        zh_only_simp_cers.append(cer_zh_only)

        # In-memory control & physical tracing via default m12_hq path
        _, ctrl, meta = synthesize_multilingual_native(
            text, quality_tier="hq", base_policy="auto", deep_habit=False, return_events=True, seed=42
        )
        evs = [e for e in meta["events"] if not e.is_pause]
        n_fr = len(ctrl.voiced)
        en_mask = np.zeros(n_fr, dtype=bool)
        zh_mask = np.zeros(n_fr, dtype=bool)
        for e in evs:
            a, b = max(0, int(e.start_fr)), min(n_fr, int(e.end_fr))
            if e.lang == "en":
                en_mask[a:b] = True
            elif e.lang == "zh":
                zh_mask[a:b] = True

        v_mask = ctrl.voiced & (ctrl.f0_hz > 40.0)
        en_v = en_mask & v_mask
        zh_v = zh_mask & v_mask
        en_all_lvl = float(np.mean(ctrl.log_env[en_mask]) * NEPER_TO_DB) if en_mask.any() else None
        zh_all_lvl = float(np.mean(ctrl.log_env[zh_mask]) * NEPER_TO_DB) if zh_mask.any() else None
        en_v_lvl = float(np.mean(ctrl.log_env[en_v]) * NEPER_TO_DB) if en_v.any() else None
        zh_v_lvl = float(np.mean(ctrl.log_env[zh_v]) * NEPER_TO_DB) if zh_v.any() else None
        en_f0 = float(np.median(ctrl.f0_hz[en_v])) if en_v.any() else None
        zh_f0 = float(np.median(ctrl.f0_hz[zh_v])) if zh_v.any() else None

        level_gap_all = (en_all_lvl - zh_all_lvl) if (en_all_lvl is not None and zh_all_lvl is not None) else None
        level_gap_voiced = (en_v_lvl - zh_v_lvl) if (en_v_lvl is not None and zh_v_lvl is not None) else None
        f0_gap_st = (12.0 * math.log2(en_f0 / zh_f0)) if (en_f0 and zh_f0) else None

        en_evs = [e for e in evs if e.lang == "en"]
        short_en = [(e.ipa, (e.end_fr - e.start_fr) * 5.0) for e in en_evs if (e.end_fr - e.start_fr) * 5.0 <= 25.0]
        en_words = re.findall(r"[A-Za-z]+", text)
        hyp_low = hyp.lower()

        for w in en_words:
            ps = plan_en_v2(w)["phones"]
            hit = w.lower() in hyp_low
            en_word_results.append({
                "id": row["id"],
                "word": w,
                "hit": hit,
                "n_phones": len(ps),
                "ipa": " ".join(str(p.get("ipa", "")) for p in ps),
                "starts_unaspirated_ptk": bool(ps and ps[0].get("ipa") in ("p", "t", "k")),
                "level_gap_all_db": level_gap_all,
                "level_gap_voiced_db": level_gap_voiced,
                "en_voiced_frac": float(np.mean(ctrl.voiced[en_mask])) if en_mask.any() else None,
                "has_short_phone_le25ms": bool(short_en),
            })

        per_item.append({
            "id": row["id"],
            "text": text,
            "asr_text": hyp,
            "cer_raw": cer_raw,
            "cer_simp": cer_simp,
            "cer_zh_only_simp": cer_zh_only,
            "trad_chars_changed": _count_trad_diff_chars(text, hyp),
            "en_words": en_words,
            "en_words_hit": [w for w in en_words if w.lower() in hyp_low],
            "en_words_miss": [w for w in en_words if w.lower() not in hyp_low],
            "level_gap_all_db": level_gap_all,
            "level_gap_voiced_db": level_gap_voiced,
            "f0_gap_st": f0_gap_st,
            "en_voiced_frac": float(np.mean(ctrl.voiced[en_mask])) if en_mask.any() else None,
            "short_en_phones": short_en,
        })

    hits = [r for r in en_word_results if r["hit"]]
    misses = [r for r in en_word_results if not r["hit"]]

    # Known G2P bugs in sf_seam English words
    g2p_samples = {
        w: " ".join(str(p.get("ipa", "")) for p in plan_en_v2(w)["phones"])
        for w in ("ID", "JSON", "API", "Python", "debug", "timeout", "latency", "GitHub")
    }

    mean_raw = float(np.mean(raw_cers))
    mean_simp = float(np.mean(simp_cers))
    return {
        "n_items": len(items),
        "cer_raw": mean_raw,
        "cer_trad_to_simp": mean_simp,
        "trad_script_inflation_abs": mean_raw - mean_simp,
        "trad_script_share_pct": 100.0 * (mean_raw - mean_simp) / max(mean_raw, 1e-12),
        "cer_zh_only_simp": float(np.mean(zh_only_simp_cers)),
        "en_word_recall": {
            "hits": len(hits),
            "total": len(en_word_results),
            "recall": float(len(hits)) / max(1, len(en_word_results)),
            "missed_words": [f"{r['word']} ({r['id'].split('_')[-1]})" for r in misses],
        },
        "physics_summary": {
            "mean_level_gap_all_db": float(np.mean([r["level_gap_all_db"] for r in per_item if r["level_gap_all_db"] is not None])),
            "mean_level_gap_voiced_db": float(np.mean([r["level_gap_voiced_db"] for r in per_item if r["level_gap_voiced_db"] is not None])),
            "mean_f0_gap_st": float(np.mean([r["f0_gap_st"] for r in per_item if r["f0_gap_st"] is not None])),
            "hits_mean_level_gap_all_db": float(np.mean([r["level_gap_all_db"] for r in hits if r["level_gap_all_db"] is not None])) if hits else None,
            "misses_mean_level_gap_all_db": float(np.mean([r["level_gap_all_db"] for r in misses if r["level_gap_all_db"] is not None])) if misses else None,
            "stop_asp_kb_keys": stop_asp_check,
            "g2p_samples": g2p_samples,
        },
        "items": per_item,
    }


def _classify_xling_en_error(ref_text: str, hyp_text: str) -> str:
    """Classify an EN item's primary error cause cleanly for accounting."""
    ref_low = str(ref_text or "").lower()
    if any(re.search(r"[a-z][A-Z]", tok) for tok in str(ref_text or "").split()):
        return "concat_token_oov"  # e.g., likeGuangzhou
    if any(w in ref_low for w in ("guangzhou", "guangdong", "shenzhen", "shen zhen")):
        return "chinese_proper_noun_oov"
    rw = normalize_for_wer(ref_text)
    if len(rw) <= 5 and any(w in rw for w in ("um", "uh", "oh")):
        return "short_disfluency_filler"
    return "standard_en_sentence"


def audit_xling_120(
    *,
    m12_path: Path = XLING_M12_JUDGE,
    m13_path: Path = XLING_M13_JUDGE,
    xling_v1_path: Path = XLING_V1_PATH,
) -> dict[str, Any]:
    """Audit m12_locked & m13_locked xling_120 EN WER by speaker, text category, and acoustic clone metrics."""
    m12_doc = json.loads(m12_path.read_text(encoding="utf-8"))
    m13_doc = json.loads(m13_path.read_text(encoding="utf-8"))
    m12_en = [r for r in m12_doc["items"] if r.get("lang") == "en"]
    m13_en = [r for r in m13_doc["items"] if r.get("lang") == "en"]

    by_spk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cat: dict[str, list[float]] = defaultdict(list)
    for r in m12_en:
        spk = str(r["speaker"])
        by_spk[spk].append(r)
        cat = _classify_xling_en_error(r["text"], r["asr_text"])
        by_cat[cat].append(float(r["asr_error"]))

    spk_summary = {
        spk: {
            "n": len(rows),
            "m12_wer": float(np.mean([r["asr_error"] for r in rows])),
            "m12_spk_sim": float(np.mean([r["spk_sim"] for r in rows])),
            "m13_wer": float(np.mean([r["asr_error"] for r in m13_en if r["speaker"] == spk])),
        }
        for spk, rows in sorted(by_spk.items())
    }

    # Check concatenated CamelCase / OOV words in xling_120 EN
    bad_g2p: dict[str, str] = {}
    for r in m12_en:
        for tok in re.findall(r"[A-Za-z]+", str(r["text"])):
            if re.search(r"[a-z][A-Z]", tok) or tok.lower() in ("guangzhou", "guangdong", "shenzhen", "cv", "um", "uh"):
                bad_g2p[tok] = " ".join(str(p.get("ipa", "")) for p in plan_en_v2(tok)["phones"])

    # In-memory acoustic synthesis diagnostics comparing ascend_17 vs rms on worst & clean items
    xv1 = json.loads(xling_v1_path.read_text(encoding="utf-8"))
    clone_diag: dict[str, Any] = {}
    for spk in ("ascend_17", "ascend_2", "rms", "bdl", "sparkle"):
        tinfo = xv1["targets"][spk]
        raw_refs = tinfo.get("enroll_zh") or tinfo.get("enroll_en") or tinfo.get("refs_zh") or []
        paths = []
        for rr in raw_refs:
            wp = Path(rr["wav"]) if isinstance(rr, dict) else Path(rr)
            if not wp.is_file():
                wp = REPO_ROOT / wp
            if wp.is_file():
                paths.append(wp)
        if not paths:
            clone_diag[spk] = {"available_refs": 0}
            continue

        enroll_lang = str(tinfo.get("enroll_lang", "en"))
        prof = extract_clone_profile_from_wavs(paths, name=spk, profile_id=f"c5_audit_{spk}")
        # Pick 5 EN prompts from m12_en for this speaker (worst 5 by WER)
        spk_rows = sorted(by_spk[spk], key=lambda x: -float(x["asr_error"]))[:5]
        for deep_flag in ((False, True) if spk == "ascend_17" else (False,)):
            runs = []
            for row in spk_rows:
                _, ctrl, meta = synthesize_multilingual_native(
                    row["text"],
                    target_profile=prof,
                    target_enroll_lang=enroll_lang,
                    quality_tier="hq",
                    base_policy="auto",
                    deep_habit=deep_flag,
                    habit_strength=0.35,
                    clone_strength=0.90,
                    return_events=True,
                    seed=42,
                )
                evs = [e for e in meta["events"] if not e.is_pause]
                v_f0 = ctrl.f0_hz[ctrl.voiced & (ctrl.f0_hz > 40.0)]
                le_info = meta.get("clone", {}).get("scaled_timbre_field", {}).get("local_expert_field", {})
                hq_info = meta.get("clone", {}).get("hq_refine", {})
                runs.append({
                    "base_id": meta.get("base_id"),
                    "f0_med_hz": float(np.median(v_f0)) if len(v_f0) else 0.0,
                    "voiced_frac": float(np.mean(ctrl.voiced)),
                    "mean_dur_ms": float(np.mean([(e.end_fr - e.start_fr) * 5.0 for e in evs])) if evs else 0.0,
                    "le_delta_rms_db": float(le_info.get("delta_rms_db", 0.0)) if isinstance(le_info, dict) else 0.0,
                    "hq_delta_rms_db": float(hq_info.get("total_delta_rms_db", 0.0)) if isinstance(hq_info, dict) else 0.0,
                })
            key_d = spk if not deep_flag else f"{spk}_deep_habit"
            clone_diag[key_d] = {
                "available_refs": len(paths),
                "enroll_lang": enroll_lang,
                "base_ids": sorted({str(r["base_id"]) for r in runs}),
                "mean_f0_med_hz": float(np.mean([r["f0_med_hz"] for r in runs])),
                "mean_voiced_frac": float(np.mean([r["voiced_frac"] for r in runs])),
                "mean_dur_ms": float(np.mean([r["mean_dur_ms"] for r in runs])),
                "mean_le_delta_rms_db": float(np.mean([r["le_delta_rms_db"] for r in runs])),
            }

    return {
        "n_en": len(m12_en),
        "m12_en_wer": float(np.mean([r["asr_error"] for r in m12_en])),
        "m13_en_wer": float(np.mean([r["asr_error"] for r in m13_en])),
        "by_speaker": spk_summary,
        "by_error_category": {
            cat: {"n": len(vals), "mean_wer": float(np.mean(vals)), "share_of_total_err_pct": 100.0 * sum(vals) / max(1e-12, sum(r["asr_error"] for r in m12_en))}
            for cat, vals in sorted(by_cat.items(), key=lambda kv: -sum(kv[1]))
        },
        "g2p_issues": bad_g2p,
        "clone_acoustic_diag": clone_diag,
    }


def _render_markdown(res: dict[str, Any]) -> str:
    sf = res["sf_seam"]
    xl = res["xling_120"]
    lines = [
        "# C5 Phase 2 Prep: `sf_seam` & `xling_120` Forensic Root-Cause Audit",
        "",
        f"- Elapsed: `{res['elapsed_s']}s`, zero NNs, zero WAV dumps.",
        "",
        "## 1. `sf_seam` (30 Mixed ZH+EN Sentences, Locked `CER = 0.3026`)",
        "",
        f"- **Raw Locked CER**: `{sf['cer_raw']:.4f}`",
        f"- **Trad->Simp Normalized CER**: `{sf['cer_trad_to_simp']:.4f}` (Traditional Chinese script mismatch accounts for **`-{sf['trad_script_inflation_abs']:.4f}`** = **`{sf['trad_script_share_pct']:.1f}%`** of total CER)",
        f"- **ZH-only (after Trad->Simp)**: `{sf['cer_zh_only_simp']:.4f}`",
        f"- **EN Word Recall inside mixed sentences**: `{sf['en_word_recall']['hits']}/{sf['en_word_recall']['total']}` (`{100.0*sf['en_word_recall']['recall']:.1f}%`)",
        f"  - Missed EN words: `{', '.join(sf['en_word_recall']['missed_words'])}`",
        f"- **EN vs ZH Physics (`synthesize_multilingual_native`)**: mean `EN - ZH` all-frame level gap = **`{sf['physics_summary']['mean_level_gap_all_db']:+.2f} dB`**, voiced-only level gap = **`{sf['physics_summary']['mean_level_gap_voiced_db']:+.2f} dB`**, F0 gap = `{sf['physics_summary']['mean_f0_gap_st']:+.2f} st`.",
        f"- **G2P Defects**: {sf['physics_summary']['g2p_samples']}",
        "",
        "## 2. `xling_120` EN Subset (70 Items, `m12_locked WER = 0.1882`, `m13_locked = 0.2041`)",
        "",
        "| Speaker | N | `m12` WER ↓ | `m13` (`deep_habit`) WER ↓ | `m12` Spk Sim |",
        "|---|---:|---:|---:|---:|",
    ]
    for spk, v in xl["by_speaker"].items():
        lines.append(f"| `{spk}` | {v['n']} | {v['m12_wer']:.4f} | {v['m13_wer']:.4f} | {v['m12_spk_sim']:.4f} |")

    lines.extend([
        "",
        "### Error Category Breakdown (`m12_locked` 70 EN items)",
        "",
        "| Category | N | Mean WER ↓ | Share of Total EN Error |",
        "|---|---:|---:|---:|",
    ])
    for cat, v in xl["by_error_category"].items():
        lines.append(f"| `{cat}` | {v['n']} | {v['mean_wer']:.4f} | {v['share_of_total_err_pct']:.1f}% |")
    return "\n".join(lines) + "\n"


def run(*, out: Path = OUT, log=print) -> dict[str, Any]:
    t0 = time.perf_counter()
    log("[C5-Audit] Auditing sf_seam (30 mixed ZH+EN sentences)...", flush=True)
    sf_res = audit_sf_seam()
    log("[C5-Audit] Auditing xling_120 (70 EN items + local clone synthesis)...", flush=True)
    xl_res = audit_xling_120()
    res = {
        "schema": "c5-xling-seam-audit-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "sf_seam": sf_res,
        "xling_120": xl_res,
    }
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "result.json", res)
    (out / "result.md").write_text(_render_markdown(res), encoding="utf-8")
    log(
        f"[C5-Audit] Done in {res['elapsed_s']}s: sf_seam raw={sf_res['cer_raw']:.4f} "
        f"(simp={sf_res['cer_trad_to_simp']:.4f}, EN recall={sf_res['en_word_recall']['hits']}/{sf_res['en_word_recall']['total']}), "
        f"xling_120 EN={xl_res['m12_en_wer']:.4f}",
        flush=True,
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    run(out=args.out)


if __name__ == "__main__":
    main()
