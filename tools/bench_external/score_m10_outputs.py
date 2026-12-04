#!/usr/bin/env python3
"""Score pulled Kaggle M10 external TTS outputs locally with the isolated offline judge.

Reads pulled `m10_ext_out/` (`ext_manifest.json` + `ext_stats.json`, or extracts a
`.zip` bundle first), constructs isolated manifests for `tools/judge/judge_cli.py`
and `tools/judge/score_paired_timbre.py`, invokes both under the offline judge
environment (`D:/ZaWu/PyBotTTS/.venvs/pybot-eval-site`), merges PyBot M9 / C0 /
Real Human cached baselines, and emits `m10_benchmark_summary.{json,md}`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[2]
XLING_EVAL_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "xling_v1.json"
PAIRED_SPLIT_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "paired_timbre" / "data" / "split.json"
PAIRED_WAV_ROOT = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "paired_timbre" / "data" / "wav"
M9_XLING_JUDGE = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m8_scaling_locked" / "p3" / "judge_xling.json"
M9_XLING_MANIFEST = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m8_scaling_locked" / "p3" / "manifest_xling.json"
M9_PT_MANIFEST = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m8_scaling_locked" / "paired_timbre" / "manifest.json"
M9_PT_IDENTITY = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m8_scaling_locked" / "paired_timbre" / "identity.json"
P0_JUDGE = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "p0_baseline" / "judge.json"
P0_SUMMARY = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "p0_baseline" / "summary.json"
M9_PT_WAV_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m8_scaling_locked" / "paired_timbre" / "wavs" / "m8_hq"
PT_TEST_WAV_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "paired_timbre" / "test" / "wavs"

DEFAULT_EXT_OUT = Path(r"D:\ZaWu\PyBotTTS\.cache\m10_ext_out")
DEFAULT_SITE_VENV = Path(r"D:\ZaWu\PyBotTTS\.venvs\pybot-eval-site")
DEFAULT_HF_HOME = Path(r"D:\ZaWu\PyBotTTS\.cache\hf")


def _offline_judge_env(site_dir: Path, hf_home: Path) -> dict[str, str]:
    env = dict(os.environ)
    py_paths = [str(REPO_ROOT)]
    if site_dir.exists():
        py_paths.append(str(site_dir))
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    env["PYTHONNOUSERSITE"] = "1"
    env["HF_HOME"] = str(hf_home)
    env["HF_HUB_OFFLINE"] = "1"
    return env


def _resolve_ext_dir(ext_path: Path, out_dir: Path) -> Path:
    if ext_path.is_file() and ext_path.suffix.lower() == ".zip":
        unpack_dir = out_dir / "_unpacked_ext"
        unpack_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ext_path, "r") as zf:
            zf.extractall(unpack_dir)
        hits = list(unpack_dir.rglob("ext_manifest.json"))
        if not hits:
            raise FileNotFoundError(f"ext_manifest.json not found inside zip {ext_path}")
        return hits[0].parent
    if (ext_path / "ext_manifest.json").is_file():
        return ext_path
    hits = list(ext_path.rglob("ext_manifest.json"))
    if hits:
        return hits[0].parent
    raise FileNotFoundError(f"Could not find ext_manifest.json under {ext_path}")


def _resolve_ext_wav(ext_dir: Path, raw_wav: str) -> Path:
    p = Path(raw_wav)
    if p.is_file():
        return p
    norm = str(raw_wav).replace("\\", "/")
    for marker in ("/m10_ext_out/", "m10_ext_out/"):
        if marker in norm:
            cand = ext_dir / norm.split(marker, 1)[1]
            if cand.is_file():
                return cand
    cand = ext_dir / norm.lstrip("/")
    if cand.is_file():
        return cand
    return p


def _xling_references() -> dict[str, list[str]]:
    if M9_XLING_MANIFEST.is_file():
        doc = json.loads(M9_XLING_MANIFEST.read_text(encoding="utf-8"))
        return {str(k): [str((REPO_ROOT / v) if not Path(v).is_absolute() else Path(v)) for v in vs] for k, vs in doc.get("references", {}).items()}
    xl = json.loads(XLING_EVAL_JSON.read_text(encoding="utf-8"))
    refs: dict[str, list[str]] = {}
    for spk, info in xl.get("targets", {}).items():
        key = "refs_zh" if "refs_zh" in info else ("refs_en" if "refs_en" in info else ("enroll_zh" if "enroll_zh" in info else "enroll_en"))
        refs[spk] = [str(REPO_ROOT / str(r["wav"])) for r in info.get(key, [])]
    return refs


def build_judge_manifests(
    ext_dir: Path,
    out_dir: Path,
) -> tuple[Path, Path | None, dict[str, Any]]:
    ext_manifest = json.loads((ext_dir / "ext_manifest.json").read_text(encoding="utf-8"))
    ext_stats = json.loads((ext_dir / "ext_stats.json").read_text(encoding="utf-8")) if (ext_dir / "ext_stats.json").is_file() else {"systems": {}}
    ext_items = list(ext_manifest.get("items", []))

    # 1. judge_cli manifest covering xling_120 + fixed_zh + fixed_en + sf_seam
    judge_items: list[dict[str, Any]] = []
    pt_by_sys_spk: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    missing_wavs: list[str] = []

    for row in ext_items:
        sys_name = str(row["system"])
        subset = str(row["subset"])
        wav_p = _resolve_ext_wav(ext_dir, str(row["wav"]))
        if not wav_p.is_file():
            missing_wavs.append(str(wav_p))
            continue
        if subset == "paired_timbre":
            uid = str(row.get("uid") or str(row["id"]).split("_")[-1])
            pt_by_sys_spk[(sys_name, str(row["speaker"]))][uid] = str(wav_p)
        else:
            kind = "synth" if subset == "xling_120" else ("fixed" if subset in ("fixed_zh", "fixed_en") else "seam")
            judge_items.append({
                "id": f"{sys_name}_{subset}_{row['id']}",
                "pipeline": f"ext_{sys_name}_{subset}",
                "system": sys_name,
                "subset": subset,
                "speaker": str(row.get("speaker", "")),
                "lang": str(row.get("lang", "en")),
                "kind": kind,
                "text": str(row.get("text", "")),
                "wav": str(wav_p),
            })

    xling_manifest_path = out_dir / "ext_judge_manifest.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    xling_manifest_path.write_text(
        json.dumps(
            {
                "schema": 1,
                "eval_set": "eval_sets/xling_v1.json",
                "references": _xling_references(),
                "items": judge_items,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 2. paired_timbre manifest matching score_paired_timbre.py contract
    pt_manifest_path: Path | None = None
    split = json.loads(PAIRED_SPLIT_JSON.read_text(encoding="utf-8"))
    pt_test_uids = [str(u) for u in split["ids"]["test"]]
    pt_speakers = list(split["speakers"]["test"])  # ["bdl", "rms"]
    pt_items: list[dict[str, str]] = []
    included_variants: list[str] = []

    def _add_local_variant(variant_name: str, wav_root: Path) -> None:
        complete = all((wav_root / spk / f"{uid}.wav").is_file() for spk in pt_speakers for uid in pt_test_uids)
        if not complete:
            return
        included_variants.append(variant_name)
        for spk in pt_speakers:
            for uid in pt_test_uids:
                pt_items.append({
                    "uid": uid,
                    "speaker": spk,
                    "variant": variant_name,
                    "text": str(split["texts"][uid]),
                    "wav": str(wav_root / spk / f"{uid}.wav"),
                })

    _add_local_variant("pybot_m9", M9_PT_WAV_DIR)
    _add_local_variant("pybot_c0", PT_TEST_WAV_DIR / "c0")
    _add_local_variant("real_human", PT_TEST_WAV_DIR / "recorded")

    ext_systems_present = sorted({str(r["system"]) for r in ext_items if r.get("subset") == "paired_timbre"})
    for sys_name in ext_systems_present:
        complete = all(uid in pt_by_sys_spk.get((sys_name, spk), {}) for spk in pt_speakers for uid in pt_test_uids)
        if not complete:
            continue
        vname = f"ext_{sys_name}"
        included_variants.append(vname)
        for spk in pt_speakers:
            for uid in pt_test_uids:
                pt_items.append({
                    "uid": uid,
                    "speaker": spk,
                    "variant": vname,
                    "text": str(split["texts"][uid]),
                    "wav": pt_by_sys_spk[(sys_name, spk)][uid],
                })

    if "pybot_m9" in included_variants and len(included_variants) >= 2:
        if M9_PT_MANIFEST.is_file():
            m9_pt_doc = json.loads(M9_PT_MANIFEST.read_text(encoding="utf-8"))
            pt_ref_doc = {
                "enrollment_ids": m9_pt_doc["enrollment_ids"],
                "enrollment_texts": m9_pt_doc["enrollment_texts"],
                "references": m9_pt_doc["references"],
            }
        else:
            pt_ref_doc = {
                "enrollment_ids": list(split["ids"]["test_enroll"]),
                "enrollment_texts": [str(split["texts"][u]) for u in split["ids"]["test_enroll"]],
                "references": {
                    spk: [
                        {"uid": str(u), "text": str(split["texts"][str(u)]), "wav": str(PAIRED_WAV_ROOT / spk / f"{u}.wav")}
                        for u in split["ids"]["judge"]
                    ]
                    for spk in pt_speakers
                },
            }
        pt_manifest_path = out_dir / "ext_paired_timbre_manifest.json"
        pt_manifest_path.write_text(
            json.dumps(
                {
                    "baseline": "pybot_m9",
                    **pt_ref_doc,
                    "items": pt_items,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    meta = {
        "n_judge_items": len(judge_items),
        "n_pt_items": len(pt_items),
        "pt_variants": included_variants,
        "missing_wavs": missing_wavs[:20],
        "ext_stats": ext_stats,
    }
    return xling_manifest_path, pt_manifest_path, meta


def _summarize_judge_subsets(judge_doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    import math

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in judge_doc.get("items", []):
        pipe = str(row.get("pipeline", ""))
        lang = str(row.get("lang", ""))
        grouped[(pipe, str(row.get("subset", row.get("kind", ""))), lang)].append(row)

    # Also compute overall xling_120 per pipeline
    by_pipe: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in judge_doc.get("items", []):
        by_pipe[str(row.get("pipeline", ""))].append(row)

    out: dict[str, dict[str, Any]] = {}
    for pipe, rows in sorted(by_pipe.items()):
        sims = [float(r["spk_sim"]) for r in rows if r.get("spk_sim") is not None and math.isfinite(float(r["spk_sim"]))]
        errs = [float(r["asr_error"]) for r in rows if r.get("asr_error") is not None and math.isfinite(float(r["asr_error"]))]
        zh_errs = [float(r["asr_error"]) for r in rows if r.get("lang") == "zh" and r.get("asr_error") is not None]
        en_errs = [float(r["asr_error"]) for r in rows if r.get("lang") == "en" and r.get("asr_error") is not None]
        out[pipe] = {
            "n": len(rows),
            "spk_sim_mean": round(sum(sims) / len(sims), 4) if sims else None,
            "asr_error_mean": round(sum(errs) / len(errs), 4) if errs else None,
            "zh_cer_mean": round(sum(zh_errs) / len(zh_errs), 4) if zh_errs else None,
            "en_wer_mean": round(sum(en_errs) / len(en_errs), 4) if en_errs else None,
        }
    return out


def _read_pybot_cached_baselines() -> dict[str, Any]:
    baselines: dict[str, Any] = {}
    if M9_XLING_JUDGE.is_file():
        doc = json.loads(M9_XLING_JUDGE.read_text(encoding="utf-8"))
        rows = [r for r in doc.get("items", []) if r.get("pipeline") == "s13_p3_xling"]
        sims = [float(r["spk_sim"]) for r in rows if r.get("spk_sim") is not None]
        zh_errs = [float(r["asr_error"]) for r in rows if r.get("lang") == "zh" and r.get("asr_error") is not None]
        en_errs = [float(r["asr_error"]) for r in rows if r.get("lang") == "en" and r.get("asr_error") is not None]
        baselines["pybot_m9_xling120"] = {
            "n": len(rows),
            "spk_sim_mean": round(sum(sims) / len(sims), 4) if sims else None,
            "zh_cer_mean": round(sum(zh_errs) / len(zh_errs), 4) if zh_errs else None,
            "en_wer_mean": round(sum(en_errs) / len(en_errs), 4) if en_errs else None,
        }
    if M9_PT_IDENTITY.is_file():
        pt = json.loads(M9_PT_IDENTITY.read_text(encoding="utf-8"))
        if "m8_hq" in pt.get("variants", {}):
            v = pt["variants"]["m8_hq"]
            baselines["pybot_m9_paired_timbre"] = {
                "target_sim": round(float(v["target_sim"]["mean"]), 4),
                "margin": round(float(v["margin"]["mean"]), 4),
                "switch_margin": round(float(v["switch_margin"]["mean"]), 4),
                "both_identified": round(float(v["both_identified"]["mean"]), 4),
            }
    if P0_SUMMARY.is_file():
        baselines["p0_rtf"] = json.loads(P0_SUMMARY.read_text(encoding="utf-8")).get("rtf", {})
    return baselines


def _render_markdown_report(summary: dict[str, Any]) -> str:
    lines = [
        "# PyBot-TTS M10 External Open-Source TTS Benchmark (ZH+EN)",
        "",
        "| System | Footprint (MB) | Peak VRAM (MB) | Med RTF | P90 RTF | xling-120 Spk Sim | xling ZH CER | xling EN WER | PT Target Sim | PT Switch Margin |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    pb = summary.get("pybot_baselines", {})
    pb_x = pb.get("pybot_m9_xling120", {})
    pb_pt = pb.get("pybot_m9_paired_timbre", {})
    pb_rtf = pb.get("p0_rtf", {}).get("s13_clone", {}).get("median", 0.05)
    lines.append(
        f"| **PyBot M9 (0.0 MB ML)** | 0.0 (ML) | 0.0 | {pb_rtf:.4f} | — | "
        f"{pb_x.get('spk_sim_mean', '—')} | {pb_x.get('zh_cer_mean', '—')} | {pb_x.get('en_wer_mean', '—')} | "
        f"{pb_pt.get('target_sim', '—')} | {pb_pt.get('switch_margin', '—')} |"
    )

    ext_stats = summary.get("ext_stats", {}).get("systems", {})
    j_sum = summary.get("judge_subsets", {})
    pt_vars = summary.get("paired_timbre", {}).get("variants", {})
    for sys_name, st in sorted(ext_stats.items()):
        xl = j_sum.get(f"ext_{sys_name}_xling_120", {})
        pt = pt_vars.get(f"ext_{sys_name}", {})
        pt_t = round(float(pt["target_sim"]["mean"]), 4) if "target_sim" in pt else "—"
        pt_s = round(float(pt["switch_margin"]["mean"]), 4) if "switch_margin" in pt else "—"
        lines.append(
            f"| {sys_name} ({st.get('device', '?')}) | {st.get('model_plus_dep_mb', '—')} | {st.get('peak_vram_mb', '—')} | "
            f"{st.get('med_rtf', '—')} | {st.get('p90_rtf', '—')} | "
            f"{xl.get('spk_sim_mean', '—')} | {xl.get('zh_cer_mean', '—')} | {xl.get('en_wer_mean', '—')} | "
            f"{pt_t} | {pt_s} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ext-dir", type=Path, default=DEFAULT_EXT_OUT, help="Pulled m10_ext_out directory or m10_ext_out.zip")
    parser.add_argument("--out-dir", type=Path, default=None, help="Where to write judge manifests and summaries (default: ext-dir/scored)")
    parser.add_argument("--judge-python", type=Path, default=Path(sys.executable), help="Python interpreter for offline judge subprocesses")
    parser.add_argument("--site-dir", type=Path, default=DEFAULT_SITE_VENV, help="Offline eval site-packages directory")
    parser.add_argument("--hf-home", type=Path, default=DEFAULT_HF_HOME, help="Offline HuggingFace cache directory")
    parser.add_argument("--no-asr", action="store_true", help="Skip Whisper ASR in judge_cli.py")
    parser.add_argument("--dry-run", action="store_true", help="Build manifests and baseline summary without launching judge subprocesses")
    args = parser.parse_args()

    out_dir = args.out_dir or ((args.ext_dir.parent / f"{args.ext_dir.stem}_scored") if args.ext_dir.is_file() else (args.ext_dir / "scored"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ext_dir = _resolve_ext_dir(args.ext_dir, out_dir)

    xling_manifest, pt_manifest, meta = build_judge_manifests(ext_dir, out_dir)
    judge_out = out_dir / "ext_judge_results.json"
    pt_out = out_dir / "ext_paired_timbre_results.json"

    judge_subsets: dict[str, Any] = {}
    pt_doc: dict[str, Any] = {}
    if not args.dry_run:
        env = _offline_judge_env(args.site_dir, args.hf_home)
        if meta["n_judge_items"] > 0:
            cmd = [str(args.judge_python), "-B", "-m", "tools.judge.judge_cli", "--manifest", str(xling_manifest), "--out", str(judge_out)]
            if args.no_asr:
                cmd.append("--no-asr")
            subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)
            judge_subsets = _summarize_judge_subsets(json.loads(judge_out.read_text(encoding="utf-8")))

        if pt_manifest is not None:
            cmd_pt = [str(args.judge_python), "-B", "-m", "tools.judge.score_paired_timbre", str(pt_manifest), "--out", str(pt_out), "--baseline", "pybot_m9"]
            subprocess.run(cmd_pt, cwd=str(REPO_ROOT), env=env, check=True)
            pt_doc = json.loads(pt_out.read_text(encoding="utf-8"))

    summary = {
        "schema": "pybot_m10_benchmark_summary_v1",
        "ext_dir": str(ext_dir),
        "manifests": {
            "xling_and_native": str(xling_manifest),
            "paired_timbre": str(pt_manifest) if pt_manifest else None,
        },
        "meta": meta,
        "ext_stats": meta["ext_stats"],
        "pybot_baselines": _read_pybot_cached_baselines(),
        "judge_subsets": judge_subsets,
        "paired_timbre": pt_doc,
    }
    (out_dir / "m10_benchmark_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    md = _render_markdown_report(summary)
    (out_dir / "m10_benchmark_summary.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"[score_m10_outputs] Wrote summary -> {out_dir / 'm10_benchmark_summary.json'}")


if __name__ == "__main__":
    main()
