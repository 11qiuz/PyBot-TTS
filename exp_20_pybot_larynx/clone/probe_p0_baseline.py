"""P0 baseline benchmark across WebUI, Stage 13 native, Stage 13 + clone, C0, and uncloned base.

Reads `exp_20_pybot_larynx/eval_sets/xling_v1.json`, synthesizes all items into
`exp_20_pybot_larynx/samples/p0_baseline/`, computes pure-DSP seam metrics on
`sf_seam`, and writes `manifest.json`, `seams.json`, and `summary.json`.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import time
from typing import Any, Iterator
import zlib

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import EXP_DIR, HOP, SR  # noqa: E402
from exp_20_pybot_larynx.clone.profile import (  # noqa: E402
    VoiceCloneProfile,
    extract_clone_profile_from_wavs,
    load_wav_file_to_24k_mono,
)
from exp_20_pybot_larynx.clone.render_bilingual_id import render_c0  # noqa: E402
from exp_20_pybot_larynx.multilingual import renderer as s13_renderer  # noqa: E402
from exp_20_pybot_larynx.multilingual import synthesize_multilingual_native  # noqa: E402
from exp_v14_fluent_zh_tts.eval_v14 import _write_pcm16_wav  # noqa: E402
from pybot_webui.engine import LarynxStudioEngine  # noqa: E402
from tools.judge.seam_metrics import seam_metrics  # noqa: E402

EVAL_SET_PATH = EXP_DIR / "eval_sets" / "xling_v1.json"
OUT_DIR = EXP_DIR / "samples" / "p0_baseline"


def _seed_for(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) % 1_000_000)


def _register_profile(studio: LarynxStudioEngine, profile: VoiceCloneProfile) -> None:
    with studio._clone_lock:
        studio._clone_profiles[profile.profile_id] = profile


@contextmanager
def _capture_s13_switches() -> Iterator[list[float]]:
    """Capture exact language-switch timestamps (seconds) from Stage 13 without modifying renderer.py."""
    orig_build = s13_renderer.build_multilingual_native_control
    orig_concat = s13_renderer._concat_controls
    seg_events_queue: list[list[Any]] = []
    captured_times: list[float] = []

    def wrapped_build(events, f0_hz, voiced, kb):
        seg_events_queue.append(list(events))
        return orig_build(events, f0_hz, voiced, kb)

    def wrapped_concat(chunks):
        # Replicate chunk-offset calculation from _concat_controls
        cursor_fr = 0
        q_idx = 0
        for idx, (ctrl, pause_ms) in enumerate(chunks):
            n_fr = len(ctrl.voiced)
            # Speech segments are the chunks that went through build_multilingual_native_control
            # Match by checking if q_idx < len(seg_events_queue) and event end_fr matches n_fr
            if q_idx < len(seg_events_queue):
                evs = seg_events_queue[q_idx]
                ev_max = max((int(e.end_fr) for e in evs), default=0)
                if ev_max == n_fr:
                    non_pause = [e for e in evs if not e.is_pause]
                    for j in range(len(non_pause) - 1):
                        e0, e1 = non_pause[j], non_pause[j + 1]
                        if e0.lang != e1.lang:
                            sw_fr = 0.5 * (float(e0.end_fr) + float(e1.start_fr))
                            captured_times.append((cursor_fr + sw_fr) * float(HOP) / float(SR))
                    q_idx += 1
            cursor_fr += n_fr
            if pause_ms >= 20.0:
                cursor_fr += max(1, int(round(pause_ms / 5.0)))
        return orig_concat(chunks)

    s13_renderer.build_multilingual_native_control = wrapped_build
    s13_renderer._concat_controls = wrapped_concat
    try:
        yield captured_times
    finally:
        s13_renderer.build_multilingual_native_control = orig_build
        s13_renderer._concat_controls = orig_concat


def _save_wav(path: Path, wav: np.ndarray) -> float:
    arr = np.asarray(wav, dtype=np.float64).ravel()
    pk = float(np.max(np.abs(arr))) if arr.size else 0.0
    if pk > 0.98:
        arr = arr * (0.95 / pk)
    _write_pcm16_wav(path, arr, sr=SR)
    return float(len(arr) / float(SR))


def _rel(path: Path) -> str:
    return str(path.resolve().relative_to(REPO_ROOT.resolve())).replace("\\", "/")


def run_p0(
    *,
    eval_set_path: Path = EVAL_SET_PATH,
    out_dir: Path = OUT_DIR,
    limit_per_group: int = 0,
) -> dict[str, Any]:
    eval_doc = json.loads(eval_set_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_root = out_dir / "wavs"
    wav_root.mkdir(parents=True, exist_ok=True)

    studio = LarynxStudioEngine()
    studio.ensure_ready()

    items: list[dict[str, Any]] = []
    references: dict[str, list[str]] = {}
    errors: list[dict[str, Any]] = []
    rtf_records: dict[str, list[float]] = {}

    def record_rtf(pipe: str, rtf: float) -> None:
        rtf_records.setdefault(pipe, []).append(float(rtf))

    def try_render_webui(
        item_id: str,
        speaker: str,
        lang: str,
        text: str,
        pipe: str,
        out_path: Path,
        profile_id: str | None = None,
    ) -> bool:
        seed = _seed_for(f"{pipe}:{speaker}:{item_id}:{text}")
        params: dict[str, Any] = {"seed": seed}
        if profile_id is not None:
            params["clone_profile_id"] = profile_id
        try:
            clip = studio.synthesize_segment(text, params)
            dur = _save_wav(out_path, clip.samples)
            record_rtf(pipe, clip.rtf)
            items.append(
                {
                    "id": item_id,
                    "wav": _rel(out_path),
                    "lang": lang,
                    "text": text,
                    "speaker": speaker,
                    "kind": "base" if pipe.endswith("_base") else "synth",
                    "pipeline": pipe,
                    "duration_s": round(dur, 3),
                    "rtf": round(float(clip.rtf), 4),
                }
            )
            return True
        except Exception as exc:
            errors.append({"id": item_id, "pipeline": pipe, "speaker": speaker, "error": f"{type(exc).__name__}: {exc}"})
            return False

    def try_render_s13(
        item_id: str,
        speaker: str,
        lang: str,
        text: str,
        pipe: str,
        out_path: Path,
        target_profile: VoiceCloneProfile | None = None,
        capture_seams: bool = False,
    ) -> tuple[bool, list[float]]:
        seed = _seed_for(f"{pipe}:{speaker}:{item_id}:{text}")
        sw_times: list[float] = []
        try:
            t0 = time.perf_counter()
            if capture_seams:
                with _capture_s13_switches() as captured:
                    wav, _, _ = synthesize_multilingual_native(text, target_profile=target_profile, seed=seed)
                    sw_times = list(captured)
            else:
                wav, _, _ = synthesize_multilingual_native(text, target_profile=target_profile, seed=seed)
            elapsed = time.perf_counter() - t0
            dur = _save_wav(out_path, wav)
            rtf = elapsed / max(1e-6, dur)
            record_rtf(pipe, rtf)
            items.append(
                {
                    "id": item_id,
                    "wav": _rel(out_path),
                    "lang": lang,
                    "text": text,
                    "speaker": speaker,
                    "kind": "base" if pipe == "s13_native" else "synth",
                    "pipeline": pipe,
                    "duration_s": round(dur, 3),
                    "rtf": round(float(rtf), 4),
                }
            )
            return True, sw_times
        except Exception as exc:
            errors.append({"id": item_id, "pipeline": pipe, "speaker": speaker, "error": f"{type(exc).__name__}: {exc}"})
            return False, []

    def try_render_c0(
        item_id: str,
        speaker: str,
        lang: str,
        text: str,
        real_wav_rel: str,
        out_path: Path,
    ) -> bool:
        seed = _seed_for(f"c0:{speaker}:{item_id}")
        try:
            real_24k, _ = load_wav_file_to_24k_mono(REPO_ROOT / real_wav_rel)
            t0 = time.perf_counter()
            wav_c0 = render_c0(real_24k, seed=seed)
            elapsed = time.perf_counter() - t0
            dur = _save_wav(out_path, wav_c0)
            rtf = elapsed / max(1e-6, dur)
            record_rtf("c0", rtf)
            items.append(
                {
                    "id": item_id,
                    "wav": _rel(out_path),
                    "lang": lang,
                    "text": text,
                    "speaker": speaker,
                    "kind": "c0",
                    "pipeline": "c0",
                    "duration_s": round(dur, 3),
                    "rtf": round(float(rtf), 4),
                }
            )
            return True
        except Exception as exc:
            errors.append({"id": item_id, "pipeline": "c0", "speaker": speaker, "error": f"{type(exc).__name__}: {exc}"})
            return False

    # Base uncloned references cache by (lang, text_id) so we don't duplicate identical uncloned renders
    # Wait: manifest groups by (pipeline, speaker, lang, kind), so emit per-(speaker, lang) items pointing to shared uncloned wavs!
    base_wav_cache: dict[tuple[str, str], tuple[Path, float, float]] = {}

    def emit_base_item(
        pipe: str,
        speaker: str,
        lang: str,
        text_id: str,
        text: str,
    ) -> None:
        key = (pipe, f"{lang}:{text_id}:{text}")
        if key not in base_wav_cache:
            out_path = wav_root / pipe / f"{lang}_{text_id}.wav"
            seed = _seed_for(f"{pipe}:shared:{lang}:{text_id}:{text}")
            try:
                t0 = time.perf_counter()
                if pipe == "webui_base":
                    clip = studio.synthesize_segment(text, {"seed": seed})
                    dur = _save_wav(out_path, clip.samples)
                    rtf = float(clip.rtf)
                else:
                    wav, _, _ = synthesize_multilingual_native(text, target_profile=None, seed=seed)
                    elapsed = time.perf_counter() - t0
                    dur = _save_wav(out_path, wav)
                    rtf = elapsed / max(1e-6, dur)
                record_rtf(pipe, rtf)
                base_wav_cache[key] = (out_path, dur, rtf)
            except Exception as exc:
                errors.append({"id": text_id, "pipeline": pipe, "speaker": speaker, "error": f"{type(exc).__name__}: {exc}"})
                return
        out_path, dur, rtf = base_wav_cache[key]
        items.append(
            {
                "id": f"{speaker}_{pipe}_{text_id}",
                "wav": _rel(out_path),
                "lang": lang,
                "text": text,
                "speaker": speaker,
                "kind": "base",
                "pipeline": pipe,
                "duration_s": round(dur, 3),
                "rtf": round(rtf, 4),
            }
        )

    def _cap(seq: list[Any]) -> list[Any]:
        return seq[:limit_per_group] if limit_per_group > 0 else seq

    # --- 1. Clone targets ---
    for t_key, target in eval_doc["targets"].items():
        spk = str(t_key)
        print(f"[p0] Processing target: {spk}")

        if spk.startswith("ascend_"):
            enroll_clips = target["enroll_zh"]
            references[spk] = [c["wav"] for c in enroll_clips]
            prof = extract_clone_profile_from_wavs(
                [REPO_ROOT / c["wav"] for c in enroll_clips],
                name=spk,
                profile_id=f"p0_{spk}",
            )
            _register_profile(studio, prof)

            # Held-out real + C0
            for lang, r_key in (("zh", "heldout_real_zh"), ("en", "heldout_real_en")):
                for c in _cap(target[r_key]):
                    items.append(
                        {
                            "id": f"{spk}_real_{lang}_{c['id']}",
                            "wav": c["wav"],
                            "lang": lang,
                            "text": c["text"],
                            "speaker": spk,
                            "kind": "real",
                            "pipeline": "real",
                            "duration_s": c["duration_s"],
                        }
                    )
                    try_render_c0(
                        f"{spk}_c0_{lang}_{c['id']}",
                        spk,
                        lang,
                        c["text"],
                        c["wav"],
                        wav_root / "c0" / spk / f"{lang}_{c['id']}.wav",
                    )

            # Synth texts
            for lang, t_list_key in (("zh", "synth_texts_zh"), ("en", "synth_texts_en")):
                for row in _cap(target[t_list_key]):
                    tid, txt = row["id"], row["text"]
                    try_render_webui(
                        f"{spk}_webui_{lang}_{tid}",
                        spk,
                        lang,
                        txt,
                        "webui",
                        wav_root / "webui" / spk / f"{lang}_{tid}.wav",
                        profile_id=prof.profile_id,
                    )
                    try_render_s13(
                        f"{spk}_s13_clone_{lang}_{tid}",
                        spk,
                        lang,
                        txt,
                        "s13_clone",
                        wav_root / "s13_clone" / spk / f"{lang}_{tid}.wav",
                        target_profile=prof,
                    )
                    emit_base_item("webui_base", spk, lang, tid, txt)
                    emit_base_item("s13_native", spk, lang, tid, txt)

        elif spk in ("bdl", "rms"):
            enroll_clips = target["enroll_en"]
            references[spk] = [c["wav"] for c in enroll_clips]
            prof = extract_clone_profile_from_wavs(
                [REPO_ROOT / c["wav"] for c in enroll_clips],
                name=spk,
                profile_id=f"p0_{spk}",
            )
            _register_profile(studio, prof)

            for c in _cap(target["heldout_real_en"]):
                items.append(
                    {
                        "id": f"{spk}_real_en_{c['id']}",
                        "wav": c["wav"],
                        "lang": "en",
                        "text": c["text"],
                        "speaker": spk,
                        "kind": "real",
                        "pipeline": "real",
                        "duration_s": c["duration_s"],
                    }
                )
                try_render_c0(
                    f"{spk}_c0_en_{c['id']}",
                    spk,
                    "en",
                    c["text"],
                    c["wav"],
                    wav_root / "c0" / spk / f"en_{c['id']}.wav",
                )

            for lang, t_list_key in (("en", "synth_texts_en"), ("zh", "synth_texts_zh")):
                for row in _cap(target[t_list_key]):
                    tid, txt = row["id"], row["text"]
                    try_render_webui(
                        f"{spk}_webui_{lang}_{tid}",
                        spk,
                        lang,
                        txt,
                        "webui",
                        wav_root / "webui" / spk / f"{lang}_{tid}.wav",
                        profile_id=prof.profile_id,
                    )
                    try_render_s13(
                        f"{spk}_s13_clone_{lang}_{tid}",
                        spk,
                        lang,
                        txt,
                        "s13_clone",
                        wav_root / "s13_clone" / spk / f"{lang}_{tid}.wav",
                        target_profile=prof,
                    )
                    emit_base_item("webui_base", spk, lang, tid, txt)
                    emit_base_item("s13_native", spk, lang, tid, txt)

        elif spk == "sparkle":
            refs_zh = target["refs_zh"]
            references[spk] = [c["wav"] for c in refs_zh]
            # Leave-one-out real + c0 (self-exclusion handled in judge_cli via references)
            for c in _cap(refs_zh):
                items.append(
                    {
                        "id": f"{spk}_real_zh_{c['id']}",
                        "wav": c["wav"],
                        "lang": "zh",
                        "text": "",
                        "speaker": spk,
                        "kind": "real",
                        "pipeline": "real",
                        "duration_s": c["duration_s"],
                    }
                )
                try_render_c0(
                    f"{spk}_c0_zh_{c['id']}",
                    spk,
                    "zh",
                    "",
                    c["wav"],
                    wav_root / "c0" / spk / f"zh_{c['id']}.wav",
                )

            # Enroll full 6 clips for cross-lingual synthesis on fixed zh/en texts
            prof = extract_clone_profile_from_wavs(
                [REPO_ROOT / c["wav"] for c in refs_zh],
                name=spk,
                profile_id="p0_sparkle",
            )
            _register_profile(studio, prof)
            for lang, t_list_key in (("zh", "synth_texts_zh"), ("en", "synth_texts_en")):
                for row in _cap(target[t_list_key]):
                    tid, txt = row["id"], row["text"]
                    try_render_webui(
                        f"{spk}_webui_{lang}_{tid}",
                        spk,
                        lang,
                        txt,
                        "webui",
                        wav_root / "webui" / spk / f"{lang}_{tid}.wav",
                        profile_id=prof.profile_id,
                    )
                    try_render_s13(
                        f"{spk}_s13_clone_{lang}_{tid}",
                        spk,
                        lang,
                        txt,
                        "s13_clone",
                        wav_root / "s13_clone" / spk / f"{lang}_{tid}.wav",
                        target_profile=prof,
                    )
                    emit_base_item("webui_base", spk, lang, tid, txt)
                    emit_base_item("s13_native", spk, lang, tid, txt)

    # --- 2. SF Seam ---
    print("[p0] Processing sf_seam...")
    sf_sec = eval_doc["sf_seam"]
    sf_spk = "sf"
    references[sf_spk] = [c["wav"] for c in sf_sec["real_refs"]]
    for c in _cap(sf_sec["real_refs"]):
        items.append(
            {
                "id": f"sf_real_{c['id']}",
                "wav": c["wav"],
                "lang": "mixed",
                "text": c["text"],
                "speaker": sf_spk,
                "kind": "real",
                "pipeline": "real",
                "duration_s": c["duration_s"],
            }
        )
        try_render_c0(
            f"sf_c0_{c['id']}",
            sf_spk,
            "mixed",
            c["text"],
            c["wav"],
            wav_root / "c0" / sf_spk / f"{c['id']}.wav",
        )

    seam_rows_s13: list[dict[str, Any]] = []
    all_lvl: list[float] = []
    all_f0: list[float] = []
    all_mcd: list[float] = []
    for row in _cap(sf_sec["texts"]):
        tid, txt = row["id"], row["text"]
        s13_path = wav_root / "s13_native" / sf_spk / f"{tid}.wav"
        ok, sw_times = try_render_s13(
            f"sf_s13_native_{tid}",
            sf_spk,
            "mixed",
            txt,
            "s13_native",
            s13_path,
            target_profile=None,
            capture_seams=True,
        )
        if ok:
            wav_arr, _ = load_wav_file_to_24k_mono(s13_path)
            sm = seam_metrics(wav_arr, SR, sw_times)
            seam_rows_s13.append({"id": tid, "text": txt, **sm})
            all_lvl.extend(sm["level_jumps_db"])
            all_f0.extend(sm["f0_jumps_st"])
            all_mcd.extend(sm["mcd_jumps_db"])

        webui_path = wav_root / "webui_base" / sf_spk / f"{tid}.wav"
        try_render_webui(
            f"sf_webui_base_{tid}",
            sf_spk,
            "mixed",
            txt,
            "webui_base",
            webui_path,
            profile_id=None,
        )

    def _p90(vals: list[float]) -> float | None:
        fin = [float(v) for v in vals if np.isfinite(v)]
        return round(float(np.percentile(fin, 90.0)), 4) if fin else None

    seams_doc = {
        "schema": 1,
        "s13_native": {
            "n_utterances": len(seam_rows_s13),
            "n_switches": sum(r["n_switches"] for r in seam_rows_s13),
            "seam_level_db_p90": _p90(all_lvl),
            "seam_f0_st_p90": _p90(all_f0),
            "seam_mcd_p90": _p90(all_mcd),
            "utterances": seam_rows_s13,
        },
        "webui_base": {
            "skipped": True,
            "reason": "LarynxStudioEngine ClipRecord does not expose per-run language-switch timestamps.",
        },
    }
    (out_dir / "seams.json").write_text(json.dumps(seams_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    manifest_doc = {
        "schema": 1,
        "base_pipeline_map": {
            "webui": "webui_base",
            "s13_clone": "s13_native",
        },
        "references": references,
        "items": items,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    rtf_summary = {
        k: {
            "n": len(v),
            "median": round(float(np.median(v)), 4),
            "mean": round(float(np.mean(v)), 4),
        }
        for k, v in sorted(rtf_records.items())
    }
    summary_doc = {
        "schema": 1,
        "eval_set": _rel(eval_set_path),
        "n_items": len(items),
        "n_errors": len(errors),
        "errors": errors,
        "rtf": rtf_summary,
        "seams_s13_native": {
            k: v for k, v in seams_doc["s13_native"].items() if k != "utterances"
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[p0] Done: {len(items)} items, {len(errors)} errors -> {out_dir}")
    return summary_doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run P0 baseline synthesis and seam probe")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit per target/group for smoke runs")
    args = parser.parse_args(argv)
    run_p0(limit_per_group=int(args.limit))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
