#!/usr/bin/env python3
"""Build final M10-M13 blind audition HTML showdown across 6 systems.

Compares `Real Human`, `F5-TTS`, `Piper`, `PyBot M9`, `PyBot M12` (default HQ),
and `PyBot M13` (opt-in `deep_habit=True`) across `paired_timbre` and `xling_120`
with -20.0 dBFS RMS normalization (24 kHz mono PCM_16), randomized zero-spoiler
blind labels, outputs `docs/voice-cue-22-m13-showdown.html`, and stores the key
in `exp_20_pybot_larynx/samples/m13_locked/blind_key_showdown.json`.
"""
from __future__ import annotations

import argparse
import base64
from fractions import Fraction
import html
import io
import json
from pathlib import Path
import random
from typing import Any
import zipfile

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
XLING_EVAL_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "xling_v1.json"
PT_SPLIT_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "paired_timbre" / "data" / "split.json"
PT_ENROLL_WAVS = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "paired_timbre" / "data" / "wav"
HUMAN_PT_WAVS = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "paired_timbre" / "test" / "wavs" / "recorded"
ASCEND_XLING_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "crossling_data" / "ascend" / "xling"

M9_XLING_WAVS = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m8_scaling_locked" / "p3" / "wavs" / "xling"
M9_PT_WAVS = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m8_scaling_locked" / "paired_timbre" / "wavs" / "m8_hq"
M12_XLING_WAVS = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m12_locked" / "p3" / "wavs" / "xling"
M12_PT_WAVS = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m12_locked" / "paired_timbre" / "wavs" / "m12_hq"
M13_XLING_WAVS = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m13_locked" / "p3" / "wavs" / "xling"
M13_PT_WAVS = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m13_locked" / "paired_timbre" / "wavs" / "m13_hq"

DEFAULT_EXT_DIR = Path(r"D:\ZaWu\PyBotTTS\.cache\cloud_out\m10_ext_out\extracted\m10_ext_out")
DEFAULT_OUT_HTML = REPO_ROOT / "docs" / "voice-cue-22-m13-showdown.html"
DEFAULT_BLIND_KEY = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m13_locked" / "blind_key_showdown.json"
TARGET_SR = 24000
TARGET_RMS_DBFS = -20.0


def _audio_to_data_uri(wav_path: Path) -> tuple[str, float]:
    wav, sr = sf.read(str(wav_path), dtype="float64", always_2d=False)
    arr = np.asarray(wav, dtype=np.float64)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1)
    if int(sr) != TARGET_SR and arr.size > 0:
        frac = Fraction(TARGET_SR, int(sr)).limit_denominator(256)
        arr = resample_poly(arr, frac.numerator, frac.denominator)
    rms = float(np.sqrt(np.mean(arr ** 2))) if arr.size else 0.0
    if rms > 1e-6:
        arr = arr * ((10.0 ** (TARGET_RMS_DBFS / 20.0)) / rms)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 0.96:
        arr = arr * (0.96 / peak)
    buf = io.BytesIO()
    sf.write(buf, np.asarray(arr, dtype=np.float32), TARGET_SR, format="WAV", subtype="PCM_16")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:audio/wav;base64,{b64}", float(arr.size) / float(TARGET_SR)


def _concat_refs_to_data_uri(paths: list[Path]) -> str:
    chunks: list[np.ndarray] = []
    gap = np.zeros(int(0.25 * TARGET_SR), dtype=np.float64)
    for p in paths[:2]:
        wav, sr = sf.read(str(p), dtype="float64", always_2d=False)
        arr = np.asarray(wav, dtype="float64")
        if arr.ndim == 2:
            arr = np.mean(arr, axis=1)
        if int(sr) != TARGET_SR and arr.size > 0:
            frac = Fraction(TARGET_SR, int(sr)).limit_denominator(256)
            arr = resample_poly(arr, frac.numerator, frac.denominator)
        if chunks:
            chunks.append(gap)
        chunks.append(arr)
    joined = np.concatenate(chunks) if chunks else np.zeros(int(0.25 * TARGET_SR), dtype=np.float64)
    rms = float(np.sqrt(np.mean(joined ** 2))) if joined.size else 0.0
    if rms > 1e-6:
        joined = joined * ((10.0 ** (TARGET_RMS_DBFS / 20.0)) / rms)
    peak = float(np.max(np.abs(joined))) if joined.size else 0.0
    if peak > 0.96:
        joined = joined * (0.96 / peak)
    buf = io.BytesIO()
    sf.write(buf, np.asarray(joined, dtype=np.float32), TARGET_SR, format="WAV", subtype="PCM_16")
    return f"data:audio/wav;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def _load_ext_lookup(ext_dir: Path | None) -> tuple[dict[tuple[str, str, str], Path], list[str]]:
    if ext_dir is None or not ext_dir.exists():
        return {}, []
    manifest_p = ext_dir / "ext_manifest.json"
    if ext_dir.is_file() and ext_dir.suffix.lower() == ".zip":
        with zipfile.ZipFile(ext_dir, "r") as zf:
            tmp_root = ext_dir.parent / f"_{ext_dir.stem}_unpacked"
            tmp_root.mkdir(parents=True, exist_ok=True)
            zf.extractall(tmp_root)
            hits = list(tmp_root.rglob("ext_manifest.json"))
            if not hits:
                return {}, []
            ext_dir = hits[0].parent
            manifest_p = hits[0]
    if not manifest_p.is_file():
        return {}, []

    doc = json.loads(manifest_p.read_text(encoding="utf-8"))
    lookup: dict[tuple[str, str, str], Path] = {}
    systems: set[str] = set()
    for row in doc.get("items", []):
        raw_wav = str(row["wav"])
        p = Path(raw_wav)
        if not p.is_file():
            norm = raw_wav.replace("\\", "/")
            if "/m10_ext_out/" in norm:
                p = ext_dir / norm.split("/m10_ext_out/", 1)[1]
            else:
                p = ext_dir / norm.lstrip("/")
        if p.is_file():
            sys_name = str(row["system"])
            systems.add(sys_name)
            lookup[(sys_name, str(row["subset"]), str(row["id"]))] = p
            if row.get("uid"):
                lookup[(sys_name, "paired_timbre", f"pt_{row['speaker']}_{row['uid']}")] = p
    return lookup, sorted(systems)


def _curate_showdown_groups() -> list[dict[str, Any]]:
    xling = json.loads(XLING_EVAL_JSON.read_text(encoding="utf-8"))
    pt_split = json.loads(PT_SPLIT_JSON.read_text(encoding="utf-8"))

    def _xling_text(spk: str, lang_key: str, tid: str) -> str:
        for row in xling["targets"][spk][lang_key]:
            if str(row["id"]) == tid:
                return str(row["text"])
        return ""

    def _xling_refs(spk: str) -> list[Path]:
        t = xling["targets"][spk]
        key = "enroll_zh" if "enroll_zh" in t else ("enroll_en" if "enroll_en" in t else "refs_zh")
        return [REPO_ROOT / str(r["wav"]) for r in t[key][:2]]

    return [
        {
            "id": "pt_bdl_a0044",
            "category": "Paired Timbre (EN)",
            "speaker": "bdl",
            "text": str(pt_split["texts"]["a0044"]),
            "refs": [PT_ENROLL_WAVS / "bdl" / f"{u}.wav" for u in pt_split["ids"]["test_enroll"][:2]],
            "real_human": HUMAN_PT_WAVS / "bdl" / "a0044.wav",
            "pybot_m9": M9_PT_WAVS / "bdl" / "a0044.wav",
            "pybot_m12": M12_PT_WAVS / "bdl" / "a0044.wav",
            "pybot_m13": M13_PT_WAVS / "bdl" / "a0044.wav",
            "ext_subset": "paired_timbre",
            "ext_id": "pt_bdl_a0044",
        },
        {
            "id": "pt_rms_a0065",
            "category": "Paired Timbre (EN)",
            "speaker": "rms",
            "text": str(pt_split["texts"]["a0065"]),
            "refs": [PT_ENROLL_WAVS / "rms" / f"{u}.wav" for u in pt_split["ids"]["test_enroll"][:2]],
            "real_human": HUMAN_PT_WAVS / "rms" / "a0065.wav",
            "pybot_m9": M9_PT_WAVS / "rms" / "a0065.wav",
            "pybot_m12": M12_PT_WAVS / "rms" / "a0065.wav",
            "pybot_m13": M13_PT_WAVS / "rms" / "a0065.wav",
            "ext_subset": "paired_timbre",
            "ext_id": "pt_rms_a0065",
        },
        {
            "id": "xling_ascend2_en",
            "category": "Cross-Lingual (ZH speaker -> EN)",
            "speaker": "ascend_2",
            "text": _xling_text("ascend_2", "synth_texts_en", "train_02204"),
            "refs": _xling_refs("ascend_2"),
            "real_human": ASCEND_XLING_DIR / "spk_2" / "ascend_spk2_en_train_02204.wav",
            "pybot_m9": M9_XLING_WAVS / "ascend_2" / "en_train_02204.wav",
            "pybot_m12": M12_XLING_WAVS / "ascend_2" / "en_train_02204.wav",
            "pybot_m13": M13_XLING_WAVS / "ascend_2" / "en_train_02204.wav",
            "ext_subset": "xling_120",
            "ext_id": "ascend_2_en_train_02204",
        },
        {
            "id": "xling_bdl_zh",
            "category": "Cross-Lingual (EN speaker -> ZH)",
            "speaker": "bdl",
            "text": _xling_text("bdl", "synth_texts_zh", "fixed_zh_00"),
            "refs": _xling_refs("bdl"),
            "pybot_m9": M9_XLING_WAVS / "bdl" / "zh_fixed_zh_00.wav",
            "pybot_m12": M12_XLING_WAVS / "bdl" / "zh_fixed_zh_00.wav",
            "pybot_m13": M13_XLING_WAVS / "bdl" / "zh_fixed_zh_00.wav",
            "ext_subset": "xling_120",
            "ext_id": "bdl_zh_fixed_zh_00",
        },
        {
            "id": "xling_ascend17_en",
            "category": "Cross-Lingual (ZH speaker -> EN)",
            "speaker": "ascend_17",
            "text": _xling_text("ascend_17", "synth_texts_en", "test_00002"),
            "refs": _xling_refs("ascend_17"),
            "real_human": ASCEND_XLING_DIR / "spk_17" / "ascend_spk17_en_test_00002.wav",
            "pybot_m9": M9_XLING_WAVS / "ascend_17" / "en_test_00002.wav",
            "pybot_m12": M12_XLING_WAVS / "ascend_17" / "en_test_00002.wav",
            "pybot_m13": M13_XLING_WAVS / "ascend_17" / "en_test_00002.wav",
            "ext_subset": "xling_120",
            "ext_id": "ascend_17_en_test_00002",
        },
        {
            "id": "xling_sparkle_zh",
            "category": "Native ZH (Target speaker -> ZH)",
            "speaker": "sparkle",
            "text": _xling_text("sparkle", "synth_texts_zh", "fixed_zh_01"),
            "refs": _xling_refs("sparkle"),
            "pybot_m9": M9_XLING_WAVS / "sparkle" / "zh_fixed_zh_01.wav",
            "pybot_m12": M12_XLING_WAVS / "sparkle" / "zh_fixed_zh_01.wav",
            "pybot_m13": M13_XLING_WAVS / "sparkle" / "zh_fixed_zh_01.wav",
            "ext_subset": "xling_120",
            "ext_id": "sparkle_zh_fixed_zh_01",
        },
        {
            "id": "xling_rms_zh",
            "category": "Cross-Lingual (EN speaker -> ZH)",
            "speaker": "rms",
            "text": _xling_text("rms", "synth_texts_zh", "fixed_zh_02"),
            "refs": _xling_refs("rms"),
            "pybot_m9": M9_XLING_WAVS / "rms" / "zh_fixed_zh_02.wav",
            "pybot_m12": M12_XLING_WAVS / "rms" / "zh_fixed_zh_02.wav",
            "pybot_m13": M13_XLING_WAVS / "rms" / "zh_fixed_zh_02.wav",
            "ext_subset": "xling_120",
            "ext_id": "rms_zh_fixed_zh_02",
        },
        {
            "id": "xling_sparkle_en",
            "category": "Cross-Lingual (ZH speaker -> EN)",
            "speaker": "sparkle",
            "text": _xling_text("sparkle", "synth_texts_en", "fixed_en_00"),
            "refs": _xling_refs("sparkle"),
            "pybot_m9": M9_XLING_WAVS / "sparkle" / "en_fixed_en_00.wav",
            "pybot_m12": M12_XLING_WAVS / "sparkle" / "en_fixed_en_00.wav",
            "pybot_m13": M13_XLING_WAVS / "sparkle" / "en_fixed_en_00.wav",
            "ext_subset": "xling_120",
            "ext_id": "sparkle_en_fixed_en_00",
        },
    ]


def build_showdown_html(
    *,
    ext_dir: Path | None,
    out_html: Path,
    blind_key_path: Path,
    seed: int = 20261205,
) -> dict[str, Any]:
    rng = random.Random(seed)
    ext_lookup, ext_systems = _load_ext_lookup(ext_dir)
    groups = _curate_showdown_groups()

    blind_records: list[dict[str, Any]] = []
    cards_html: list[str] = []

    for idx, grp in enumerate(groups, start=1):
        candidates: list[tuple[str, Path]] = []
        for sys_key in ("real_human", "pybot_m9", "pybot_m12", "pybot_m13"):
            p = grp.get(sys_key)
            if isinstance(p, Path) and p.is_file():
                candidates.append((sys_key, p))
        for ext_sys in ext_systems:
            ep = ext_lookup.get((ext_sys, grp["ext_subset"], grp["ext_id"]))
            if ep is not None and ep.is_file():
                candidates.append((f"ext_{ext_sys}", ep))

        if not candidates:
            continue
        rng.shuffle(candidates)

        ref_paths = [p for p in grp["refs"] if p.is_file()]
        ref_uri = _concat_refs_to_data_uri(ref_paths) if ref_paths else ""

        slot_map: dict[str, dict[str, Any]] = {}
        players_html: list[str] = []
        for s_idx, (sys_id, wav_path) in enumerate(candidates):
            slot_label = f"Voice {chr(ord('A') + s_idx)}"
            uri, dur_s = _audio_to_data_uri(wav_path)
            slot_map[slot_label] = {"system": sys_id, "wav": str(wav_path), "duration_s": round(dur_s, 3)}
            players_html.append(
                f"""
                <div class="slot">
                  <div class="slot-head"><span>{slot_label}</span><span class="dur">{dur_s:.2f}s</span></div>
                  <audio controls preload="none" src="{uri}"></audio>
                  <label class="pick"><input type="radio" name="group_{idx}" value="{slot_label}"> Prefer {slot_label}</label>
                </div>"""
            )

        blind_records.append({
            "group": idx,
            "id": grp["id"],
            "category": grp["category"],
            "speaker": grp["speaker"],
            "text": grp["text"],
            "slots": slot_map,
        })

        ref_block = (
            f'<div class="ref-box"><div class="ref-label">Target Speaker Reference</div>'
            f'<audio controls preload="none" src="{ref_uri}"></audio></div>'
            if ref_uri
            else ""
        )
        cards_html.append(
            f"""
            <section class="card" data-group="{idx}">
              <div class="card-meta">Item {idx} &middot; {html.escape(grp['category'])} &middot; Target: {html.escape(grp['speaker'])}</div>
              <div class="prompt">{html.escape(grp['text'])}</div>
              {ref_block}
              <div class="slots">{''.join(players_html)}</div>
            </section>"""
        )

    page_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Blind Listening Showdown — Multi-System Audition</title>
<style>
  :root {{ --bg:#0f1419; --card:#182028; --ink:#e6edf3; --muted:#9fb0c2; --accent:#58a6ff; --line:#2b3642; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--ink); line-height:1.45; }}
  header {{ max-width:1040px; margin:28px auto 12px; padding:0 18px; }}
  h1 {{ font-size:1.35rem; margin:0 0 6px; }}
  .sub {{ color:var(--muted); font-size:0.92rem; }}
  main {{ max-width:1040px; margin:0 auto 48px; padding:0 18px; display:flex; flex-direction:column; gap:16px; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px; }}
  .card-meta {{ color:var(--muted); font-size:0.82rem; margin-bottom:6px; }}
  .prompt {{ font-size:1.03rem; font-weight:600; margin-bottom:12px; }}
  .ref-box {{ background:#11171d; border:1px solid var(--line); border-radius:8px; padding:10px 12px; margin-bottom:12px; }}
  .ref-label {{ font-size:0.8rem; color:var(--accent); margin-bottom:6px; font-weight:600; }}
  .slots {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:10px; }}
  .slot {{ background:#12181f; border:1px solid var(--line); border-radius:8px; padding:10px; }}
  .slot-head {{ display:flex; justify-content:space-between; font-size:0.86rem; font-weight:600; margin-bottom:6px; }}
  .dur {{ color:var(--muted); font-weight:400; }}
  audio {{ width:100%; height:34px; }}
  .pick {{ display:flex; align-items:center; gap:6px; margin-top:8px; font-size:0.85rem; color:var(--muted); cursor:pointer; }}
  .export-bar {{ max-width:1040px; margin:0 auto 40px; padding:0 18px; display:flex; gap:12px; align-items:center; }}
  button {{ background:var(--accent); color:#071018; border:none; border-radius:8px; padding:10px 16px; font-weight:700; cursor:pointer; }}
  pre {{ background:#11171d; border:1px solid var(--line); border-radius:8px; padding:10px; max-width:1040px; margin:0 auto 36px; overflow:auto; display:none; }}
</style>
</head>
<body>
<header>
  <h1>Blind Multi-System Audition Showdown</h1>
  <div class="sub">All clips loudness-normalized to -20 dBFS (24 kHz mono PCM_16). Candidate order is freshly randomized per item with zero system identifiers.</div>
</header>
<main>
{''.join(cards_html)}
</main>
<div class="export-bar">
  <button type="button" onclick="exportVotes()">Export Blind Choices JSON</button>
  <span class="sub" id="vote-count">0 choices selected</span>
</div>
<pre id="vote-json"></pre>
<script>
document.addEventListener('change', () => {{
  const picked = document.querySelectorAll('input[type=radio]:checked').length;
  document.getElementById('vote-count').textContent = picked + ' choices selected';
}});
function exportVotes() {{
  const out = [];
  document.querySelectorAll('.card').forEach(card => {{
    const g = card.getAttribute('data-group');
    const sel = card.querySelector('input[type=radio]:checked');
    out.push({{ group: Number(g), choice: sel ? sel.value : null }});
  }});
  const pre = document.getElementById('vote-json');
  pre.style.display = 'block';
  pre.textContent = JSON.stringify(out, null, 2);
}}
</script>
</body>
</html>
"""

    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page_html, encoding="utf-8")

    blind_doc = {
        "schema": "pybot_m13_showdown_blind_key_v1",
        "seed": seed,
        "ext_dir": str(ext_dir) if ext_dir else None,
        "ext_systems": ext_systems,
        "groups": blind_records,
    }
    blind_key_path.parent.mkdir(parents=True, exist_ok=True)
    blind_key_path.write_text(json.dumps(blind_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return blind_doc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ext-dir", type=Path, default=DEFAULT_EXT_DIR, help="Pulled m10_ext_out directory or .zip")
    parser.add_argument("--out-html", type=Path, default=DEFAULT_OUT_HTML, help="Output blind HTML path")
    parser.add_argument("--blind-key", type=Path, default=DEFAULT_BLIND_KEY, help="Output blind key JSON path")
    parser.add_argument("--seed", type=int, default=20261205, help="Shuffle seed")
    args = parser.parse_args()

    doc = build_showdown_html(
        ext_dir=args.ext_dir if args.ext_dir.exists() else None,
        out_html=args.out_html,
        blind_key_path=args.blind_key,
        seed=args.seed,
    )
    print(f"[build_voice_cue_22_showdown] Wrote {len(doc['groups'])} blind groups -> {args.out_html} (key: {args.blind_key})")


if __name__ == "__main__":
    main()
