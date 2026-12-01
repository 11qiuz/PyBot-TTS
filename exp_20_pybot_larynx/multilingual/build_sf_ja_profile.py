#!/usr/bin/env python3
"""Build `sf_s13_ja_profile.json` from 40 Stage 14 SF JA utterances & run 10-utt dev sanity check."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import SR  # noqa: E402
from exp_20_pybot_larynx.clone import extract_clone_profile  # noqa: E402
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import (  # noqa: E402
    SF_NATIVE_JA_KB_PATH,
    get_sf_native_multilingual_kb,
)
from exp_20_pybot_larynx.multilingual.renderer import synthesize_multilingual_native  # noqa: E402
from exp_v5_eval.metrics import check_wav_sanity  # noqa: E402

CACHE_ROOT = Path(r"D:\ZaWu\PyBotTTS\.cache\ja_corpora")
OUT_PROFILE = Path(__file__).resolve().parent / "sf_s13_ja_profile.json"


def _load_dev_texts(start_idx: int = 4801, end_idx: int = 4840) -> list[tuple[str, str]]:
    target_ids = {f"BASIC5000_{i:04d}" for i in range(start_idx, end_idx + 1)}
    found: dict[str, str] = {}
    for p in sorted((CACHE_ROOT / "jsut_parquet").glob("*.parquet")):
        tbl = pq.read_table(p, columns=["audio", "transcription"])
        for audio, text in zip(tbl["audio"].to_pylist(), tbl["transcription"].to_pylist()):
            ap = str((audio or {}).get("path") or "")
            m = re.search(r"(BASIC5000_\d{4})", ap)
            if m and m.group(1) in target_ids:
                found[m.group(1)] = str(text).strip()
    return [(k, found[k]) for k in sorted(found.keys())]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    items = _load_dev_texts(4801, 4840)
    if len(items) != 40:
        raise AssertionError(f"Expected 40 dev items (4801..4840), got {len(items)}")

    kb = get_sf_native_multilingual_kb(SF_NATIVE_JA_KB_PATH)
    assert kb is not None
    wavs: list[np.ndarray] = []
    dev10_fallbacks: list[float] = []
    dev10_ok = 0

    for idx, (uid, txt) in enumerate(items):
        y, _ctrl, meta = synthesize_multilingual_native(
            f"[ja]{txt}[/ja]",
            knowledge=kb,
            seed=2026 + idx,
        )
        wavs.append(np.asarray(y, dtype=np.float64))
        if idx < 10:
            sane = check_wav_sanity(y, SR, expected_sr=SR)
            dp_rates = [float(d["ja_fallback_rate"]) for d in meta.get("dp_stats", []) if "ja_fallback_rate" in d]
            fb = float(np.mean(dp_rates)) if dp_rates else 0.0
            dev10_fallbacks.append(fb)
            if sane["ok"]:
                dev10_ok += 1
            print(
                f"[dev10] {uid}: ok={sane['ok']}, ja_fallback_rate={fb:.4f}, "
                f"dur={len(y)/SR:.2f}s, rms_dbfs={sane.get('rms_dbfs', 0.0):.1f}",
                flush=True,
            )

    mean_fb = float(np.mean(dev10_fallbacks))
    max_fb = float(np.max(dev10_fallbacks))
    print(f"[dev10 summary] ok={dev10_ok}/10, mean_ja_fallback_rate={mean_fb:.4f}, max={max_fb:.4f}", flush=True)
    if dev10_ok != 10:
        raise AssertionError(f"Dev sanity failed: {dev10_ok}/10")
    if mean_fb >= 0.05:
        raise AssertionError(f"ja_fallback_rate too high: {mean_fb:.4f} >= 0.05")

    prof = extract_clone_profile(wavs, name="SF_S13_JA_SOURCE", profile_id="sf_s13_ja")
    OUT_PROFILE.write_text(prof.to_json(), encoding="utf-8")
    print(
        f"[profile] Saved {OUT_PROFILE} (F0={prof.f0_median_hz:.2f} Hz, voiced={prof.total_voiced_s:.1f}s across {len(wavs)} utts)",
        flush=True,
    )


if __name__ == "__main__":
    main()
