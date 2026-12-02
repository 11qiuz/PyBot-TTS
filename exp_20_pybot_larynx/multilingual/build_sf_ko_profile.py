#!/usr/bin/env python3
"""Build full-schema `sf_s13_ko_profile.json` + `sf_s13_ko_pool.npz` from 24 KSS train texts."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from numpy.fft import rfftfreq
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import EXP_DIR, N_FFT, SR  # noqa: E402
from exp_20_pybot_larynx.clone.profile import (  # noqa: E402
    _populate_source_trueharm_fields,
    extract_clone_profile,
    normalize_env_shared_band,
    save_voiced_pool,
)
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import (  # noqa: E402
    SF_NATIVE_KO_KB_PATH,
    get_sf_native_multilingual_kb,
)
from exp_20_pybot_larynx.multilingual.renderer import synthesize_multilingual_native  # noqa: E402
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm  # noqa: E402
from exp_v5_eval.metrics import check_wav_sanity  # noqa: E402

CACHE_ROOT = Path(r"D:\ZaWu\PyBotTTS\.cache\ko_corpora")
KO_EVAL_JSON = EXP_DIR / "eval_sets" / "ko_v1.json"
OUT_PROFILE = EXP_DIR / "multilingual" / "sf_s13_ko_profile.json"
OUT_POOL = EXP_DIR / "multilingual" / "sf_s13_ko_pool.npz"


def _shard_tag(path: Path) -> str:
    m = re.search(r"(\d+)$", path.stem)
    return m.group(1) if m else path.stem


def _load_dev_texts(n_utts: int = 24) -> list[tuple[str, str]]:
    eval_doc = json.loads(KO_EVAL_JSON.read_text(encoding="utf-8"))
    excluded_ids = set(str(x) for x in eval_doc["excluded_train_ids"])
    shards = sorted((CACHE_ROOT / "kss_parquet").glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No KSS parquet files in {CACHE_ROOT / 'kss_parquet'}")

    candidates: list[tuple[str, str]] = []
    for p in shards[:2]:
        tag = _shard_tag(p)
        tbl = pq.read_table(p, columns=["original_script", "expanded_script"])
        for row_idx, (orig_t, exp_t) in enumerate(zip(tbl["original_script"].to_pylist(), tbl["expanded_script"].to_pylist())):
            uid = f"KSS_{tag}_{row_idx:04d}"
            if uid in excluded_ids:
                continue
            txt = str(exp_t or orig_t or "").strip()
            if len(txt) >= 10 and re.search(r"[\uac00-\ud7af]", txt):
                candidates.append((uid, txt))
    step = max(1, len(candidates) // max(1, n_utts))
    picked = candidates[::step][:n_utts]
    if len(picked) < n_utts:
        raise RuntimeError(f"Only found {len(picked)} KSS train texts (< {n_utts})")
    return picked


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    items = _load_dev_texts(24)
    kb = get_sf_native_multilingual_kb(SF_NATIVE_KO_KB_PATH)
    if kb is None:
        raise FileNotFoundError(f"Missing Stage 15 KO KB: {SF_NATIVE_KO_KB_PATH}")

    freqs = rfftfreq(N_FFT, 1.0 / SR)
    waves: list[np.ndarray] = []
    ctrl_envs: list[np.ndarray] = []
    ctrl_baps: list[np.ndarray] = []
    ctrl_f0s: list[np.ndarray] = []
    ctrl_v_indices: list[np.ndarray] = []
    dev10_fallbacks: list[float] = []
    dev10_ok = 0

    for idx, (uid, txt) in enumerate(items):
        y, ctrl, meta = synthesize_multilingual_native(
            f"[ko]{txt}[/ko]",
            knowledge=kb,
            seam_params=None,
            target_profile=None,
            seed=8400 + idx,
            rms_target_db=-20.0,
        )
        vm = ctrl.voiced & (ctrl.f0_hz > 40.0)
        if np.any(vm):
            ctrl_envs.append(normalize_env_shared_band(ctrl.log_env[vm], freqs))
            ctrl_baps.append(np.clip(ctrl.bap[vm], 0.004, 0.985))
            ctrl_f0s.append(ctrl.f0_hz[vm])
            ctrl_v_indices.append(np.flatnonzero(vm).astype(np.int32))
        waves.append(_rms_norm(y, target_dbfs=-20.0))

        if idx < 10:
            sane = check_wav_sanity(y, SR, expected_sr=SR)
            dp_rates = [float(d["ko_fallback_rate"]) for d in meta.get("dp_stats", []) if "ko_fallback_rate" in d]
            fb = float(np.mean(dp_rates)) if dp_rates else 0.0
            dev10_fallbacks.append(fb)
            if sane["ok"]:
                dev10_ok += 1
            print(
                f"[dev10] {uid}: ok={sane['ok']}, ko_fallback_rate={fb:.4f}, dur={len(y)/SR:.2f}s",
                flush=True,
            )

    mean_fb = float(np.mean(dev10_fallbacks))
    print(f"[dev10 summary] ok={dev10_ok}/10, mean_ko_fallback_rate={mean_fb:.4f}", flush=True)
    if dev10_ok != 10:
        raise AssertionError(f"Dev sanity failed: {dev10_ok}/10")
    if mean_fb >= 0.05:
        raise AssertionError(f"ko_fallback_rate too high: {mean_fb:.4f} >= 0.05")

    prof = extract_clone_profile(
        waves,
        name="SF_S13_KO_SOURCE",
        profile_id="sf_s13_ko",
        orig_sr_hint=SR,
        include_codebook=False,
    )
    prof = _populate_source_trueharm_fields(
        prof,
        ctrl_envs,
        ctrl_baps,
        ctrl_f0s,
        max_kv=32,
        ctrl_v_indices=ctrl_v_indices,
    )
    OUT_PROFILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_PROFILE.write_text(json.dumps(prof.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if prof.voiced_pool is None:
        raise RuntimeError("Failed to construct voiced_pool for sf_s13_ko")
    save_voiced_pool(OUT_POOL, prof.voiced_pool)
    print(
        f"[sf_s13_ko] Saved {OUT_PROFILE} + {OUT_POOL} "
        f"(F0={prof.f0_median_hz:.2f}Hz, mel_q32={len(prof.true_env_mel_q32)}, pool={len(prof.voiced_pool['next_idx'])})",
        flush=True,
    )


if __name__ == "__main__":
    main()
