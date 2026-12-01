"""Build full-schema Stage 13 SF source profiles (`zh` and `en`) for cross-lingual cloning."""
from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from numpy.fft import rfftfreq

from exp_20_pybot_larynx import EXP_DIR, N_FFT, SR
from exp_20_pybot_larynx.acoustics.knowledge import get_splits, load_v15_index_cached
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    _populate_source_trueharm_fields,
    extract_clone_profile,
    normalize_env_shared_band,
)
from exp_20_pybot_larynx.multilingual.renderer import synthesize_multilingual_native
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm

MULTILINGUAL_DIR = EXP_DIR / "multilingual"
SF_S13_ZH_PROFILE_PATH = MULTILINGUAL_DIR / "sf_s13_zh_profile.json"
SF_S13_EN_PROFILE_PATH = MULTILINGUAL_DIR / "sf_s13_en_profile.json"
LJSPEECH_MANIFEST_PATH = EXP_DIR / "crossling_data" / "ljspeech_s11" / "manifest.json"
XLING_EVAL_PATH = EXP_DIR / "eval_sets" / "xling_v1.json"


def _load_excluded_texts() -> set[str]:
    if not XLING_EVAL_PATH.is_file():
        return set()
    doc = json.loads(XLING_EVAL_PATH.read_text(encoding="utf-8"))
    out: set[str] = set()
    for key in ("fixed_texts_zh", "fixed_texts_en"):
        for t in doc.get(key, []):
            out.add(str(t).strip())
    for u in doc.get("sf_seam", {}).get("sentences", []):
        if isinstance(u, dict) and u.get("text"):
            out.add(str(u["text"]).strip())
        elif isinstance(u, str):
            out.add(u.strip())
    return out


def _collect_zh_texts(n_utts: int, excluded: set[str]) -> list[str]:
    train_ids, dev_60, held_20 = get_splits()
    assert not (set(train_ids) & set(dev_60)) and not (set(train_ids) & set(held_20))
    metas = load_v15_index_cached()["train_utt_metas"]
    picked: list[str] = []
    step = max(1, min(len(train_ids), 1800) // max(1, n_utts))
    for uid in train_ids[::step]:
        m = metas.get(uid)
        if not m or not m.get("text"):
            continue
        txt = str(m["text"]).strip()
        if not txt or txt in excluded:
            continue
        picked.append(txt)
        if len(picked) >= n_utts:
            break
    if len(picked) < n_utts:
        raise RuntimeError(f"Only collected {len(picked)} BZNSYP train texts (< {n_utts})")
    return picked


def _collect_en_texts(n_utts: int, excluded: set[str]) -> list[str]:
    doc = json.loads(LJSPEECH_MANIFEST_PATH.read_text(encoding="utf-8"))
    train_set = set(doc["train_ids"])
    held_set = set(doc.get("heldout_ids", []))
    assert not (train_set & held_set)
    candidates = [
        str(u["text"]).strip()
        for u in doc["utterances"]
        if u["id"] in train_set and u.get("text") and str(u["text"]).strip() not in excluded
    ]
    step = max(1, len(candidates) // max(1, n_utts))
    picked = candidates[::step][:n_utts]
    if len(picked) < n_utts:
        raise RuntimeError(f"Only collected {len(picked)} LJSpeech train texts (< {n_utts})")
    return picked


def _build_profile_for_texts(
    texts: list[str],
    *,
    name: str,
    profile_id: str,
    seed_base: int,
    max_kv: int = 24,
) -> VoiceCloneProfile:
    freqs = rfftfreq(N_FFT, 1.0 / SR)
    waves: list[np.ndarray] = []
    ctrl_envs: list[np.ndarray] = []
    ctrl_baps: list[np.ndarray] = []
    ctrl_f0s: list[np.ndarray] = []

    for i, txt in enumerate(texts):
        wav, ctrl, _ = synthesize_multilingual_native(
            txt,
            seam_params=None,
            target_profile=None,
            seed=seed_base + i,
            rms_target_db=-20.0,
        )
        vm = ctrl.voiced & (ctrl.f0_hz > 40.0)
        if np.any(vm):
            ctrl_envs.append(normalize_env_shared_band(ctrl.log_env[vm], freqs))
            ctrl_baps.append(np.clip(ctrl.bap[vm], 0.004, 0.985))
            ctrl_f0s.append(ctrl.f0_hz[vm])
        waves.append(_rms_norm(wav, target_dbfs=-20.0))

    prof = extract_clone_profile(
        waves,
        name=name,
        profile_id=profile_id,
        orig_sr_hint=SR,
        include_codebook=False,
    )
    return _populate_source_trueharm_fields(prof, ctrl_envs, ctrl_baps, ctrl_f0s, max_kv=max_kv)


def build_sf_s13_source_profiles(
    *,
    zh_path: Path = SF_S13_ZH_PROFILE_PATH,
    en_path: Path = SF_S13_EN_PROFILE_PATH,
    n_utts: int = 20,
) -> tuple[VoiceCloneProfile, VoiceCloneProfile]:
    """Generate and persist full-schema Stage 13 SF `zh` and `en` source profiles."""
    excluded = _load_excluded_texts()
    zh_texts = _collect_zh_texts(n_utts, excluded)
    en_texts = _collect_en_texts(n_utts, excluded)

    zh_prof = _build_profile_for_texts(
        zh_texts,
        name="SF_S13_ZH_SOURCE",
        profile_id="sf_s13_zh",
        seed_base=8100,
    )
    en_prof = _build_profile_for_texts(
        en_texts,
        name="SF_S13_EN_SOURCE",
        profile_id="sf_s13_en",
        seed_base=8200,
    )

    for out_p, prof in ((zh_path, zh_prof), (en_path, en_prof)):
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(prof.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return zh_prof, en_prof


if __name__ == "__main__":
    zh_p, en_p = build_sf_s13_source_profiles()
    for tag, p in (("zh", zh_p), ("en", en_p)):
        print(
            f"[sf_s13_{tag}] f0_med={p.f0_median_hz:.2f}Hz, f14={p.true_f14_hz}, "
            f"mel_q32={len(p.true_env_mel_q32)}, cb_len={len(p.source_codebook_b64)}, "
            f"anchors={len(p.voiced_anchor_ceps_q18)}, chest={len(p.chest_band_rel_np_8)}, "
            f"uv_strata={len(p.uv_strata_ceps_q16)}"
        )
