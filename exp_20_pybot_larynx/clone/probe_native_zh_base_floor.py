"""Measure the uncloned Mandarin Studio path on BZNSYP's pre-existing held-out set."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, N_CEP, N_FFT, SR
from exp_20_pybot_larynx.acoustics.knowledge import get_splits, load_v15_index_cached
from exp_20_pybot_larynx.acoustics.knowledge_stage7 import AcousticKnowledgeStage7
from exp_20_pybot_larynx.clone.probe_english_resynthesis_gap import assemble
from exp_20_pybot_larynx.clone.probe_english_envelope import exchange_envelope
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v9_clarity_pro.hnm_v9 import analyze_v9
from exp_v12_natural_vocoder.v12_bank import _patch_unsmoothed_uv_env
from exp_v15_bznsyp_tts.index_bznsyp_v15 import read_bznsyp_wav_24k
from exp_v5_eval.metrics import check_wav_sanity, compute_spectral_distances
from pybot_webui import engine


def analyzer_waves(ref, c0, c0_settings):
    # These are the exact two calls used by _extract_one_utt_stage5, the data path
    # for the loaded Stage 7 bank (is_trueenv=0).
    features, upper_bap = analyze_v9(ref, sr=SR)
    old = _patch_unsmoothed_uv_env(ref, features, sr=SR, n_fft=N_FFT)
    assert np.array_equal(old.voiced, c0.voiced)
    assert np.array_equal(old.f0_hz, c0.f0_hz)
    assert np.array_equal(np.concatenate([old.bap[:, :4], upper_bap], axis=1), c0.bap)
    assert np.array_equal(old.log_env[~old.voiced], c0.log_env[~old.voiced])
    all_frames = np.ones_like(c0.voiced)
    waves = {}
    for name, env in (("legacy", old.log_env), ("trueharm", c0.log_env)):
        # Mirror the token cache's normalization and 64 float16 coefficients
        # before any phone binning, table aggregation or prediction.
        offset = float(np.median(np.mean(env[c0.voiced & (c0.f0_hz > 50), 1:257], axis=1)))
        encoded = log_env_to_cep(env - offset, n_cep=N_CEP).astype(np.float16)
        decoded = cep_to_log_env(encoded, n_bins=env.shape[1]) + offset
        for resolution, envelope in (("full", env), ("cep64", decoded)):
            if name == "trueharm" and resolution == "full":
                continue  # This condition is the existing C0 render.
            fixed_energy = exchange_envelope(c0, envelope, all_frames)
            waves[f"c0_{name}_{resolution}"] = _rms_norm(synthesize_larynx_v2(fixed_energy, **c0_settings))
    return waves


def measure(studio, uid, meta, output, keep_audio):
    captured = []

    def tap(control, **kwargs):
        captured.append((control.copy(), kwargs))
        return synthesize_larynx_v2(control, **kwargs)

    with patch.object(engine, "synthesize_larynx_v2", tap), patch.object(
        engine, "apply_clone_to_control", side_effect=AssertionError("Unexpected clone adapter")
    ):
        clip = studio.synthesize_segment(meta["text"], clip_id=uid)
    assert clip.n_zh and not clip.n_en and not clip.params["clone_profile_id"] and len(captured) == 1
    base, kwargs = captured[0]
    # Only after the ordinary text render do we load the recording for the controls and score.
    ref_path = EXP_DIR.parent / "legacy" / meta["wav_path"]
    ref = _rms_norm(_active_slice(read_bznsyp_wav_24k(ref_path), None, None))
    active = _active_slice(clip.samples, None, None)
    start = (active.ctypes.data - clip.samples.ctypes.data) // active.dtype.itemsize
    cut = slice(start, start + len(active))
    controls, coverage = assemble(clip.samples, base, ref)
    waves = {"native_text": _rms_norm(active)}
    for name in ("shape", "shape_level"):
        waves[name] = _rms_norm(synthesize_larynx_v2(controls[name], **kwargs)[cut])
    c0_settings = {**kwargs, "subharm_strength": 0.0, "uv_level_boost_db": 0.0}
    waves["c0_on_native_clock"] = _rms_norm(synthesize_larynx_v2(controls["c0_on_v8"], **c0_settings)[cut])
    waves["c0"] = _rms_norm(synthesize_larynx_v2(controls["c0"], **c0_settings))
    waves.update(analyzer_waves(ref, controls["c0"], c0_settings))
    assert len(waves["c0"]) == len(ref)
    assert len(waves["shape"]) == len(waves["shape_level"]) == len(waves["c0_on_native_clock"]) == len(active)
    scores = {}
    for key, wave in waves.items():
        assert check_wav_sanity(wave, SR, expected_sr=SR)["ok"]
        scores[key] = compute_spectral_distances(ref, wave, sr=SR)["mel_lsd_db"]
    if keep_audio:
        for key, wave in {"recording": ref, **waves}.items():
            (output / f"{uid}_{key}.wav").write_bytes(engine.encode_wav_bytes(wave, sr=SR))
    return {"uid": uid, "text": meta["text"], "preset": clip.params["preset_id"],
            "seed": clip.params["seed"], "coverage": coverage, "mel_lsd_db": scores,
            "seconds": {"reference": len(ref) / SR, "native_text": len(active) / SR}}


def run(count, output):
    index = load_v15_index_cached()
    train, dev, held = get_splits()
    if not 1 <= count <= len(held):
        raise ValueError("count must be between 1 and the held-out set size")
    ids = [held[i] for i in np.linspace(0, len(held) - 1, count).round().astype(int)]
    bank_texts = {index["train_utt_metas"][i]["text"] for i in train}
    assert not (set(ids) & (set(train) | set(dev)))
    assert all(i not in index["train_utt_metas"] for i in ids)
    assert all(index["held_utt_metas"][i]["text"] not in bank_texts for i in ids)
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    assert isinstance(studio._kb, AcousticKnowledgeStage7)
    with np.load(engine.STAGE7_KNOWLEDGE_PATH) as bank:
        assert int(bank["is_trueenv"].item()) == 0
    output.mkdir(exist_ok=True, parents=True)
    rows = []
    for i, uid in enumerate(ids):
        row = measure(studio, uid, index["held_utt_metas"][uid], output, i == 0)
        rows.append(row)
        print(uid, row["mel_lsd_db"], flush=True)
    base = np.array([r["mel_lsd_db"]["native_text"] for r in rows])
    summary = {}
    for key in rows[0]["mel_lsd_db"]:
        scores = np.array([r["mel_lsd_db"][key] for r in rows])
        summary[key] = {"median_db": float(np.median(scores)),
                        "paired_drop_from_base_db": float(np.median(base - scores)),
                        "below_base": int(np.sum(scores < base))}
    report = {"dataset": "BZNSYP Stage 7 held-out sentences, single native female voice",
              "selection": "evenly spaced positions in the fixed ordered HELDOUT_20_IDS",
              "n_train": len(train), "n_dev": len(dev), "n_held": len(held),
              "metric": "active trim, target -20 dBFS, 40-band centered DTW Mel-LSD",
              "summary": summary, "rows": rows}
    (output / "scores.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                  allow_nan=False) + "\n", encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--output", type=Path, default=EXP_DIR / "samples" / "native_zh_base_floor")
    args = parser.parse_args()
    run(args.count, args.output)
