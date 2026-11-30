"""Measure independent excitation-control interventions on two fixed Sparkle carriers.

Run python -m exp_20_pybot_larynx.clone.probe_sparkle_excitation_factors from the repo.
Writes the JSON summary. Use --save-waves to also save the input recording and
eight raw float waveforms per sentence. Endpoints are checked against the listening-page WAVs.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import fields
import hashlib
import io
from itertools import product
import json
from pathlib import Path
import re
import wave

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, HOP, SR
from exp_20_pybot_larynx.acoustics.knowledge_stage7 import AcousticKnowledgeStage7, STAGE7_KNOWLEDGE_PATH
from exp_20_pybot_larynx.clone.probe_sparkle_control_swap import (
    MEASURED, TEST, TRAIN, prepare_controls,
)
from exp_20_pybot_larynx.clone.probe_zh_final_coverage import DEMO, listen_levels, load_clips
from exp_20_pybot_larynx.clone.profile import extract_clone_profile, load_base_speaker_profile
from exp_20_pybot_larynx.clone.verify_clone_melcd import _rms_norm
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v5_eval.metrics import _mel_filterbank, compute_spectral_distances
from exp_v15_bznsyp_tts.index_bznsyp_v15 import load_speaker_assets_v15
from pybot_webui.engine import encode_wav_bytes

AXES = ("matched_voiced_f0", "voicing_disagreement_bundle", "matched_voiced_bap")
KEYS = tuple("".join(p) for p in product("01", repeat=3))
PRIOR_PAGE = EXP_DIR.parents[1] / "PyBotTTS-Sparkle-Control-Swap.html"
# SHA256 over the unmodified PCM WAV bytes embedded in the previous four-cell HTML.
LISTENING_HASH = {
    "s1_c": {"000": "8b45ed293b897439e72e7dac11a65b8c100932b5e84fadd34eb0874e41a2dd1e",
             "111": "b648a9dfb7c0dbedbfee575c49eae8bcb02e5f4692e8ca7bded9af8b317fb076"},
    "s3_b": {"000": "a610fd88a821581ce4a2185d5645f02c7483b5a02490f4b7ba422cd284bea9d9",
             "111": "2e755450a36b694d2c0c493286317fc60507c19f8d93670b1fbced8b7a94e57c"},
}


def change_control(key, ref, mapped, text_shape):
    """Discordant frames choose one consistent source for all three coupled fields."""
    ctrl = ref.copy()
    agree = ref.voiced == mapped.voiced
    common_voice = agree & ref.voiced
    disagree = ~agree
    ctrl.log_env = text_shape.copy()
    for field, use_reference in (("f0_hz", key[0]), ("voiced", key[1]), ("bap", key[2])):
        original = getattr(mapped, field)
        donor = getattr(ref, field)
        target = original.copy()
        if use_reference == "1":
            # On jointly unvoiced frames a zero F0 is invariant and the renderer forces AP=1.
            # Copy the stored BAP there as well so the all-real endpoint matches every field.
            target[agree] = donor[agree]
        if key[1] == "1":
            target[disagree] = donor[disagree]
        setattr(ctrl, field, target)
    if np.any(ref.f0_hz[agree & ~common_voice]) or np.any(mapped.f0_hz[agree & ~common_voice]):
        raise AssertionError("Nonzero jointly-unvoiced pitch")
    assert np.all(ctrl.f0_hz[ctrl.voiced] > 0)
    assert not np.any(ctrl.f0_hz[~ctrl.voiced])
    for f in fields(ref):
        if f.name not in (*MEASURED, "log_env"):
            assert np.array_equal(getattr(ctrl, f.name), getattr(ref, f.name))
    assert np.array_equal(ctrl.log_env, text_shape)
    return ctrl


def fixed_mel(wav):
    """One 25 ms frame every 5 ms, 40 Mel bands, common clock. Remove frame mean level."""
    frame = round(.025 * SR)
    windows = np.lib.stride_tricks.sliding_window_view(wav, frame)[::HOP]
    tapered = (windows - windows.mean(axis=1, keepdims=True)) * np.hamming(frame)
    power = np.abs(np.fft.rfft(tapered, n=2048)) ** 2
    mel = 10 * np.log10(np.maximum(power @ _mel_filterbank(sr=SR, nfft=2048, n_mels=40).T, 1e-12))
    frame_power = np.mean(windows ** 2, axis=1)
    return mel - mel.mean(axis=1, keepdims=True), frame_power


def distance(a, b, active):
    return float(np.mean(np.sqrt(np.mean((a[active] - b[active]) ** 2, axis=1))))


def endpoint_check(current, expected, page=PRIOR_PAGE):
    current_hash = hashlib.sha256(current).hexdigest()
    if current_hash == expected:
        return {"status": "exact", "current_sha256": current_hash, "max_lsb": 0, "changed_pcm_samples": 0}
    if not page.is_file():
        raise ValueError(f"Changed endpoint {current_hash}; historical WAV required for PCM comparison: {page}")
    for payload in re.finditer(rb'data:audio/wav;base64,([A-Za-z0-9+/=]+)', page.read_bytes()):
        reference = base64.b64decode(payload.group(1), validate=True)
        if hashlib.sha256(reference).hexdigest() == expected:
            break
    else:
        raise ValueError(f"Historical WAV {expected} is missing from {page}")
    with wave.open(io.BytesIO(reference)) as a, wave.open(io.BytesIO(current)) as b:
        if a.getparams() != b.getparams() or a.getsampwidth() != 2 or a.getcomptype() != "NONE":
            raise ValueError("Historical and current endpoints require equal PCM16 format and length")
        x = np.frombuffer(a.readframes(a.getnframes()), dtype="<i2").astype(np.int32)
        y = np.frombuffer(b.readframes(b.getnframes()), dtype="<i2").astype(np.int32)
    diff = np.abs(x - y)
    maximum = int(diff.max())
    if maximum > 1:
        raise ValueError(f"Historical endpoint {expected} differs by {maximum} PCM16 units")
    return {"status": "pcm_checked", "current_sha256": current_hash, "max_lsb": maximum,
            "changed_pcm_samples": int(np.count_nonzero(diff))}


def one_clip(clip, profile, kb, bp, phase, wave_dir=None):
    ref, mapped, shape, settings, native = prepare_controls(clip, profile, kb, bp, phase)
    waves = {}
    for key in KEYS:
        control = change_control(key, ref, mapped, shape)
        waves[key] = synthesize_larynx_v2(control, **settings)
        assert len(waves[key]) == len(clip.wav) and np.isfinite(waves[key]).all()
    assert len({hashlib.sha256(w.tobytes()).digest() for w in waves.values()}) == 8

    # An ancillary BAP array difference on jointly unvoiced frames must be inaudible
    # by construction; verify it on the actual renderer rather than relying on comments.
    unvoiced = ~mapped.voiced & ~ref.voiced
    for key in ("001", "111"):
        check = change_control(key, ref, mapped, shape)
        check.bap[unvoiced] = mapped.bap[unvoiced]
        assert np.array_equal(synthesize_larynx_v2(check, **settings), waves[key])
    # Reproduce the exact shared headroom of the old comparison, including native and RR/RT.
    rt = change_control("000", ref, mapped, shape)
    rt.log_env = ref.log_env.copy()
    old = listen_levels(dict(native=native, real=clip.wav, RR=synthesize_larynx_v2(ref, **settings),
                             RT=synthesize_larynx_v2(rt, **settings), TT=waves["000"], TR=waves["111"]))
    endpoints = {key: endpoint_check(encode_wav_bytes(old[prior]), LISTENING_HASH[clip.uid][key])
                 for key, prior in (("000", "TT"), ("111", "TR"))}
    if wave_dir is not None:
        wave_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(wave_dir / f"{clip.uid}.npz", sr=SR, real=clip.wav, **waves)

    fixed = {}
    aligned_level = listen_levels({**waves, "real": clip.wav})
    real, power = fixed_mel(aligned_level["real"])
    active = power >= power.max() * .001
    scores = {}
    for key in KEYS:
        fixed[key], _ = fixed_mel(aligned_level[key])
        dtw = compute_spectral_distances(aligned_level["real"], aligned_level[key], SR)
        scores[key] = {"fixed_clock_mel_db": distance(fixed[key], real, active),
                       "dtw_mel_db": dtw["mel_lsd_db"]}
    contrasts = {}
    for i, axis in enumerate(AXES):
        moves = []
        for before in (k for k in KEYS if k[i] == "0"):
            after = before[:i] + "1" + before[i+1:]
            moves.append({"before": before, "after": after, "output_difference_db":
                          distance(fixed[before], fixed[after], active),
                          "fixed_gain_db": scores[before]["fixed_clock_mel_db"] - scores[after]["fixed_clock_mel_db"],
                          "dtw_gain_db": scores[before]["dtw_mel_db"] - scores[after]["dtw_mel_db"]})
        contrasts[axis] = moves
    common = mapped.voiced & ref.voiced
    st = 12 * np.log2(ref.f0_hz[common] / mapped.f0_hz[common])
    return dict(uid=clip.uid, text=clip.text, frames=len(common), common_voiced_frames=int(common.sum()),
                text_only_voiced=int((mapped.voiced & ~ref.voiced).sum()),
                real_only_voiced=int((ref.voiced & ~mapped.voiced).sum()),
                absolute_pitch_difference_median_st=float(np.median(abs(st))),
                signed_pitch_difference_median_st=float(np.median(st)),
                six_band_bap_absolute_difference_median=np.median(abs(ref.bap[common]-mapped.bap[common]),axis=0).tolist(),
                endpoint_sha256=LISTENING_HASH[clip.uid], endpoint_check=endpoints, native_clock_samples=len(native),
                common_samples=len(clip.wav), scores=scores, contrasts=contrasts)


def run(wave_dir=None):
    clips = {c.uid: c for c in load_clips(DEMO / "sparkle_manifest.json")}
    kb = AcousticKnowledgeStage7.load(STAGE7_KNOWLEDGE_PATH)
    bp = load_base_speaker_profile()
    phase = load_speaker_assets_v15()["glottal_bank"].coherent_phasor
    profile = extract_clone_profile([_rms_norm(clips[k].wav) for k in TRAIN], name="花火", profile_id="test_0")
    return {"axes_in_bit_order": AXES, "positive_gain": "smaller spectral distance to same natural clip",
            "primary": "level-centred 40-band Mel on fixed clock; only natural frames within 30 dB of peak",
            "calibration": "reference BAP uses analyzer scale=1.0, text BAP uses original V10 settings",
            "reference_kind": "same-utterance oracle; diagnostic only",
            "sentences": [one_clip(clips[uid], profile, kb, bp, phase, wave_dir) for uid in TEST]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=EXP_DIR / "samples" / "sparkle_excitation_factors" / "audit.json")
    parser.add_argument("--save-waves", action="store_true", help="Save .npz waveforms alongside the summary")
    args = parser.parse_args()
    output = args.out
    report = run(output.parent if args.save_waves else None)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(output)
