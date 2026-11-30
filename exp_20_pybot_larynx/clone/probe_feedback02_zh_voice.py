"""Mandarin 004343 pitch and voiced-envelope diagnostics on the previous blind-test clock.

The pitch and envelope substitutions require the target recording. They do not run in TTS.
Run from the repository root with python -m exp_20_pybot_larynx.clone.probe_feedback02_zh_voice.
"""
import json
from unittest.mock import patch

import numpy as np
from scipy.ndimage import binary_erosion

from exp_20_pybot_larynx import EXP_DIR, HOP, SR
from exp_20_pybot_larynx.acoustics.knowledge import load_v15_index_cached
from exp_20_pybot_larynx.clone import probe_zh_control_calibration as calibration
from exp_20_pybot_larynx.clone import probe_zh_spectral_calibration as eq
from exp_20_pybot_larynx.clone.build_bdl_rms_enrollment_listen import active_rms
from exp_20_pybot_larynx.clone.build_buzz_followup_listen import read
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import assert_matched
from exp_20_pybot_larynx.clone.probe_english_envelope import alignment_features, exchange_envelope, frame_map, transfer_pitch
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.clone.synthesize_native_zh import NativeMandarinRenderer
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from exp_v15_bznsyp_tts.index_bznsyp_v15 import _fast_mfcc_and_f0_24k, read_bznsyp_wav_24k
from pybot_webui import engine

SAMPLES = EXP_DIR / "samples"
OUT = SAMPLES / "feedback02_zh_voice"
LISTEN = SAMPLES / "buzz_followup_listen"
OLD = SAMPLES / "zh_buzz_followup"
UID = "004343"
EDGES = np.array([240, 650, 1000, 1450, 2000, 2650, 3400, 4200, 5200])


def features(wav):
    ac = _fast_mfcc_and_f0_24k(wav)
    active = ac["p_db"] > np.percentile(ac["p_db"], 90) - 25
    voiced = binary_erosion(ac["voiced"].astype(bool) & active, np.ones(5))
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(wav, (480, 480)), 960)[::HOP][:ac["n_fr"]]
    power = abs(np.fft.rfft((frames - frames.mean(1, keepdims=True)) * np.hanning(960), n=2048)) ** 2
    hz = np.fft.rfftfreq(2048, 1/SR)
    def band(lo, hi):
        return power[:, (hz >= lo) & (hz < hi)].sum(1)
    bands = 10 * np.log10(np.maximum(1e-12, np.column_stack([band(lo, hi) for lo, hi in zip(EDGES, EDGES[1:])])))
    balance = 10 * np.log10(np.maximum(1e-12, band(3400, 6200)) / np.maximum(1e-12, band(120, 1400)))
    return dict(f0=ac["f0_hz"], voiced=voiced, shape=bands-bands.mean(1, keepdims=True), balance=balance)


def describe(f):
    mask = f["voiced"]
    q10, q50, q90 = np.quantile(f["f0"][mask], [.1, .5, .9])
    return dict(voiced_frames=int(mask.sum()), f0_hz=[q10, q50, q90], f0_span_st=12*np.log2(q90/q10),
                high_low_db=float(np.median(f["balance"][mask])))


def real_audio(meta):
    return read_bznsyp_wav_24k(EXP_DIR.parent / "legacy" / meta["wav_path"])


def run():
    OUT.mkdir(exist_ok=True)
    corpus = load_v15_index_cached()
    meta = corpus["held_utt_metas"][UID]
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    frozen = NativeMandarinRenderer()
    dry, original, options = calibration.capture(studio, UID, meta["text"])
    base = calibration.change_controls(original, calibration.correction(original, frozen._source), *frozen._source_gains)
    raw = engine.normalize_audio(synthesize_larynx_v2(base, **options))
    _, base_features, base_rms, _ = eq.analyze(raw)
    current = eq.apply_calibration(raw, frozen._eq, strength=frozen._eq_gain)
    def frozen_eq(ctrl):
        # The normal EQ is signal-dependent. Supply its original predictor and gate on every branch.
        normalized = engine.normalize_audio(synthesize_larynx_v2(ctrl, **options))
        shape, _, _, frames = eq.analyze(normalized)
        with patch.object(eq, "analyze", return_value=(shape, base_features, base_rms, frames)):
            return eq.apply_calibration(normalized, frozen._eq, strength=frozen._eq_gain)

    assert np.allclose(current, frozen_eq(base), atol=1e-12, rtol=0)
    bounds = json.loads((LISTEN / "zh_clock_check.json").read_text("utf8"))["common_cut"]
    cut = slice(*bounds)
    old = {k: read(LISTEN / f"{UID}_{k}.wav")[0] for k in ("shelf", "current", "ap_-0.35")}
    reproduced = float(np.corrcoef(current[cut], old["current"])[0,1])
    assert reproduced > 0.99999
    reference_full = real_audio(meta)
    active = eq._active_slice(reference_full, None, None)
    offset = (active.ctypes.data-reference_full.ctypes.data)//reference_full.itemsize
    reference = eq._rms_norm(active, target_dbfs=-20)
    c0 = read(OLD / f"{UID}_c0.wav")[0]
    ref_clip = read(OLD / f"{UID}_real.wav")[0]
    assert len(reference) == len(ref_clip) == len(c0)
    assert np.corrcoef(reference, ref_clip)[0, 1] > .99999
    truth = measured_controls(reference)
    pred, activity = alignment_features(current, base)
    obs, _ = alignment_features(reference, truth)
    dest, src = _dtw_align_path(pred, obs)
    mapping = frame_map(base, truth, dest, src)
    supported = mapping.valid & base.voiced & activity
    # Keep pitch and envelope interventions on identical active voiced frames.
    mapping.valid = mapping.valid & activity
    pitch = transfer_pitch(base, truth, mapping)
    broad = exchange_envelope(base, mapping.sample(truth.log_env), supported, mode="coarse")
    assert_matched(base, broad, supported)
    for name, value in vars(base).items():
        if name != "f0_hz":
            assert np.array_equal(getattr(pitch, name), value)
    assert np.array_equal(pitch.f0_hz[~supported], base.f0_hz[~supported])
    waves = dict(current=current, pitch_reference=frozen_eq(pitch), broad_reference=frozen_eq(broad))
    # Compare the archived A/C after restoring their common window to the original control clock.
    for name in ("shelf", "ap_-0.35"):
        waves[name] = np.pad(old[name], (bounds[0], len(current)-bounds[1]))
    waves["studio"] = dry
    clockwise = {k: features(y) for k, y in waves.items()}
    ref_f, c0_f = features(reference), features(c0)
    summary = {k: describe(features(w[cut])) for k,w in waves.items()}
    summary.update(real=describe(ref_f), c0=describe(c0_f))
    # Use the central 60% of the indexed true finals, excluding transitions; lexical identity follows
    # the alignment and is approximate. The integer tags ensure interpolation stays in the same final.
    times = (np.arange(len(truth.voiced))*HOP + offset)/SR
    tag = np.full(len(times), -1)
    for i, syl in enumerate(meta["syllables"]):
        start, end = syl["split_s"], syl["end_s"]
        tag[(times >= .8*start + .2*end) & (times <= .2*start + .8*end)] = i
    keep = supported & (tag[mapping.lo] >= 0) & (tag[mapping.lo] == tag[mapping.hi])
    keep &= ref_f["voiced"][mapping.lo] & ref_f["voiced"][mapping.hi] & clockwise["current"]["voiced"]
    observed_shape = mapping.sample(ref_f["shape"])
    ref_f0 = mapping.sample(np.log2(np.maximum(1,ref_f["f0"])))
    rows = {}
    # Evaluate the same reference-frame distribution for C0 as for all other branches.
    for name in [*waves, "c0"]:
        if name == "c0":
            shape = mapping.sample(c0_f["shape"])
            f0 = mapping.sample(np.log2(np.maximum(1,c0_f["f0"])))
            voiced = c0_f["voiced"][mapping.lo] & c0_f["voiced"][mapping.hi]
        else:
            feat = clockwise[name]
            shape, f0, voiced = feat["shape"], np.log2(np.maximum(1,feat["f0"])), feat["voiced"]
        delta = shape - observed_shape
        rmse = np.sqrt((delta**2).mean(1))
        st = 12 * (f0-ref_f0)
        f0mask = keep & voiced
        finals = {}
        for i, syl in enumerate(meta["syllables"]):
            mask = keep & (tag[mapping.lo] == i)
            if mask.sum() >= 3 and (mask & voiced).any():
                finals[str(i)] = dict(syllable=syl["pinyin"], hanzi=syl["hanzi"], n=int(mask.sum()),
                                      shape_db=float(np.median(rmse[mask])), pitch_st=float(np.median(st[mask & voiced])))
        rows[name] = dict(frames=int(keep.sum()), pitch_frames=int(f0mask.sum()), pitch_mae_st=float(np.mean(abs(st[f0mask]))),
                          pitch_bias_st=float(np.median(st[f0mask])), broad_shape_median_db=float(np.median(rmse[keep])),
                          finals=finals)
    frozen_ids = json.loads((SAMPLES / "zh_control_calibration" / "dev_lock.json").read_text("utf8"))["train"]
    cohort = {}
    for uid in frozen_ids[::5]:
        audio = eq._active_slice(real_audio(corpus["train_utt_metas"][uid]), None, None)
        cohort[uid] = describe(features(audio))
    quantiles = {k: np.quantile([r[k] if k != "f0_hz" else r[k][1] for r in cohort.values()], [.1,.5,.9]).tolist()
                 for k in ("f0_hz", "f0_span_st", "high_low_db")}
    checks = {k: waves[k][cut] for k in ("current","pitch_reference","broad_reference")}
    checks.update(reference=reference, c0=c0)
    units = {n:w/active_rms(w) for n,w in checks.items()}
    amplitude = min(10**(-21/20), .88 / max(abs(w).max() for w in units.values()))
    for n,w in units.items():
        (OUT / f"{UID}_{n}.wav").write_bytes(engine.encode_wav_bytes(amplitude*w))
    info = dict(sentence=meta["text"], method="All candidates use original clock, source settings, output EQ response, crop, active RMS. "
        "pitch_reference transfers only log-F0 of aligned voiced frames. broad_reference transfers only DCT coefficients 0..23 of the "
        "aligned voiced log envelope at fixed per-frame envelope power. Both use this sentence's recording; diagnostic only. "
        "Matched scores use central 60% of indexed finals that are stable voiced in the baseline and reference, a shared MFCC/voicing DTW path, "
        "and an independent output metric (mean-centered log energy in 8 bands). These pooled spectral energies do not identify formants or listener age. "
        "C0 resynthesizes measured controls on the reference clock. Whole-take summaries use each take's own stable active voicing, "
        "indexed cohort takes use the same selection. Absolute index boundaries and DTW mapping are approximate.",
        parent_round="BUZZ-FOLLOWUP-02", replay_correlation=reproduced, common_cut=bounds,
        sample_rate=SR, rms_dbfs=float(20*np.log10(amplitude)), supported_active_voiced_fraction=float(supported.sum()/(activity & base.voiced).sum()),
        band_edges_hz=EDGES.tolist(), summary=summary, matched_central_finals=rows, cohort_count=len(cohort), cohort_per_take=cohort,
        cohort_utterance_quantiles_p10_p50_p90=quantiles)
    (OUT/"results.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False)+"\n","utf8")
    print("Diagnostics", json.dumps(summary), "cohort", quantiles, flush=True)
    print({n:{k:v for k,v in row.items() if k != "finals"} for n,row in rows.items()},flush=True)

if __name__ == "__main__":
    run()

