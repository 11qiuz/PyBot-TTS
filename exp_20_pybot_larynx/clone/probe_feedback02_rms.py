"""Localize waveform changes shared by the two b0016 recording-assisted diagnostic renders.

Run from the repository root with python -m exp_20_pybot_larynx.clone.probe_feedback02_rms.
The WAV clock is the one used by BUZZ-FOLLOWUP-02. The listener supplied no timestamp.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import distance_transform_edt, gaussian_filter1d

from exp_20_pybot_larynx import EXP_DIR, HOP, SR
from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames, score
from exp_20_pybot_larynx.clone.probe_buzz_oracle_ladder import Capture
from exp_20_pybot_larynx.clone.probe_english_envelope import (
    alignment_features, exchange_envelope, frame_map, log_level,
)
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.clone.synthesize_arctic_phone import synthesize
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from pybot_webui import engine


SAMPLES = EXP_DIR / "samples"
OUT = SAMPLES / "feedback02_rms"
EVENT_STEP = HOP // 2
OLD = ("current", "broad_only", "all_shape")


def features(wav):
    """20 ms Hann bands, centered; 10 ms between comparison centers, at 2.5 ms steps."""
    window = 480
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(wav, window // 2), window)[::EVENT_STEP]
    powers = abs(np.fft.rfft(frames * np.hanning(window), 1024)) ** 2
    freqs = np.fft.rfftfreq(1024, 1 / SR)
    edges = np.geomspace(700 + 200, 700 + 7600, 19) - 700
    bands = np.stack([powers[:, (freqs >= left) & (freqs < right)].sum(axis=1)
                      for left, right in zip(edges, edges[1:])], axis=1)
    levels = 10 * np.log10(np.maximum(bands, np.max(bands) * 1e-6))
    shapes = levels - levels.mean(axis=1, keepdims=True)
    delta = np.sqrt(np.mean((shapes[4:] - shapes[:-4]) ** 2, axis=1))
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    return np.pad(delta, 2), rms


def peak_indices(excess, active):
    ranked = np.where(active, excess, -np.inf).copy()
    ranked[:12] = ranked[-12:] = -np.inf
    indices = []
    for _ in range(3):
        index = int(np.argmax(ranked))
        if ranked[index] <= 0:
            break
        indices.append(index)
        radius = int(.12 * SR / EVENT_STEP)
        ranked[max(0, index - radius):index + radius + 1] = -np.inf
    return indices


def regularize(change, valid):
    # Three-frame taper at support edges. Unsupported frames always keep A.
    distance = distance_transform_edt(np.pad(valid, 1))[1:-1]
    fade = .5 - .5 * np.cos(np.pi * np.minimum(distance / 4, 1.))
    # Independent second ablation, smoothing only the correction inside each support run.
    smoothed = np.zeros_like(change)
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for left, right in edges.reshape(-1, 2):
        smoothed[left:right] = gaussian_filter1d(change[left:right], 2., axis=0, mode="nearest")
    return {"edge": change * fade[:, None], "edge_smooth": smoothed * fade[:, None]}


def evaluate(studio, item, reference_path, trial=None, audio_out=None):
    encoded = synthesize(item["text"], "rms", studio=studio)
    base, clip_dbfs = studio.control, studio.clip.params["target_dbfs"]
    normalized = engine.normalize_audio(studio.raw, target_dbfs=clip_dbfs)
    assert encoded == engine.encode_wav_bytes(normalized)
    trimmed = _active_slice(normalized, None, None)
    start = (trimmed.ctypes.data - normalized.ctypes.data) // normalized.itemsize
    cut = slice(start, start + len(trimmed))
    real = _rms_norm(data.active_region(data.read_wav_24k(reference_path)), target_dbfs=-20)
    truth = measured_controls(real)
    predicted, active = alignment_features(normalized, base)
    observed, _ = alignment_features(real, truth)
    dest, src = _dtw_align_path(predicted, observed)
    mapping = frame_map(base, truth, dest, src)
    valid = mapping.valid & active
    mapped = mapping.sample(truth.log_env)
    change = mapped - base.log_env
    broad = cep_to_log_env(log_env_to_cep(change, n_cep=24), n_bins=change.shape[1])
    gold = mel_frames(real, SR)
    conditions = {"current": None, "broad_only": broad, "all_shape": broad + (change - broad)}
    for name, field in list(conditions.items())[1:]:
        for method, filtered in regularize(field, valid).items():
            conditions[f"{name}_{method}"] = filtered

    hashes = {v["condition"]: v["source_sha256"] for v in trial["versions"].values()} if trial else {}
    waves, jumps, rms, summary, encoded_sha = {}, {}, {}, {}, {}
    for name, field in conditions.items():
        ctrl = base if field is None else exchange_envelope(base, base.log_env + field, valid)
        np.testing.assert_array_equal(ctrl.f0_hz, base.f0_hz)
        np.testing.assert_array_equal(ctrl.bap, base.bap)
        np.testing.assert_array_equal(ctrl.voiced, base.voiced)
        np.testing.assert_allclose(log_level(ctrl.log_env), log_level(base.log_env), atol=1e-12)
        wave = (normalized if field is None else
                engine.normalize_audio(synthesize_larynx_v2(ctrl, **studio.options), target_dbfs=clip_dbfs))
        payload = engine.encode_wav_bytes(_rms_norm(wave[cut], target_dbfs=-20))
        sha = hashlib.sha256(payload).hexdigest()
        if name in hashes:
            assert sha == hashes[name], f"{name} fails listening source verification ({sha})"
        rate, pcm = wavfile.read(io.BytesIO(payload))
        assert rate == SR and len(pcm) == len(trimmed) and pcm.dtype == np.int16
        if trial:
            assert len(pcm) == trial["frames"]
        waves[name] = pcm.astype(float) / 32768
        jumps[name], rms[name] = features(waves[name])
        summary[name] = {"aligned_mel_shape_db": score(gold, waves[name])}
        encoded_sha[name] = sha
        if audio_out:
            (audio_out / f"rms_{item['sentence']}_{name}.wav").write_bytes(payload)

    eligible = np.minimum.reduce([rms[n] for n in OLD]) > 10 ** (-36 / 20)
    excess = np.minimum(jumps["broad_only"], jumps["all_shape"]) - jumps["current"]
    peaks = peak_indices(excess, eligible)
    for name, row in summary.items():
        row["active_q95_jump_db"] = float(np.quantile(jumps[name][eligible], .95))
        row["active_rms_excess_over_A_db"] = float(np.sqrt(np.mean(np.maximum(
            0., jumps[name][eligible] - jumps["current"][eligible]) ** 2)))
        row["mean_jump_at_old_peaks_db"] = float(np.mean(jumps[name][peaks]))
    transitions = np.flatnonzero(valid[1:] != valid[:-1]) + 1
    switches = np.flatnonzero(base.voiced[1:] != base.voiced[:-1]) + 1
    donor_pos = mapping.lo + mapping.fraction
    path_pos = np.bincount(dest, weights=src, minlength=len(valid)) / np.maximum(
        1, np.bincount(dest, minlength=len(valid)))
    events = []
    for idx in peaks:
        samples = idx * EVENT_STEP
        frame = int(round((samples + start) / HOP))
        near = np.arange(max(1,frame-4), min(len(valid),frame+5))
        both = near[valid[near] & valid[near-1]]
        window = slice(max(0,idx-8), min(len(excess),idx+9))
        # A windowed maximum also detects a peak merely displaced a few milliseconds.
        def when(f):
            return round((int(f) * HOP - int(start)) / SR, 4)

        events.append({
            "center_seconds": samples / SR,
            "range_seconds": [max(0, (idx - 8)*EVENT_STEP / SR), (idx + 8)*EVENT_STEP / SR],
            "common_excess_at_center_db": float(excess[idx]),
            "center_jump_db": {n: float(v[idx]) for n,v in jumps.items()},
            "window_max_positive_excess_over_A_db": {n: float(max(0., np.max(
                v[window] - jumps["current"][window]))) for n,v in jumps.items()},
            "nearby_support_switches_s": [when(f) for f in np.intersect1d(near,transitions)],
            "nearby_voicing_switches_s": [when(f) for f in np.intersect1d(near,switches)],
            "max_path_step_in_20ms_frames": float(np.max(path_pos[near] - path_pos[near-1])),
            "max_supported_donor_step_in_20ms_frames": (float(np.max(donor_pos[both]-donor_pos[both-1]))
                                                        if len(both) else None),
        })
    return dict(sentence=f"rms/{item['sentence']}", text=item["text"], sr=SR, samples=len(trimmed),
                  crop_start_sample=int(start), source_sha256=encoded_sha,
                  local_measure="18 log-spaced band powers from 200 to 7600 Hz, mean dB removed per 20 ms Hann window. "
                  "RMS band change across 10 ms, sampled every 2.5 ms. Top three distinct peaks of min(B,C) minus A "
                  "where A/B/C all exceed -36 dBFS, separated by over 120 ms. Range is center +/-20 ms. "
                  "A signal localization diagnostic, with no calibrated auditory threshold.",
                  treatments="edge tapers correction to weights 0.146, 0.5, 0.854, 1 over valid frames from each support edge. "
                  "edge_smooth additionally convolves the correction within each run at sigma 10 ms. Original frame power, "
                  "F0, BAP, source, seed, duration and crop are retained; original oracle requires the target take.",
                  support_switch_count=len(transitions), active_analysis_frames=int(eligible.sum()),
                  events=events, whole_sentence=summary)


def save(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")


def main(out, validate):
    out.mkdir(parents=True, exist_ok=True)
    studio = Capture()
    if validate:
        fresh = SAMPLES / "arctic_fresh_texts"
        frozen = json.loads((fresh / "frozen_texts.json").read_text("utf8"))["rows"][:6]
        protocol = dict(
            reader="rms", ids=[r["sentence"] for r in frozen],
            method="Repeat the same seven conditions, 4-frame raised-cosine support-edge taper and 2-frame "
            "within-run Gaussian, unchanged active mask, waveform metrics and peak rule from b0016. "
            "Six items fixed by earlier corpus selection, distinct from b0016. No listening labels. "
            "Primary comparison: all_shape_edge_smooth minus all_shape on whole-sentence active RMS "
            "positive excess jump above A and aligned Mel shape. Negative jump delta means lower excess. "
            "The references are used to construct the oracle render in both conditions.")
        save(out / "six_rms_protocol.json", protocol)
        rows = []
        for item in frozen:
            rows.append(evaluate(studio, item, fresh / "recordings" / f"rms_{item['sentence']}.wav"))
            print(item["sentence"], flush=True)
        paired = {}
        for initial in ("all_shape", "broad_only"):
            paired[initial] = {}
            for measurement in rows[0]["whole_sentence"][initial]:
                deltas = [r["whole_sentence"][initial + "_edge_smooth"][measurement] -
                          r["whole_sentence"][initial][measurement] for r in rows]
                paired[initial][measurement] = dict(
                    mean_delta=float(np.mean(deltas)), improved_count=sum(x < 0 for x in deltas),
                    min_delta=float(np.min(deltas)), max_delta=float(np.max(deltas)), per_sentence_delta=deltas)
        save(out / "six_rms_validation.json", dict(protocol=protocol, paired=paired, rows=rows))
        print(json.dumps(paired, indent=2))
    else:
        item = data.by_key(data.load_manifest())["rms", "b0016"]
        blind_key = json.loads((SAMPLES / "buzz_followup_listen/blind-key.json").read_text("utf8"))
        trial = next(t for t in blind_key["trials"] if t["sentence"] == "b0016")
        result = evaluate(studio, item, data.REPO / item["path"], trial, out)
        result["listener"] = "A preferred for sudden electronic sound; all three similar in identity. No listener timecodes."
        save(out / "results.json", result)
        print(json.dumps(result["whole_sentence"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--validate", action="store_true", help="evaluate previously frozen six sentences")
    args = parser.parse_args()
    main(args.out, args.validate)
