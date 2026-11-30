"""Cross the text vs recorded pitch contour with the text vs estimated local timing.

The acoustic alignment uses the target take. Run from the repository root as a module.
"""

import json

import numpy as np
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import reference, write_json
from exp_20_pybot_larynx.clone.probe_buzz_oracle_ladder import Capture
from exp_20_pybot_larynx.clone.probe_english_envelope import alignment_features, frame_map, transfer_pitch
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.clone.synthesize_arctic_phone import synthesize
from exp_20_pybot_larynx.clone.verify_clone_melcd import _rms_norm
from exp_20_pybot_larynx.larynx.synth import retime
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from pybot_webui import engine


SAMPLES = EXP_DIR / "samples"
OUT = SAMPLES / "feedback02_clock"


def local_clock(dest, src, synthetic_frames, natural_frames):
    # Source indices of the text control at equally spaced times in the recording.
    counts = np.bincount(src, minlength=natural_frames)
    assert np.all(counts)
    positions = np.bincount(src, weights=dest, minlength=natural_frames) / counts
    positions = gaussian_filter1d(positions, sigma=4, mode="nearest")
    grid = np.arange(natural_frames)
    knots = np.unique(np.r_[grid[::8], grid[-1]])
    positions[0], positions[-1] = 0, synthetic_frames - 1
    linear = np.linspace(0, synthetic_frames - 1, natural_frames)
    # Keep the map moving even when several target frames match just one text frame.
    positions = 0.95 * np.interp(grid, knots, positions[knots]) + 0.05 * linear
    assert np.all(np.diff(positions) > 0)
    return positions


def energy_contour(wav):
    # Compare intensity at equal fractions of each active utterance without local realignment.
    x = data.active_region(wav)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (240, 240)), 480)[::120]
    db = 10 * np.log10(np.maximum(1e-10, (frames**2).mean(axis=1)))
    db = np.maximum(db - np.percentile(db, 90), -30)
    smooth = gaussian_filter1d(db, sigma=4)
    return np.interp(np.linspace(0, len(db)-1, 200), np.arange(len(db)), smooth)


def test_take(studio, sid, text, real, export=False):
    encoded = synthesize(text, "bdl", studio=studio)
    base = studio.control
    wave = engine.normalize_audio(studio.raw, target_dbfs=studio.clip.params["target_dbfs"])
    assert encoded == engine.encode_wav_bytes(wave)
    ref_ctrl = measured_controls(real)
    predicted, _ = alignment_features(wave, base)
    observed, _ = alignment_features(real, ref_ctrl)
    dest, src = _dtw_align_path(predicted, observed)
    mapping = frame_map(base, ref_ctrl, dest, src)
    pitched = transfer_pitch(base, ref_ctrl, mapping)
    warp = local_clock(dest, src, len(predicted), len(observed))
    uniform = np.linspace(0, len(predicted) - 1, len(observed))
    ref_energy = energy_contour(real)
    results = {}
    for name, ctrl, positions in [
        ("current", base, None), ("recorded_pitch", pitched, None),
        ("uniform_speed", base, uniform), ("local_clock", base, warp),
        ("local_clock_recorded_pitch", pitched, warp),
    ]:
        if positions is not None:
            ctrl = retime(ctrl, positions, len(real))
        generated = wave if name == "current" else synthesize_larynx_v2(ctrl, **studio.options)
        if positions is not None:
            assert len(generated) == len(real)
        wav = _rms_norm(data.active_region(generated), target_dbfs=-20)
        results[name] = {
            "energy_corr": float(np.corrcoef(energy_contour(generated), ref_energy)[0, 1]),
            "active_seconds": len(wav)/SR,
        }
        if export:
            (OUT / f"{sid}_{name}.wav").write_bytes(engine.encode_wav_bytes(wav))
    if export:
        (OUT / f"{sid}_real.wav").write_bytes(engine.encode_wav_bytes(real))
    return {
        "sentence": sid, "text": text, "reference_active_seconds": len(real)/SR,
        "pitch_supported_fraction": float(np.mean(mapping.valid[base.voiced])),
        "p90_local_vs_uniform_map_difference_ms": float(np.percentile(np.abs(warp-uniform), 90)*base.hop/SR*1000),
        "conditions": results,
    }


def main():
    OUT.mkdir(exist_ok=True)
    studio = Capture()
    target = data.by_key(data.load_manifest())["bdl", "a0258"]
    rows = [test_take(studio, "a0258", target["text"], reference(target), export=True)]
    frozen = json.loads((SAMPLES/"arctic_fresh_texts/frozen_texts.json").read_text("utf8"))
    for item in frozen["rows"][:6]:
        sid = item["sentence"]
        path = SAMPLES / "arctic_fresh_texts" / "recordings" / f"bdl_{sid}.wav"
        real = _rms_norm(data.active_region(data.read_wav_24k(path)), target_dbfs=-20)
        rows.append(test_take(studio, sid, item["text"], real))
    write_json(OUT/"results.json", {
        "method": "Target-assisted diagnostic. One MFCC/energy/voicing DTW path, with no pitch value in the alignment cost. Transfer F0 on matched voiced frames of the text control before retiming. Retiming interpolates all text controls; no target timbre, excitation or intensity controls are copied. Intensity correlation uses the waveform after rendering, compared at 200 equal fractions of active duration without local realignment. Energy participates in alignment, so its correlation measures fit of the control, not independent prediction. Uniform speed is the matched-duration comparison.",
        "rows": rows,
    })
    for row in rows:
        print(row["sentence"], {k:round(v["energy_corr"],3) for k,v in row["conditions"].items()})


if __name__ == "__main__":
    main()
