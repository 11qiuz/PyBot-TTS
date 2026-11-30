"""Change excitation alone on the frozen English calibration, with enrollment-only selection."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

from exp_20_pybot_larynx import EXP_DIR, HOP, SR
from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames, score
from exp_20_pybot_larynx.clone.synthesize_arctic_phone import synthesize
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.larynx.synth import BAND_CENTERS_6
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v15_bznsyp_tts.index_bznsyp_v15 import _fast_mfcc_and_f0_24k
from pybot_webui import engine


OUTPUT = EXP_DIR / "samples" / "buzz_source_followup"
FRESH = EXP_DIR / "samples" / "arctic_fresh_texts"
LISTEN = ("a0258", "b0016")
CASES = (
    "current", "hf_noise_plus6", "hf_noise_minus6", "jitter_x2", "jitter_x0",
    "lf_phase", "half_dispersion", "noise_unmodulated",
)


class Capture(engine.LarynxStudioEngine):
    def _render_larynx_v2(self, control, **settings):
        self.control, self.settings = control.copy(), settings
        self.raw = super()._render_larynx_v2(control, **settings)
        return self.raw


class FrozenSource(engine.LarynxStudioEngine):
    """Use the development-selected source settings on a single ordinary text render."""
    def __init__(self):
        super().__init__()
        self.case = json.loads((OUTPUT / "locked.json").read_text("utf8"))["selected"]
        if self.case not in CASES:
            raise ValueError(f"Unknown excitation setting {self.case!r}")

    def _render_larynx_v2(self, control, **settings):
        if self.case == "current":
            return super()._render_larynx_v2(control, **settings)
        return source(control, settings, self.case)


def synthesize_with_source(text, speaker, studio=None):
    """Return mono 24 kHz PCM16 WAV. Requires frozen source settings and reader banks."""
    return synthesize(text, speaker, studio=studio if studio is not None else FrozenSource())


def source(control, settings, case):
    out = control.copy()
    kw = dict(settings)
    if case.startswith("hf_noise_"):
        # Adjust the noise/harmonic amplitude ratio while preserving sum power.
        direction = 1 if case.endswith("plus6") else -1
        weights = np.clip((BAND_CENTERS_6 - 1200) / 1800, 0, 1)
        ap = out.bap[out.voiced]
        gain = 10 ** (direction * 6 * weights / 20)
        out.bap[out.voiced] = gain * ap / np.sqrt(1 - ap**2 + (ap * gain)**2)
    elif case.startswith("jitter_x"):
        out.jitter_frac = np.clip(out.jitter_frac * int(case[-1]), 0, 0.12)
    elif case == "lf_phase":
        kw["coh_mix"] = 0.0
    elif case == "half_dispersion":
        kw["disp_strength"] = 2.4
    elif case == "noise_unmodulated":
        kw["ap_glottal_mod"] = 0.0
    else:
        raise ValueError(case)
    for name in ("log_env", "f0_hz", "voiced", "rd", "glottal_tilt_db_per_oct", "shimmer_frac"):
        assert np.array_equal(getattr(out, name), getattr(control, name)), name
    assert out.n_samples == control.n_samples
    return synthesize_larynx_v2(out, **kw)


def landmarks(wave):
    stats = _fast_mfcc_and_f0_24k(wave)
    f0, active = stats["f0_hz"], stats["voiced"]
    active = active & (stats["p_db"] >= np.percentile(stats["p_db"], 95) - 24)
    # 60 ms Hann windows spanning only sustained voiced speech, centered every 15 ms.
    ids = np.arange(6, len(f0) - 6, 3)
    ids = ids[np.all(active[ids[:, None] + np.arange(-5, 6)], axis=1)]
    if len(ids) < 3:
        raise ValueError("Insufficient sustained voiced frames")
    return ids * HOP, f0[ids]


def periodicity(wave, marks):
    centers, f0 = marks
    width = 1440
    indices = np.clip(centers[:, None] + np.arange(-width//2, width//2), 0, len(wave) - 1)
    frames = wave[indices] * np.hanning(width)
    powers = np.abs(np.fft.rfft(frames, n=4096))**2
    hz = np.fft.rfftfreq(4096, 1 / SR)
    # Equal widths at harmonic centers and halfway between centers.
    folded = np.abs((hz[None, :] / f0[:, None] + .5) % 1 - .5)
    def db(power):
        return 10 * np.log10(np.maximum(power, 1e-18))

    summary = {}
    for name, low, high in (("lo", 120, 1400), ("mid", 1500, 3000), ("hi", 3000, 6000)):
        chosen = (hz >= low) & (hz < high)
        power = powers[:, chosen]
        harmonic, gap = folded[:, chosen] <= .20, folded[:, chosen] >= .30
        contrast = db((power * harmonic).sum(1) / harmonic.sum(1)) - db((power * gap).sum(1) / gap.sum(1))
        summary[name + "_contrast"] = float(np.median(contrast))
    high = powers[:, (hz >= 3000) & (hz < 6000)].sum(1)
    low = powers[:, (hz >= 120) & (hz < 1500)].sum(1)
    summary["hi_low_energy"] = float(np.median(db(high) - db(low)))
    return summary


def normalized_pair(current, variant):
    waves = [w / np.sqrt(np.mean(w*w)) for w in (current, variant)]
    gain = min(10 ** (-22/20), 0.9 / max(np.max(np.abs(w)) for w in waves))
    return [w * gain for w in waves]


def modulation(wave, marks):
    # Relative depth of the high-band amplitude envelope at the glottal frequency.
    band = sosfiltfilt(butter(4, (3000, 6000), fs=SR, btype="bandpass", output="sos"), wave)
    amplitude = np.abs(hilbert(band))
    centers, f0 = marks
    offsets = np.arange(-720, 720)
    window = np.hanning(len(offsets))
    frames = amplitude[np.clip(centers[:, None] + offsets, 0, len(wave) - 1)]
    carrier = np.exp((-2j * np.pi / SR) * f0[:, None] * offsets)
    dc = np.sum(frames * window, axis=1)
    coherent = np.abs(np.sum(frames * window * carrier, axis=1))
    depth = 2 * coherent / np.maximum(dc, 1e-12)
    return float(np.median(depth))


def measure_modulation():
    report = json.loads((OUTPUT / "test.json").read_text("utf8"))
    items = data.by_key(data.load_manifest())
    rows = []
    for trial in report["rows"]:
        sp, sid = trial["speaker"], trial["sid"]
        ref_path = (data.REPO / items[sp, sid]["path"] if sid in LISTEN
                    else FRESH / "recordings" / f"{sp}_{sid}.wav")
        ref = _active_slice(data.read_wav_24k(ref_path), None, None)
        current, changed = [data.read_wav_24k(OUTPUT / f"{sp}_{sid}_{label}.wav")
                            for label in ("current", "source")]
        marks = landmarks(current)
        levels = [np.sqrt(np.mean(w.astype(float)**2)) for w in (current, changed)]
        rows.append({"speaker": sp, "sid": sid, "split": trial["split"],
                     "matched_rms_diff_db": float(20 * np.log10(levels[0] / levels[1])),
                     "paired_wave_diff_db": float(20 * np.log10(np.sqrt(np.mean((current-changed)**2))/levels[0])),
                     "current": modulation(current, marks), "source": modulation(changed, marks),
                     "real": modulation(ref, landmarks(ref))})
    summary = {}
    for group in ("previous_listening", "fresh"):
        subset = [r for r in rows if r["split"] == group]
        levels = {key: np.array([r[key] for r in subset]) for key in ("current", "source", "real")}
        summary[group] = {"means": {k: float(v.mean()) for k, v in levels.items()},
                          "mae": {k: float(np.mean(np.abs(v - levels["real"]))) for k, v in levels.items()},
                          "max_abs_rms_match_error_db": max(abs(r["matched_rms_diff_db"]) for r in subset),
                          "mean_paired_wave_diff_db": float(np.mean([r["paired_wave_diff_db"] for r in subset]))}
    write("pulse_modulation.json", {"summary": summary, "rows": rows})
    print(summary, flush=True)


def measure(studio, speaker, row, ref_path, cases, save=False):
    # Complete text render before opening the independent recording.
    base_bytes = synthesize(row["text"], speaker, studio=studio)
    base = engine.normalize_audio(studio.raw, target_dbfs=-18.0)
    assert base_bytes == engine.encode_wav_bytes(base)
    active = _active_slice(base, None, None)
    start = (active.ctypes.data - base.ctypes.data) // base.itemsize
    cut = slice(start, start + len(active))
    marks = landmarks(base)
    waves = {"current": base}
    for case in cases:
        if case != "current":
            waves[case] = source(studio.control, studio.settings, case)
            assert waves[case].shape == base.shape
    reference = _rms_norm(_active_slice(data.read_wav_24k(ref_path), None, None))
    reference_marks = landmarks(reference)
    ref_mel = mel_frames(reference, SR)
    scores = {}
    for case, wave in waves.items():
        scores[case] = periodicity(wave, marks)
        scores[case]["mel"] = score(ref_mel, _rms_norm(wave[cut]))
    if save:
        label = cases[-1]
        pair = normalized_pair(active, waves[label][cut])
        for name, wave in zip(("current", "source"), pair):
            (OUTPUT / f"{speaker}_{row['sentence']}_{name}.wav").write_bytes(engine.encode_wav_bytes(wave))
    return {"speaker": speaker, "sid": row["sentence"], "text": row["text"], "scores": scores,
            "reference": periodicity(reference, reference_marks), "periodicity_frames": len(marks[0]),
            "source_controls": {"jitter_median": float(np.median(studio.control.jitter_frac[studio.control.voiced])),
                                "bap_median": np.median(studio.control.bap[studio.control.voiced], axis=0).tolist()},
            "cut": [int(cut.start), int(cut.stop)]}


def summarize(rows, cases):
    out = {}
    for case in cases:
        errors = {}
        for key in ("lo_contrast", "mid_contrast", "hi_contrast", "hi_low_energy"):
            signed = np.asarray([r["scores"][case][key] - r["reference"][key] for r in rows])
            errors[key] = {"signed": float(np.mean(signed)), "mae": float(np.mean(np.abs(signed)))}
        errors["mel"] = float(np.mean([r["scores"][case]["mel"] for r in rows]))
        out[case] = errors
    return out


def write(name, obj):
    (OUTPUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", "utf8")


def run(phase):
    OUTPUT.mkdir(exist_ok=True, parents=True)
    items = data.by_key(data.load_manifest())
    enrollment = data.load_split()["enroll_indices"]
    dev = sorted(enrollment, key=lambda s: hashlib.sha256(("source-followup-1" + s).encode()).digest())[:10]
    assert not set(dev) & set(LISTEN)
    studio = Capture()
    studio.ensure_ready()
    measured = []
    if phase == "dev":
        for speaker in data.SPEAKERS:
            for sid in dev:
                row = items[speaker, sid]
                measured.append(measure(studio, speaker, row, data.REPO / row["path"], CASES))
                print(speaker, sid, flush=True)
        scores = summarize(measured, CASES)
        base = scores["current"]
        eligible = [case for case in CASES if scores[case]["mel"] <= base["mel"] + 0.15 and
                    scores[case]["hi_low_energy"]["mae"] <= base["hi_low_energy"]["mae"] + 0.40]
        selected = min(eligible, key=lambda case: sum(scores[case][b]["mae"] for b in ("mid_contrast", "hi_contrast")))
        write("dev.json", {"ids": dev, "scores": scores, "rows": measured})
        write("locked.json", {"selected": selected, "eligible": eligible, "dev_ids": dev,
                              "criterion": "Minimum sum of 1.5-3 and 3-6 kHz harmonic-gap contrast MAEs; allow +0.15 dB Mel and +0.40 dB high/low energy MAE."})
        print("selected", selected, scores, flush=True)
        return
    selected = json.loads((OUTPUT / "locked.json").read_text("utf8"))["selected"]
    cases = ["current", selected]
    fresh = json.loads((FRESH / "frozen_texts.json").read_text("utf8"))["rows"]
    for speaker in data.SPEAKERS:
        for row in [items[speaker, k] for k in LISTEN] + fresh:
            sid = row["sentence"]
            path = data.REPO / row["path"] if sid in LISTEN else FRESH / "recordings" / f"{speaker}_{sid}.wav"
            assert sid not in dev
            result = measure(studio, speaker, row, path, cases, save=True)
            result["split"] = "previous_listening" if sid in LISTEN else "fresh"
            measured.append(result)
            print(speaker, sid, flush=True)
    out = {group: summarize([r for r in measured if r["split"] == group], cases)
           for group in ("previous_listening", "fresh")}
    write("test.json", {"selected": selected, "scores": out, "rows": measured})
    print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["dev", "test", "render", "check-modulation"])
    parser.add_argument("--text")
    parser.add_argument("--speaker", choices=data.SPEAKERS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.phase == "render":
        if not args.text or not args.speaker or not args.output:
            parser.error("render requires --text, --speaker and --output")
        blob = synthesize_with_source(args.text, args.speaker)
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_bytes(blob)
    elif args.phase == "check-modulation":
        measure_modulation()
    else:
        run(args.phase)
