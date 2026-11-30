"""Move voiced high-band aperiodicity toward the native speaker's measured periodicity.

Run from repository root with python -m exp_20_pybot_larynx.clone.probe_zh_buzz_followup.
Held-out recordings are opened only after all candidates for that sentence have been rendered.
"""

from __future__ import annotations

import json
import numpy as np
from scipy.signal import butter, sosfiltfilt

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_v5_eval.metrics import compute_spectral_distances
from exp_20_pybot_larynx.acoustics.knowledge import get_splits, load_v15_index_cached
from exp_20_pybot_larynx.clone import probe_zh_control_calibration as calibration
from exp_20_pybot_larynx.clone import probe_zh_spectral_calibration as eq
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import write_listening_wavs
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.clone.synthesize_native_zh import NativeMandarinRenderer
from exp_20_pybot_larynx.larynx.synth import BAND_CENTERS_6
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from pybot_webui import engine

OUT = EXP_DIR / "samples" / "zh_buzz_followup"
BANDS = {"low": (120, 1400), "mid": (1500, 3300), "high": (3400, 6200)}
FILTERS = {
    k: butter(4, b, btype="bandpass", fs=SR, output="sos") for k, b in BANDS.items()
}
STRENGTHS = (-0.35, -0.18, 0.0, 0.18, 0.35, 0.55)
HIGH_WEIGHT = np.clip((np.asarray(BAND_CENTERS_6) - 1600) / 2600, 0, 1)


def periodicity(wav):
    """Energy-normalized band correlation at the independently measured low-band period."""
    frame_size, step = 1200, 240

    def frame(y):
        return np.lib.stride_tricks.sliding_window_view(y, frame_size)[::step]

    frames = {k: frame(sosfiltfilt(filter_, wav)) for k, filter_ in FILTERS.items()}
    energy = np.mean(frame(wav) ** 2, axis=1)
    mask = energy > 0.015 * energy.max()
    signal = frames["low"]
    periods = np.arange(SR // 430, SR // 110 + 1)

    def normcorr(a, b):
        return np.sum(a * b, axis=1) / np.sqrt(
            np.maximum(1.0e-25, np.sum(a * a, axis=1) * np.sum(b * b, axis=1))
        )

    corr = np.stack(
        [normcorr(signal[:, :-lag], signal[:, lag:]) for lag in periods], axis=1
    )
    peaks = np.zeros_like(corr, dtype=bool)
    peaks[:, 1:-1] = (corr[:, 1:-1] >= corr[:, :-2]) & (corr[:, 1:-1] > corr[:, 2:])
    peaks &= corr >= np.maximum(0.67, 0.92 * corr.max(axis=1, keepdims=True))
    mask &= np.any(peaks, axis=1)
    period = periods[peaks.argmax(1)]
    if mask.sum() < 3:
        raise ValueError("Insufficient periodic frames")
    tracks = {}
    for band, f in frames.items():
        rows = f[mask]
        lags = period[mask]
        # +/- 1 sample tolerates rounding of the low-band estimate at the higher harmonics.
        corrs = np.zeros((len(rows), 3))
        for j, offset in enumerate((-1, 0, 1)):
            for lag in np.unique(lags):
                use = lags == lag
                n = int(lag + offset)
                corrs[use, j] = normcorr(rows[use, :-n], rows[use, n:])
        a = corrs.max(axis=1)
        tracks[band + "_q50"] = float(np.median(a))
        tracks[band + "_q80"] = float(np.quantile(a, 0.80))
    high_power = np.mean(frames["high"][mask] ** 2, axis=1)
    low_power = np.mean(frames["low"][mask] ** 2, axis=1)
    tracks["high_low_db"] = float(
        np.median(
            10
            * np.log10(np.maximum(high_power, 1.0e-18) / np.maximum(low_power, 1.0e-18))
        )
    )
    tracks["active_periodic_n"] = int(mask.sum())
    return tracks


def shift_source(control, strength):
    result = control.copy()
    use = result.voiced & (result.f0_hz > 50)
    p = result.bap[use].copy()
    change = strength * HIGH_WEIGHT
    p += np.maximum(change, 0) * (1 - p) + np.minimum(change, 0) * p
    result.bap[use] = p
    return result


def label(strength):
    return "current" if strength == 0 else f"ap_{strength:+.2f}"


def evaluate(studio, frozen, ids, meta, strengths, save_ids):
    rows = []
    for uid in ids:
        text = meta[uid]["text"]
        dry, ctrl, kw = calibration.capture(studio, uid, text)
        corrected = calibration.change_controls(
            ctrl, calibration.correction(ctrl, frozen._source), *frozen._source_gains
        )
        waves = {"studio": dry}
        for strength in strengths:
            edited = shift_source(corrected, strength) if strength else corrected
            raw = synthesize_larynx_v2(edited, **kw)
            waves[label(strength)] = eq.apply_calibration(
                engine.normalize_audio(raw),
                frozen._eq,
                mode="local",
                strength=frozen._eq_gain,
            )
        real = eq._rms_norm(
            eq._active_slice(
                eq.read_bznsyp_wav_24k(
                    EXP_DIR.parent / "legacy" / meta[uid]["wav_path"]
                ),
                None,
                None,
            ),
            target_dbfs=-20,
        )
        waves = {
            k: eq._rms_norm(eq._active_slice(w, None, None), target_dbfs=-20)
            for k, w in waves.items()
        }
        waves["real"] = real
        waves["c0"] = eq._rms_norm(
            synthesize_larynx_v2(
                measured_controls(real),
                **{**kw, "uv_level_boost_db": 0.0, "subharm_strength": 0.0},
            ),
            target_dbfs=-20,
        )
        obs = {k: periodicity(w) for k, w in waves.items()}
        for k, w in waves.items():
            obs[k]["mel_lsd_db"] = (
                compute_spectral_distances(real, w, sr=SR)["mel_lsd_db"]
                if k != "real"
                else 0.0
            )
        rows.append(dict(uid=uid, text=text, observed=obs))
        if uid in save_ids:
            write_listening_wavs(OUT, uid, waves)
        print(uid, {k: round(a["high_q50"], 2) for k, a in obs.items()}, flush=True)
    return rows


def summarize(rows):
    summary = {}
    for k in rows[0]["observed"]:
        obs = [r["observed"][k] for r in rows]
        real = [r["observed"]["real"] for r in rows]
        high = np.array([[a["high_q50"], a["high_q80"]] for a in obs])
        ref = np.array([[a["high_q50"], a["high_q80"]] for a in real])
        summary[k] = {
            field: float(np.mean([a[field] for a in obs])) for field in obs[0]
        }
        summary[k]["high_error"] = float(abs(high - ref).mean())
    return summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _, dev, held = get_splits()
    test = list(
        dict.fromkeys(
            [
                *held[:2],
                *[
                    held[j]
                    for j in np.linspace(2, len(held) - 1, 8).round().astype(int)
                ],
            ]
        )
    )
    selected_dev = [
        dev[j] for j in np.linspace(0, len(dev) - 1, 12).round().astype(int)
    ]
    assert len(set(test)) == 10 and not set(test) & set(selected_dev)
    corpus = load_v15_index_cached()
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    frozen = NativeMandarinRenderer()
    devrows = evaluate(
        studio, frozen, selected_dev, corpus["train_utt_metas"], STRENGTHS, set()
    )
    summary = summarize(devrows)
    choices = [
        s
        for s in STRENGTHS
        if summary[label(s)]["mel_lsd_db"] <= summary["current"]["mel_lsd_db"] + 0.10
    ]
    win = min(choices, key=lambda s: summary[label(s)]["high_error"])
    lock = dict(
        dev_ids=selected_dev,
        test_ids=test,
        dev_summary=summary,
        dev_rows=devrows,
        selected=win,
        method="Only voiced BAP controls change; signed blend toward 0/1 above 1.6 kHz, full weight by 4.2 kHz. Select minimum average absolute error of per-sentence high-band median and 80th-percentile periodicity relative to real, with maximum +0.10 dB DEV Mel-LSD.",
    )
    (OUT / "dev_lock.json").write_text(
        json.dumps(lock, indent=2, ensure_ascii=False), "utf8"
    )
    print(
        "selected",
        win,
        {
            k: (round(v["high_error"], 3), round(v["mel_lsd_db"], 2))
            for k, v in summary.items()
        },
        flush=True,
    )
    rows = evaluate(
        studio,
        frozen,
        test,
        corpus["held_utt_metas"],
        list(dict.fromkeys((0.0, win))),
        set(test[:2]),
    )
    result = dict(**lock, test_summary=summarize(rows), test_rows=rows)
    (OUT / "results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), "utf8"
    )


if __name__ == "__main__":
    main()
