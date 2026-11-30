"""Test local spectral detail with the fitted Arctic readers' clock and excitation held fixed.

The label bank and output model were trained on enrollment recordings only. Development
uses its separate 96-sentence model, 12-sentence profile and eight enrollment prompts.
Examples are rendered after the joint two-reader development lock.
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.signal import butter, sosfiltfilt

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.probe_arctic_label_bank import (
    OUT as MODEL,
    PHASE,
    LabeledBank,
    frame_features,
    generate,
    interp_rows,
    sample,
)
from exp_20_pybot_larynx.clone.probe_arctic_phone import PhoneModel, capture
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import (
    load_json,
    mel_frames,
    reference,
    score,
    write_json,
)
from exp_20_pybot_larynx.clone.probe_english_envelope import log_level
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile, extract_clone_profile_from_wavs
from exp_20_pybot_larynx.clone.render_bilingual_id import render_c0
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from pybot_webui import engine

OUT = MODEL.parent / "buzz_detail_followup"
MODES = ("current", "native50", "native100", "token50", "token100")
EXAMPLES = ("a0258", "b0016")


def detail(env):
    # At 24 kHz, orders 18-80 describe features with widths on the order of 150-670 Hz.
    cep = log_env_to_cep(env, n_cep=80)
    cep *= np.clip((np.arange(80) - 13) / 7, 0, 1)
    return cep_to_log_env(cep, n_bins=env.shape[1])


def token_detail(ctrl, spans, bank):
    """Predict from the two closest contextual enrollment tokens to preserve within-phone peaks."""
    out = detail(ctrl.log_env)
    for i, span in enumerate(spans):
        cats, duration = frame_features(spans, ctrl, i)
        available = bank.by_phone.get(cats[0])
        if available is None or span.end <= span.start:
            continue
        contexts, lengths, signatures, targets = available
        shape = sample(ctrl, (span.start, span.end), PHASE)[0]
        signature = log_env_to_cep(shape, n_cep=12)[:, 1:]
        cost = np.mean(np.abs(signatures - signature[None, :, :]), axis=(1, 2)) / 3
        cost += (
            0.85 * (contexts[:, 1] != cats[1])
            + 0.85 * (contexts[:, 2] != cats[2])
            + 0.5 * abs(lengths - duration)
        )
        ix = np.argsort(cost, kind="stable")[:2]
        weights = np.exp(-1.5 * (cost[ix] - cost[ix].min()))
        curve = np.average(targets[ix, :, :80], axis=0, weights=weights)
        n = span.end - span.start
        local = interp_rows(curve, (np.arange(n) + 0.5) * len(PHASE) / n - 0.5)
        local *= np.clip((np.arange(80) - 13) / 7, 0, 1)
        out[span.start : span.end] = cep_to_log_env(local, n_bins=out.shape[1])
    return out


def candidates(ctrl, spans, output, bank):
    current = generate(ctrl, spans, None, bank, ["output_energy_shape"], output)["output_energy_shape"]
    original = detail(current.log_env)
    active = np.zeros(len(ctrl.voiced), bool)
    for span in spans:
        active[span.start : span.end] = True
    # Only the calibrated detail shape changes, with frequency tapers and per-frame filter RMS restored.
    freq = np.fft.rfftfreq(ctrl.n_fft, 1 / SR)
    taper = np.interp(freq, [0, 160, 300, 5700, 6500, SR / 2], [0, 0, 1, 1, 0, 0])
    result = {"current": current}
    for source, donor in [("native", detail(ctrl.log_env)), ("token", token_detail(ctrl, spans, bank))]:
        delta = np.clip(donor[active] - original[active], -0.9, 0.9) * taper
        for strength in (0.5, 1.0):
            cand = current.copy()
            env = cand.log_env[active] + strength * delta
            cand.log_env[active] = env + log_level(current.log_env[active]) - log_level(env)
            for field in ("voiced", "f0_hz", "bap"):
                np.testing.assert_array_equal(getattr(current, field), getattr(cand, field))
            np.testing.assert_allclose(log_level(current.log_env), log_level(cand.log_env), atol=1e-8)
            result[f"{source}{int(100 * strength)}"] = cand
    return result


def local_metrics(wav, pitch_track):
    env = measured_controls(wav).log_env
    n = min(len(env), len(pitch_track.voiced))
    hz = pitch_track.f0_hz[:n]
    framed = np.lib.stride_tricks.sliding_window_view(np.pad(wav, (480, 480)), 960)[::HOP][:n]
    rms = np.sqrt(np.mean(framed**2, axis=1))
    mask = pitch_track.voiced[: len(framed)] & (hz[: len(framed)] > 55) & (rms > np.max(rms) * 0.10)
    ids = np.flatnonzero(mask)[::2]
    if len(ids) < 5:
        raise ValueError("Too few energized voiced windows")
    freq = np.linspace(0, SR / 2, env.shape[1])
    band = (freq >= 500) & (freq <= 5000)
    # Cepstral order 14-79 measures resonant-envelope relief, distinct from harmonic lines.
    sharp = np.sqrt(np.mean(detail(env[ids])[:, band] ** 2, axis=1)) * 20 / np.log(10)
    filt = sosfiltfilt(butter(4, [2000, 5500], btype="bandpass", fs=SR, output="sos"), wav)
    high = np.lib.stride_tricks.sliding_window_view(np.pad(filt, (480, 480)), 960)[::HOP]
    strengths = []
    for i in ids:
        frame = high[i]
        lag = round(SR / hz[i])
        corrs = []
        for k in (lag - 1, lag, lag + 1):
            left, right = frame[k:], frame[:-k]
            corrs.append(left @ right / max(1e-12, np.linalg.norm(left) * np.linalg.norm(right)))
        strengths.append(max(corrs))
    return dict(peak_relief_db=float(np.median(sharp)), highband_periodicity=float(np.median(strengths)))


def run(part, sp):
    items = data.by_key(data.load_manifest())
    split = data.load_split()
    dev = load_json(MODEL / f"dev_{sp}.json")
    prefix = "dev" if part == "dev" else "test"
    assert set(dev["train"]).isdisjoint(dev["evaluate"]) and set(EXAMPLES).issubset(split["test_indices"])
    if part == "dev":
        ids = dev["evaluate"]
        prof = extract_clone_profile_from_wavs(
            [data.REPO / items[sp, sid]["path"] for sid in dev["train"][:12]], name=sp, profile_id=sp
        )
    else:
        load_json(OUT / "lock.json")
        ids = (
            EXAMPLES
            if part == "examples"
            else np.random.default_rng(1134)
            .choice(sorted(set(split["test_indices"]) - set(EXAMPLES)), size=4, replace=False)
            .tolist()
        )
        prof = VoiceCloneProfile.from_json((MODEL / f"{sp}_n200.json").read_text("utf8"))
    bank = LabeledBank.load(MODEL / f"{prefix}_{sp}_bank.npz")
    output = PhoneModel.load((MODEL.parent / "arctic_phone_output") / f"{prefix}_{sp}_joint.npz")
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    rows = []
    OUT.mkdir(parents=True, exist_ok=True)
    for sid in ids:
        item = items[sp, sid]
        clip, onsets, ctrl, kwargs, spans = capture(studio, prof, item)
        base = _active_slice(clip.samples, None, None)
        start = (base.ctypes.data - clip.samples.ctypes.data) // base.itemsize
        cut = slice(start, start + len(base))
        waves = {}
        for mode, changed in candidates(ctrl, spans, output, bank).items():
            wav = synthesize_larynx_v2(changed, **kwargs)
            engine.soften_mixed_onset_levels(wav, changed, onsets)
            waves[mode] = _rms_norm(
                engine.normalize_audio(wav, target_dbfs=clip.params["target_dbfs"])[cut]
            )
        # Test reference and oracle are read strictly after rendering every text-derived condition.
        waves["real"] = reference(item)
        if part != "dev":
            waves["c0"] = _rms_norm(
                data.active_region(
                    data.read_wav_24k(data.OUT / "renders" / "c0" / "n200" / f"{sp}_{sid}.wav")
                )
            )
            assert (MODEL / f"{sp}_{sid}_output_energy_shape.wav").read_bytes() == engine.encode_wav_bytes(
                waves["current"]
            )
            if part == "examples":
                for mode, w in waves.items():
                    (OUT / f"{sp}_{sid}_{mode}.wav").write_bytes(engine.encode_wav_bytes(w))
        else:
            waves["c0"] = _rms_norm(render_c0(waves["real"], 123))
        mel = mel_frames(waves["real"], SR)
        pitch = measured_controls(waves["current"])
        metrics = {}
        for mode, w in waves.items():
            clock = pitch if mode in MODES else measured_controls(w)
            metrics[mode] = dict(mel_db=score(mel, w), **local_metrics(w, clock))
        rows.append(dict(speaker=sp, sid=sid, text=item["text"], metrics=metrics))
    write_json(OUT / f"{part}_{sp}.json", rows)
    print(
        part,
        sp,
        {mode: round(np.mean([r["metrics"][mode]["mel_db"] for r in rows]), 3) for mode in MODES},
        flush=True,
    )


def lock():
    rows = sum([load_json(OUT / f"dev_{sp}.json") for sp in data.SPEAKERS], [])
    fields = ["peak_relief_db", "highband_periodicity"]
    scales = {k: max(1e-6, float(np.std([r["metrics"]["real"][k] for r in rows]))) for k in fields}
    d = {
        mode: float(
            np.mean(
                [
                    abs(r["metrics"]["real"][k] - r["metrics"][mode][k]) / scales[k]
                    for r in rows
                    for k in fields
                ]
            )
        )
        for mode in MODES
    }
    mel = {m: np.mean([r["metrics"][m]["mel_db"] for r in rows]) for m in MODES}
    eligible = [m for m in MODES if mel[m] <= mel["current"] + 0.12]
    write_json(
        OUT / "lock.json",
        dict(
            selected=min(eligible, key=d.get),
            nearest_alternative=min([m for m in eligible if m != "current"], key=d.get),
            standardized_error=d,
            mel_db=mel,
            scale=scales,
        ),
    )
    print("Locked", min(eligible, key=d.get), d)


def summarize():
    selected = load_json(OUT / "lock.json")["selected"]
    parts = {}
    for name in ("dev", "examples", "validation"):
        rows = sum([load_json(OUT / f"{name}_{sp}.json") for sp in data.SPEAKERS], [])
        fields = ("mel_db", "peak_relief_db", "highband_periodicity")
        stats = {}
        for mode in (*MODES, "c0", "real"):
            means = {k: float(np.mean([r["metrics"][mode][k] for r in rows])) for k in fields}
            error = {
                k: float(np.mean([abs(r["metrics"][mode][k] - r["metrics"]["real"][k]) for r in rows]))
                for k in fields
            }
            stats[mode] = dict(mean=means, mean_abs_distance_to_recording=error)
        parts[name] = dict(
            texts=[r["sid"] for r in rows if r["speaker"] == data.SPEAKERS[0]], rows=len(rows), modes=stats
        )
    write_json(OUT / "summary.json", dict(selected=selected, splits=parts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["dev", "lock", "examples", "validation", "summary"])
    parser.add_argument("--speaker", choices=data.SPEAKERS)
    args = parser.parse_args()
    if args.part == "lock":
        lock()
    elif args.part == "summary":
        summarize()
    else:
        run(args.part, args.speaker)
