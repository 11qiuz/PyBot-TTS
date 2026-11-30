"""Recover natural temporal spectral shape modulation using a fitted reader and text only.

This is an offline ablation. The input envelope is on the synthesis clock (200 Hz).
Waveform evaluation directly uses audit_buzz_baseline.modulation on its 400 Hz clock.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.audit_buzz_baseline import modulation, pcm
from exp_20_pybot_larynx.clone.probe_arctic_buzz_detail import local_metrics
from exp_20_pybot_larynx.clone.probe_arctic_label_bank import OUT as MODEL, LabeledBank, generate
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
from exp_20_pybot_larynx.clone.synthesize_arctic_phone import synthesize
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_20_pybot_larynx.samples.english_buzz_20261127.measure import measures as source_measures
from pybot_webui import engine

OUT = MODEL.parent / "buzz_temporal_followup"
MODES = ("current", "restore50", "restore100", "boost50", "boost100")


def band_shape(env):
    zero_mean = env - env.mean(axis=1, keepdims=True)
    sos = butter(3, [20, 80], btype="bandpass", fs=SR / HOP, output="sos")
    return sosfiltfilt(sos, zero_mean, axis=0, padlen=min(24, len(env) - 1))


def make_conditions(native, current, requested):
    result = {"current": current}
    freq = np.fft.rfftfreq(current.n_fft, 1 / SR)
    spectral_taper = np.interp(freq, [0, 90, 200, 6000, 7000, SR / 2], [0, 0, 1, 1, 0, 0])
    for source in ("restore", "boost"):
        active = [m for m in requested if m.startswith(source)]
        if not active:
            continue
        env = native.log_env - current.log_env if source == "restore" else current.log_env
        delta = band_shape(env) * spectral_taper
        for name in active:
            strength = {"50": 0.5, "100": 1.0}[name.removeprefix(source)]
            modified = current.copy()
            shaped = current.log_env + strength * delta
            modified.log_env = shaped + log_level(current.log_env) - log_level(shaped)
            for field in ("f0_hz", "voiced", "bap"):
                np.testing.assert_array_equal(getattr(modified, field), getattr(current, field))
            np.testing.assert_allclose(log_level(modified.log_env), log_level(current.log_env), atol=1e-8)
            assert modified.n_samples == current.n_samples
            result[name] = modified
    return result


def run(part, sp):
    protocol = load_json(OUT / "protocol.json")
    items = data.by_key(data.load_manifest())
    dev = load_json(MODEL / f"dev_{sp}.json")
    assert dev["evaluate"] == protocol["dev"] and set(dev["train"]).isdisjoint(dev["evaluate"])
    assert set(protocol["test"]).isdisjoint(
        set(protocol["examples"]) | set(data.load_split()["enroll_indices"])
    )
    if part == "dev":
        prefix = "dev"
        modes = MODES
        profile = extract_clone_profile_from_wavs(
            [data.REPO / items[sp, s]["path"] for s in dev["train"][:12]], name=sp, profile_id=sp
        )
    else:
        prefix = "test"
        selection = load_json(OUT / "locked.json")
        modes = (
            list(dict.fromkeys(["current", selection["selected"], selection["closest_alternative"]]))
            if part == "test"
            else MODES
        )
        profile = VoiceCloneProfile.from_json((MODEL / f"{sp}_n200.json").read_text("utf8"))
    bank = LabeledBank.load(MODEL / f"{prefix}_{sp}_bank.npz")
    output_model = PhoneModel.load((MODEL.parent / "arctic_phone_output") / f"{prefix}_{sp}_joint.npz")
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    rows = []
    for sid in protocol[part]:
        item = items[sp, sid]
        clip, onsets, ctrl, settings, spans = capture(studio, profile, item)
        base = _active_slice(clip.samples, None, None)
        start = (base.ctypes.data - clip.samples.ctypes.data) // base.itemsize
        cut = slice(start, start + len(base))
        current = generate(ctrl, spans, None, bank, ["output_energy_shape"], output_model)[
            "output_energy_shape"
        ]
        buffers = {}
        signals = {}
        for mode, params in make_conditions(ctrl, current, modes).items():
            audio = synthesize_larynx_v2(params, **settings)
            engine.soften_mixed_onset_levels(audio, params, onsets)
            signals[mode] = _rms_norm(
                engine.normalize_audio(audio, target_dbfs=clip.params["target_dbfs"])[cut]
            )
            buffers[mode] = engine.encode_wav_bytes(signals[mode])
            if part == "examples":
                (OUT / f"{sp}_{sid}_{mode}.wav").write_bytes(buffers[mode])
        if part != "dev":
            assert buffers["current"] == (MODEL / f"{sp}_{sid}_output_energy_shape.wav").read_bytes()
        # Query reference only after every chosen text-only condition has been synthesized.
        recording = pcm(data.REPO / item["path"])
        real_mod, real_mask = modulation(recording)
        real = reference(item)
        ref_features = mel_frames(real, SR)
        pitch = measured_controls(signals["current"])
        baseline, old_mask = modulation(pcm(io.BytesIO(buffers["current"])))
        metrics = {}
        for mode, wav in signals.items():
            mod, mask = modulation(pcm(io.BytesIO(buffers[mode])))
            shared = old_mask & mask
            assert min(real_mask.sum(), shared.sum()) > 0
            metrics[mode] = dict(
                mel=score(ref_features, wav),
                **local_metrics(wav, pitch),
                flutter=float(np.median(mod[shared])),
                current_matched=float(np.median(baseline[shared])),
                shared_frames=int(shared.sum()),
            )
        metrics["real"] = dict(
            flutter=float(np.median(real_mod[real_mask])), **local_metrics(real, measured_controls(real))
        )
        if part != "dev":
            for name, wave in {**signals, "real": recording}.items():
                measured = source_measures(wave)
                metrics[name].update({key: measured[key] for key in ("rho_high", "v_high")})
        rows.append(dict(sp=sp, sid=sid, text=item["text"], metrics=metrics))
    write_json(OUT / f"{part}_{sp}.json", rows)
    print(part, sp, len(rows), flush=True)


def aggregate(rows):
    names = [m for m in rows[0]["metrics"] if m != "real"]
    out = {}
    for mode in names:

        def row_stats(r):
            v = r["metrics"][mode]
            ref = r["metrics"]["real"]
            old = r["metrics"]["current"]
            result = dict(
                real=ref["flutter"],
                current_matched=v["current_matched"],
                flutter=v["flutter"],
                abs_gain=abs(v["current_matched"] - ref["flutter"]) - abs(v["flutter"] - ref["flutter"]),
                mel=v["mel"],
                mel_change=v["mel"] - old["mel"],
                peak_relief_db=v["peak_relief_db"],
                sharp_error_change=abs(v["peak_relief_db"] - ref["peak_relief_db"])
                - abs(old["peak_relief_db"] - ref["peak_relief_db"]),
                rho_change=v["highband_periodicity"] - old["highband_periodicity"],
            )
            for key in ("rho_high", "v_high"):
                if key in v:
                    result[key] = v[key]
                    result[key + "_real"] = ref[key]
                    result[key + "_abs_error_change"] = abs(v[key] - ref[key]) - abs(old[key] - ref[key])
            return result

        per = [row_stats(r) for r in rows]
        means = {key: float(np.mean([d[key] for d in per])) for key in per[0]}
        means["closer"] = sum(d["abs_gain"] > 0 for d in per)
        ids = sorted({r["sid"] for r in rows})
        rng = np.random.default_rng(20261129)
        clustered = np.array(
            [np.mean([v["abs_gain"] for r, v in zip(rows, per) if r["sid"] == sid]) for sid in ids]
        )
        indices = rng.integers(len(ids), size=(8000, len(ids)))
        means["gain_ci95"] = np.quantile(clustered[indices].mean(1), [0.025, 0.975]).tolist()
        out[mode] = means
    return out


def aggregate_part(part):
    return aggregate(sum([load_json(OUT / f"{part}_{sp}.json") for sp in data.SPEAKERS], []))


def synthesize_text(text, speaker, mode):
    """Apply the selected temporal boost at the normal Studio entry point."""
    if mode not in ("current", "boost50", "boost100"):
        raise ValueError("The fresh-text renderer accepts current, boost50 or boost100")

    class TemporalStudio(engine.LarynxStudioEngine):
        def _render_larynx_v2(self, control, **settings):
            changed = make_conditions(None, control, [mode])[mode]
            return super()._render_larynx_v2(changed, **settings)

    return synthesize(text, speaker, model_dir=MODEL, studio=TemporalStudio())


def lock():
    measures = aggregate_part("dev")
    eligible = [
        m for m, v in measures.items() if v["mel_change"] <= 0.12 and v["sharp_error_change"] <= 0.12
    ]
    ordered = sorted(eligible, key=lambda m: measures[m]["abs_gain"], reverse=True)
    alternatives = [m for m in ordered if m != "current"]
    selected = ordered[0]
    write_json(
        OUT / "locked.json",
        dict(
            selected=selected,
            closest_alternative=alternatives[0] if alternatives else "current",
            eligible=eligible,
            dev=measures,
        ),
    )
    print("Frozen", selected, measures, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("part", choices=["dev", "lock", "test", "examples", "summary", "render"])
    ap.add_argument("--speaker", choices=data.SPEAKERS)
    ap.add_argument("--mode", choices=["current", "boost50", "boost100"])
    ap.add_argument("--text")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    if args.part == "render":
        if not (args.speaker and args.mode and args.text and args.output):
            ap.error("render requires --speaker, --mode, --text and --output")
        wav = synthesize_text(args.text, args.speaker, args.mode)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(wav)
    elif args.part == "lock":
        lock()
    elif args.part == "summary":
        write_json(OUT / "summary.json", {s: aggregate_part(s) for s in ("dev", "test", "examples")})
    else:
        run(args.part, args.speaker)
