"""Probe a single English frication change on the V8 Studio clone.

Run after verify_studio_pairs with its output directory and a new output directory.
All experimental rendering is scoped to this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import zlib

import numpy as np
from scipy.ndimage import minimum_filter1d
from scipy.signal import butter, sosfiltfilt

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.clone.verify_clone_melcd import REPO_ROOT, _active_slice, _read_wav, _rms_norm
from exp_20_pybot_larynx.clone.verify_studio_pairs import Recording, evaluation_sets
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
from exp_v5_eval.metrics import check_wav_sanity, compute_spectral_distances
from exp_v6_vocoder.vocoder import _extract_f0_padded
from pybot_webui import engine

ANCHOR = "0007"
VALIDATION = {"0012", "0019", "0026", "0033"}
LISTEN = {"rms_0007", "bdl_0007", "clb_0019"}
BANDS = ((120, 1500), (1500, 3500), (3500, 7000))


def restrain_frication(ctrl: LarynxControl) -> LarynxControl:
    """Reduce prominent 3.5–7 kHz noise in unvoiced frames; preserve the voiced trajectory."""
    out = ctrl.copy()
    uv = ~out.voiced
    if not np.any(uv):
        return out
    hz = np.fft.rfftfreq(out.n_fft, 1 / out.sr)
    power = np.exp(2 * out.log_env)
    low = power[:, (hz >= 120) & (hz < 1500)].sum(axis=1)
    high = power[:, (hz >= 3500) & (hz < 7000)].sum(axis=1)
    ratio = 10 * np.log10(np.maximum(high, 1e-20) / np.maximum(low, 1e-20))
    audible = high > 1e-4 * np.max(power.sum(axis=1))
    cut_db = np.where(audible & uv, np.clip(ratio - 4.0, 0.0, 7.0), 0.0)
    up = 0.5 - 0.5 * np.cos(np.pi * np.clip((hz - 2600) / 1600, 0, 1))
    down = 0.5 + 0.5 * np.cos(np.pi * np.clip((hz - 6800) / 1400, 0, 1))
    out.log_env -= (np.log(10) / 20) * cut_db[:, None] * (up * down)[None, :]
    return out


def band_power(y: np.ndarray) -> np.ndarray:
    """25 ms centered Hann-weighted band power every 5 ms."""
    pad = np.pad(y, 480)
    centers = 480 + np.arange(0, len(y), HOP)
    window = np.hanning(600)
    powers = []
    for edges in BANDS:
        sos = butter(4, edges, btype="bandpass", fs=SR, output="sos")
        signal = sosfiltfilt(sos, pad)
        frames = np.lib.stride_tricks.sliding_window_view(signal, 600)[centers - 300]
        powers.append((frames * frames) @ (window / window.sum()))
    return np.array(powers)


def masks(y: np.ndarray, powers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pad = np.pad(y, 480)
    n = powers.shape[1]
    _, voiced = _extract_f0_padded(pad, n, 480, sr=SR, hop=HOP, win_len=960)
    total = powers.sum(axis=0)
    active = total > total.max() * 0.001
    return tuple(
        minimum_filter1d(x.astype(int), size=7, mode="constant").astype(bool) & active
        for x in (voiced, ~voiced)
    )


def summarize(powers, voiced, unvoiced):
    db = 10 * np.log10(np.maximum(powers, 1e-15))
    # Some sentences have no sufficiently long active unvoiced interval.
    def median(values):
        return float(np.median(values)) if values.size else None

    voiced_low = median(db[0, voiced])
    return {
        "n_voiced": int(voiced.sum()), "n_unvoiced": int(unvoiced.sum()),
        "uv_high_over_low_db": median(db[2, unvoiced] - db[0, unvoiced]),
        "uv_high_over_mid_db": median(db[2, unvoiced] - db[1, unvoiced]),
        "uv_high_vs_voiced_low_db": median(db[2, unvoiced] - voiced_low) if voiced_low is not None else None,
        "voiced_high_over_low_db": median(db[2, voiced] - db[0, voiced]),
    }


def preview_ranges(wav, voiced, unvoiced):
    result = {}
    for label, mask in (("voiced", voiced), ("frication", unvoiced)):
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        if not edges.size:
            continue
        start, end = max(edges.reshape(-1, 2), key=lambda x: x[1] - x[0])
        # Context around the consonant makes it easier to recognize within the word.
        margin = 0.1 if label == "frication" else 0.0
        center = (start + end) * HOP / (2 * SR)
        half = min(0.18, (end - start) * HOP / (2 * SR)) + margin
        result[label] = [round(max(0.0, center-half), 3), round(min(len(wav)/SR, center+half), 3)]
    return result


def matched_levels(samples, reference):
    denom = np.linalg.norm(samples)
    if not denom or len(samples) != len(reference):
        raise ValueError("A/B time axis or level is invalid")
    out = samples * (np.linalg.norm(reference) / denom)
    if np.max(np.abs(out)) >= 0.9998:
        raise ValueError("RMS match would clip")
    return out


def groups():
    for lang, speaker, prompts, targets in evaluation_sets(False):
        if lang == "en":
            chosen = [r for r in targets if r.uid.rsplit("_", 1)[1] in {ANCHOR, *VALIDATION}]
            if len(chosen) != 5:
                raise ValueError(f"Missing fixed English targets for {speaker}")
            yield "arctic", speaker, prompts, chosen

    data = REPO_ROOT / "exp_20_pybot_larynx/crossling_data/ljspeech_s11/manifest.json"
    rows = json.loads(data.read_text(encoding="utf-8"))["utterances"]
    def recordings(split, count):
        chosen = sorted((r for r in rows if r["split"] == split), key=lambda r: r["id"])[:count]
        return [Recording(r["id"], r["text"], REPO_ROOT / r["wav_path"]) for r in chosen]
    yield "ljspeech", "ljspeech", recordings("train", 3), recordings("heldout", 4)


def assess(paired_dir: Path, out_dir: Path):
    previous = json.loads((paired_dir / "studio_pairs.json").read_text(encoding="utf-8"))
    originals = {r["id"]: r for r in previous["rows"] if r["lang"] == "en"}
    studio = engine.LarynxStudioEngine()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, enrollment = [], {}
    for corpus, speaker, prompts, targets in groups():
        enrollment[speaker] = [r.uid for r in prompts]
        if corpus == "arctic" and enrollment[speaker] != previous["prompt_ids"][speaker]:
            raise ValueError(f"Enrollment changed for {speaker}")
        if {r.text.strip().casefold() for r in prompts} & {r.text.strip().casefold() for r in targets}:
            raise ValueError("Enrollment transcript repeated in targets")
        profile = studio.extract_and_save_clone_profile(
            speaker, [r.path.read_bytes() for r in prompts], profile_id=f"paired_{speaker}", save_to_disk=False,
        )
        for target in targets:
            seed = zlib.crc32(target.text.encode("utf-8")) % 1000000
            params = {"clone_profile_id": profile.profile_id, "seed": seed, "imitation_strength": 0.90}
            ref = _rms_norm(_active_slice(_read_wav(target.path), None, None), target_dbfs=-20)
            original = studio.synthesize_segment(target.text, params, clip_id=target.uid, clone_ceiling="release")
            active = _active_slice(original.samples, None, None)
            # _active_slice is a view. Use the exact same endpoints on both synthesized utterances.
            offset = (active.ctypes.data - original.samples.ctypes.data) // original.samples.itemsize
            release = _rms_norm(active, target_dbfs=-20)
            pcm = engine.encode_wav_bytes(release)
            sha = hashlib.sha256(pcm).hexdigest()
            if corpus == "arctic" and sha != originals[target.uid]["release"]["sha256"]:
                raise ValueError(f"V8 render changed for {target.uid}")

            vocoder_args = {}
            def render(ctrl, **kwargs):
                vocoder_args.update(kwargs)
                return synthesize_larynx_v2(restrain_frication(ctrl), **kwargs)

            with patch.object(engine, "synthesize_larynx_v2", render):
                variant = studio.synthesize_segment(target.text, params, clip_id=target.uid, clone_ceiling="release")
            if len(original.samples) != len(variant.samples):
                raise ValueError("Source timing changed")
            candidate = matched_levels(variant.samples[offset:offset+len(release)], release)
            pr, pa, pb = (band_power(y) for y in (ref, release, candidate))
            mr, ma = masks(ref, pr), masks(release, pa)
            row = {
                "id": target.uid, "speaker": speaker, "corpus": corpus, "text": target.text,
                "split": "anchor" if target.uid.endswith("_"+ANCHOR) else "validation",
                "seed": seed, "release_sha256": sha,
                "reference": summarize(pr, *mr), "release": summarize(pa, *ma), "candidate": summarize(pb, *ma),
            }
            for name, wav in (("release", release), ("candidate", candidate)):
                if not check_wav_sanity(wav, SR, expected_sr=SR)["ok"]:
                    raise ValueError(f"{target.uid} {name} failed audio sanity")
                row[name]["mel_lsd_db"] = compute_spectral_distances(ref, wav, sr=SR)["mel_lsd_db"]
            if target.uid in LISTEN:
                row["ranges"] = preview_ranges(release, *ma)
                for name, wav in (("reference", ref), ("release", release), ("candidate", candidate)):
                    (out_dir / f"{target.uid}_{name}.wav").write_bytes(engine.encode_wav_bytes(wav))
            if target.uid == "rms_0007":
                # Isolate the text-to-controls stage: take the trajectories directly from the recording.
                env, f0, v, bap = analyze_true_harmonic_env(ref, bap_scale=1.0)
                ctrl = LarynxControl(f0, v, env, bap, n_samples=len(ref))
                kwargs = {**vocoder_args, "uv_level_boost_db": 0.0, "subharm_strength": 0.0}
                oracle = matched_levels(synthesize_larynx_v2(ctrl, **kwargs), ref)
                if not check_wav_sanity(oracle, SR, expected_sr=SR)["ok"]:
                    raise ValueError("RMS analysis/resynthesis failed audio sanity")
                (out_dir / "rms_0007_resynthesis.wav").write_bytes(engine.encode_wav_bytes(oracle))
            rows.append(row)
        print(f"{speaker} {len(targets)} clips checked", flush=True)
    (out_dir / "frication.json").write_text(json.dumps(
        {"prompts": enrollment, "rows": rows}, ensure_ascii=False, indent=2, allow_nan=False,
    ) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    assess(args.paired_dir, args.out_dir)

