"""English V8 envelope transplants and a single-pass, text-only envelope ablation.

Run after verify_studio_pairs and probe_english_frication. The recorded test
utterance is available only to the oracle and scoring branches.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import zlib

import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.probe_english_frication import groups, matched_levels
from exp_20_pybot_larynx.clone.verify_clone_forensics import measure_physical_forensics
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _read_wav, _rms_norm
from exp_20_pybot_larynx.crossling import en_stage10_renderer as english
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from exp_v15_bznsyp_tts.index_bznsyp_v15 import _fast_mfcc_and_f0_24k
from exp_v5_eval.metrics import check_wav_sanity, compute_spectral_distances
from pybot_webui import engine

ANCHORS = {"rms_0007", "bdl_0007"}
EXAMPLE = "clb_0019"


@dataclass
class FrameMap:
    lo: np.ndarray
    hi: np.ndarray
    fraction: np.ndarray
    valid: np.ndarray

    def sample(self, field):
        w = self.fraction if field.ndim == 1 else self.fraction[:, None]
        return (1.0 - w) * field[self.lo] + w * field[self.hi]


def frame_map(dst, src, dst_ix, src_ix):
    """Average positions on the shared path, excluding cross-voicing matches."""
    same = dst.voiced[dst_ix] == src.voiced[src_ix]
    n = len(dst.voiced)
    count = np.bincount(dst_ix[same], minlength=n)
    total = np.bincount(dst_ix[same], weights=src_ix[same], minlength=n)
    pos = total / np.maximum(1, count)
    lo, hi = np.floor(pos).astype(int), np.ceil(pos).astype(int)
    good = (count > 0) & (dst.voiced == src.voiced[lo]) & (dst.voiced == src.voiced[hi])
    return FrameMap(lo, hi, pos - lo, good)


def alignment_features(wav, ctrl):
    features = _fast_mfcc_and_f0_24k(wav)
    if features["n_fr"] != len(ctrl.voiced):
        raise ValueError("Waveform and control clocks disagree")
    energy = features["p_db"]
    energy = np.clip((energy - np.percentile(energy, 90)) / 12, -4, 0)
    active = energy > -2.5
    cep = features["mfcc16"][:, 1:13]
    if not active.any():
        raise ValueError("No speech to align")
    cep = (cep - np.median(cep[active], axis=0)) / np.maximum(1.0, np.std(cep[active], axis=0))
    voiced = np.where(ctrl.voiced, 1.8, -1.8)
    return np.column_stack([np.clip(cep, -4, 4), voiced, -voiced, energy, -energy]), active


def log_level(env):
    # Log RMS of the real-filter envelope, including its conjugate bins.
    power = np.exp(2.0 * env)
    return 0.5 * np.log(power[:, :1] + power[:, -1:] + 2.0 * power[:, 1:-1].sum(axis=1, keepdims=True))


def exchange_envelope(receiver, donor_env, valid, mode="shape"):
    out = receiver.copy()
    old = receiver.log_env[valid]
    delta = donor_env[valid] - old
    if mode in ("coarse", "detail"):
        coarse = cep_to_log_env(log_env_to_cep(delta, n_cep=24), n_bins=old.shape[1])
        delta = coarse if mode == "coarse" else delta - coarse
    elif mode not in ("shape", "full"):
        raise ValueError(mode)
    new = old + delta
    if mode != "full":
        new += log_level(old) - log_level(new)
    out.log_env[valid] = new
    return out


def transfer_pitch(receiver, donor, mapping):
    out = receiver.copy()
    use = receiver.voiced & mapping.valid
    mapped = np.exp(mapping.sample(np.log(np.maximum(donor.f0_hz, 1.0))))
    out.f0_hz[use] = mapped[use]
    return out


def transfer_source(receiver, donor, mapping):
    out = receiver.copy()
    for field in ("bap", "rd", "jitter_frac", "shimmer_frac", "glottal_tilt_db_per_oct"):
        data = mapping.sample(getattr(donor, field))
        getattr(out, field)[mapping.valid] = data[mapping.valid]
    return out


def capture(studio, target, params):
    inputs = []
    def render(control, **kwargs):
        inputs.append((control.copy(), kwargs))
        return synthesize_larynx_v2(control, **kwargs)
    with patch.object(engine, "synthesize_larynx_v2", render):
        clip = studio.synthesize_segment(target.text, params, clip_id=target.uid, clone_ceiling="release")
    if len(inputs) != 1 or clip.n_zh or not clip.n_en:
        raise ValueError("Expected one pure-English Studio render")
    return clip.samples, *inputs[0]


def single_pass_envelope(studio, target, params):
    """Apply the normal clone once, directly from the English bank to the enrolled target."""
    source = english._load_en_source_profile()
    if source is None:
        raise ValueError("Missing native English source profile")
    adapter = engine.apply_clone_to_control
    def from_english(ctrl, base, tgt, **kwargs):
        return adapter(ctrl, source, tgt, **kwargs)
    with patch.object(english, "_project_en_to_bznsyp", lambda ctrl, *a, **kw: ctrl), \
         patch.object(engine, "apply_clone_to_control", from_english):
        _, direct, _ = capture(studio, target, params)
    return direct


def run(paired_dir, buzz_dir, out_dir, *, anchors_only=False):
    old = json.loads((paired_dir / "studio_pairs.json").read_text(encoding="utf-8"))
    frozen = {r["id"]: r["release"]["sha256"] for r in old["rows"] if r["lang"] == "en"}
    prev = json.loads((buzz_dir / "frication.json").read_text(encoding="utf-8"))
    all_checksums = {r["id"]: r["release_sha256"] for r in prev["rows"]}
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for corpus, speaker, prompts, targets in groups():
        if anchors_only:
            targets = [r for r in targets if r.uid in ANCHORS]
        if not targets:
            continue
        if [p.uid for p in prompts] != prev["prompts"][speaker]:
            raise ValueError("Enrollment changed")
        profile = studio.extract_and_save_clone_profile(
            speaker, [p.path.read_bytes() for p in prompts], profile_id=f"paired_{speaker}", save_to_disk=False,
        )
        for target in targets:
            uid = target.uid
            seed = zlib.crc32(target.text.encode("utf-8")) % 1000000
            params = {"clone_profile_id": profile.profile_id, "seed": seed, "imitation_strength": 0.90}
            v8_samples, v8, kw = capture(studio, target, params)
            active = _active_slice(v8_samples, None, None)
            offset = (active.ctypes.data - v8_samples.ctypes.data) // v8_samples.itemsize
            trim = slice(offset, offset + len(active))
            release = _rms_norm(active, target_dbfs=-20)
            sha = hashlib.sha256(engine.encode_wav_bytes(release)).hexdigest()
            if sha != all_checksums[uid] or (corpus == "arctic" and sha != frozen[uid]):
                raise ValueError(f"Different V8 waveform for {uid}")

            # No test recording is read on the single-pass synthesis path.
            direct = single_pass_envelope(studio, target, params)
            if not np.array_equal(v8.voiced, direct.voiced) or v8.n_samples != direct.n_samples:
                raise ValueError("Direct English and V8 phone timings differ")
            direct_ctrl = exchange_envelope(v8, direct.log_env, np.ones_like(v8.voiced))
            direct_wav = synthesize_larynx_v2(direct_ctrl, **kw)[trim]

            ref = _rms_norm(_active_slice(_read_wav(target.path), None, None), target_dbfs=-20)
            env, f0, voiced, bap = analyze_true_harmonic_env(ref, bap_scale=1.0)
            real = LarynxControl(f0, voiced, env, bap, n_samples=len(ref))
            oracle_kw = {**kw, "subharm_strength": 0.0, "uv_level_boost_db": 0.0}
            resynth = synthesize_larynx_v2(real, **oracle_kw)
            oracle = matched_levels(resynth, ref) if uid in ANCHORS else _rms_norm(resynth, target_dbfs=-20)
            if uid == "rms_0007" and engine.encode_wav_bytes(oracle) != (buzz_dir / "rms_0007_resynthesis.wav").read_bytes():
                raise ValueError("The clean RMS resynthesis no longer matches the listening page")

            real_features, real_active = alignment_features(ref, real)
            v8_features, v8_active = alignment_features(v8_samples, v8)
            ir, iv = _dtw_align_path(real_features, v8_features)
            to_real = frame_map(real, v8, ir, iv)
            to_v8 = frame_map(v8, real, iv, ir)
            v8_env, real_env = to_real.sample(v8.log_env), to_v8.sample(real.log_env)
            # Put the recording's own envelope through exactly the same two frame maps.
            # Exclude unsupported frames from both legs so the sham contains only real envelopes.
            sham_valid = to_real.valid & to_v8.valid[to_real.lo] & to_v8.valid[to_real.hi]
            roundtrip = to_real.sample(real_env)
            conditions = {
                "oracle_sham": (exchange_envelope(real, roundtrip, sham_valid), oracle_kw, slice(None)),
                "oracle_v8_f0": (transfer_pitch(real, v8, to_real), oracle_kw, slice(None)),
                "oracle_v8_source": (transfer_source(real, v8, to_real), oracle_kw, slice(None)),
                "oracle_v8_env": (exchange_envelope(real, v8_env, to_real.valid, "full"), oracle_kw, slice(None)),
                "oracle_v8_shape": (exchange_envelope(real, v8_env, to_real.valid), oracle_kw, slice(None)),
                "v8_real_shape": (exchange_envelope(v8, real_env, to_v8.valid), kw, trim),
                "v8_real_coarse": (exchange_envelope(v8, real_env, to_v8.valid, "coarse"), kw, trim),
                "v8_real_detail": (exchange_envelope(v8, real_env, to_v8.valid, "detail"), kw, trim),
            }
            wavs = {"oracle": oracle, "v8": release, "direct": direct_wav}
            for name, (ctrl, kwargs, cut) in conditions.items():
                wavs[name] = synthesize_larynx_v2(ctrl, **kwargs)[cut]
            row = {
                "id": uid, "text": target.text, "speaker": speaker, "corpus": corpus, "v8_sha256": sha,
                "real_voiced_coverage": float(np.mean(to_real.valid[real.voiced])),
                "v8_voiced_coverage": float(np.mean(to_v8.valid[v8.voiced])),
                "real_active_coverage": float(np.mean(to_real.valid[real_active])),
                "v8_active_coverage": float(np.mean(to_v8.valid[v8_active])),
                "conditions": {},
            }
            if uid in ANCHORS:
                row["reference_forensics"] = measure_physical_forensics(ref)
            for name, wav in wavs.items():
                scored = wav if name in ("oracle", "v8") else _rms_norm(wav, target_dbfs=-20)
                if not np.all(np.isfinite(scored)) or not check_wav_sanity(scored, SR, expected_sr=SR)["ok"]:
                    raise ValueError(f"{uid}/{name} failed waveform checks")
                if name.startswith("oracle") and len(scored) != len(ref):
                    raise ValueError("Oracle timing changed")
                if name in ("direct", "v8_real_shape", "v8_real_coarse", "v8_real_detail") and len(scored) != len(release):
                    raise ValueError("Text timing changed")
                metrics = compute_spectral_distances(ref, scored, sr=SR)
                if uid in ANCHORS:
                    metrics["forensics"] = measure_physical_forensics(scored)
                row["conditions"][name] = metrics
            if uid in ANCHORS or uid == EXAMPLE:
                # One common whole-utterance RMS for each listening set with headroom for the largest peak.
                sounds = {"real": ref, **wavs}
                rms = {k: float(np.sqrt(np.mean(y*y))) for k, y in sounds.items()}
                level = min(0.085, *(0.92 * rms[k] / float(np.max(np.abs(y))) for k, y in sounds.items()))
                for name, y in sounds.items():
                    (out_dir / f"{uid}_{name}.wav").write_bytes(engine.encode_wav_bytes(y * (level/rms[name])))
            rows.append(row)
            print(uid, "C0/shape/V8/reverse/direct", *(
                round(row["conditions"][k]["mel_lsd_db"], 2)
                for k in ("oracle", "oracle_v8_shape", "v8", "v8_real_shape", "direct")
            ), flush=True)
    (out_dir / "envelope_swaps.json").write_text(json.dumps(
        {"prompts": prev["prompts"], "rows": rows}, ensure_ascii=False, indent=2, allow_nan=False,
    )+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired_dir", type=Path)
    parser.add_argument("buzz_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--anchors-only", action="store_true")
    run(**vars(parser.parse_args()))

