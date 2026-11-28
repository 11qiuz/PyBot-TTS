"""One fixed-strength temporal-envelope ablation on the Studio paired benchmark.

Run after verify_studio_pairs, with its output directory as the only argument.
The ablation is scoped to an offline render in this process.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.clone.verify_clone_forensics import adjacent_voiced_flux
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _read_wav, _rms_norm
from exp_20_pybot_larynx.clone.verify_studio_pairs import recordings_by_speaker
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_v5_eval.metrics import check_wav_sanity, compute_spectral_distances
from pybot_webui import engine


def boost_temporal_contrast(ctrl: LarynxControl) -> None:
    voiced = ctrl.voiced & (ctrl.f0_hz > 45.0)
    boundaries = np.flatnonzero(np.diff(np.r_[False, voiced, False]))
    for start, stop in boundaries.reshape(-1, 2):
        if stop - start < 5:
            continue
        envelope = ctrl.log_env[start:stop]
        cep = log_env_to_cep(envelope, n_cep=24)
        detail = cep - gaussian_filter1d(cep, sigma=0.015 * SR / HOP, axis=0, mode="nearest")
        detail[:, :4] = 0.0
        delta = 0.5 * cep_to_log_env(detail)
        cap = 2.0 * np.log(10.0) / 20.0
        scale = np.minimum(1.0, cap / np.maximum(1e-12, np.max(np.abs(delta), axis=1)))
        # Preserve the endpoints at each voicing transition.
        scale[[0, -1]] = 0.0
        envelope += delta * scale[:, None]


def voiced_flux(wav: np.ndarray) -> float:
    env, f0, voi, _ = analyze_true_harmonic_env(wav, bap_scale=1.0)
    return adjacent_voiced_flux(env, voi & (f0 > 45.0))


def run(output_dir: Path) -> None:
    paired = json.loads((output_dir / "studio_pairs.json").read_text(encoding="utf-8"))
    originals = {row["id"]: row for row in paired["rows"]}
    studio = engine.LarynxStudioEngine()
    adapter = engine.apply_clone_to_control
    results = []

    def with_contrast(*args, **kwargs):
        ctrl, phasor, diag = adapter(*args, **kwargs)
        boost_temporal_contrast(ctrl)
        return ctrl, phasor, diag

    for (lang, speaker), recs in sorted(recordings_by_speaker().items()):
        ordered = sorted(recs, key=lambda r: r.uid)
        prompts, targets = ordered[:3], ordered[3:]
        if [r.uid for r in prompts] != paired["prompt_ids"][speaker]:
            raise ValueError(f"Enrollment changed for {speaker}")
        profile = studio.extract_and_save_clone_profile(
            speaker, [p.path.read_bytes() for p in prompts], profile_id=f"paired_{speaker}", save_to_disk=False,
        )
        # Pick by position before scoring: second, middle and penultimate.
        for i in (1, len(targets) // 2, len(targets) - 2):
            target = targets[i]
            original = originals[target.uid]
            params = {"clone_profile_id": profile.profile_id, "seed": original["seed"],
                      "imitation_strength": paired["strength"]}
            ref = _rms_norm(_active_slice(_read_wav(target.path), target.start, target.stop), target_dbfs=-20.0)
            row = {"speaker": speaker, "lang": lang, "id": target.uid, "reference_flux": voiced_flux(ref)}
            for condition, operation in (("release", adapter), ("contrast", with_contrast)):
                with patch.object(engine, "apply_clone_to_control", operation):
                    clip = studio.synthesize_segment(target.text, params, clip_id=target.uid, clone_ceiling="release")
                wav = _rms_norm(_active_slice(clip.samples, None, None), target_dbfs=-20.0)
                if condition == "release":
                    digest = hashlib.sha256(engine.encode_wav_bytes(wav)).hexdigest()
                    if digest != original["release"]["sha256"]:
                        raise ValueError(f"Studio reference render changed for {target.uid}")
                scores = compute_spectral_distances(ref, wav, sr=SR)
                if not scores:
                    raise ValueError(f"Undefined spectral distance for {target.uid}")
                row[condition] = {**scores, "flux_ratio": voiced_flux(wav) / row["reference_flux"],
                                  "sanity_ok": bool(check_wav_sanity(wav, SR, expected_sr=SR)["ok"])}
            results.append(row)
    (output_dir / "temporal_contrast.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    run(parser.parse_args().output_dir)
