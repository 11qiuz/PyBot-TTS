"""Replay the frozen 12-shot predictions and align their shapes onto the recording clock."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from functools import lru_cache
import json

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from . import probe_paired_timbre as paired
from .paired_timbre_carrier import Carrier, mel_shape, p3c_baseline, render_locked, set_mel_shape
from .probe_english_envelope import alignment_features, frame_map
from .probe_paired_timbre_contrast import trained
from .probe_studio_en_base_floor import measured_controls


FROZEN = EXP_DIR / "samples" / "c0_envelope_groups" / "frozen_carriers"


@dataclass
class RealClockCase:
    real: np.ndarray
    c0: LarynxControl
    valid: np.ndarray
    predicted_env: dict[str, np.ndarray]
    seed: int
    source_pcm_max_lsb: dict[str, int]


def render_on_real_clock(control, seed):
    """Use the same default excitation and output precision as render_bilingual_id.render_c0."""
    return np.asarray(synthesize_larynx_v2(control, seed=seed), dtype=np.float32)


@lru_cache(maxsize=2)
def _carrier(uid, text):
    path = FROZEN / f"{uid}.npz"
    if not path.exists():
        carrier = paired.carrier_for(uid, text)
        arrays = {f.name: getattr(carrier.native_control, f.name) for f in fields(LarynxControl)}
        arrays.update(common_f0=carrier.control.f0_hz, seed=carrier.seed,
                      subharm_strength=carrier.subharm_strength,
                      events=json.dumps([asdict(e) for e in carrier.events], ensure_ascii=True))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)
        return carrier
    with np.load(path, allow_pickle=False) as archive:
        kw = {f.name: archive[f.name] for f in fields(LarynxControl)}
        for name in ("sr", "hop", "n_fft", "n_samples"):
            kw[name] = int(kw[name])
        native = LarynxControl(**kw)
        common = native.copy()
        common.f0_hz[:] = archive["common_f0"]
        events = tuple(PhoneEvent(**v) for v in json.loads(str(archive["events"])))
        return Carrier(native, common, events, int(archive["seed"]), float(archive["subharm_strength"]))


def pcm_replay_error(wav, prior_path):
    """Compare an unquantized replay with the archived PCM stream in PCM16 units."""
    original, sample_rate = sf.read(prior_path, dtype="int16")
    if sample_rate != SR or original.shape != wav.shape:
        raise ValueError(f"Archived and replayed clocks differ for {prior_path}")
    pcm = np.clip(np.floor(np.asarray(wav, dtype=np.float64) * 32768), -32768, 32767).astype(np.int32)
    error = int(np.max(np.abs(pcm - original.astype(np.int32))))
    if error > 1:
        raise ValueError(f"Prediction differs from archived {prior_path} by {error} PCM16 units")
    return error


class C0ExperimentInputs:
    def __init__(self):
        self.split = json.loads((paired.OUT / "protocol.json").read_text("utf8"))
        selection = json.loads((paired.OUT / "contrast_test" / "protocol.json").read_text("utf8"))
        if selection["candidates"]["personal_half_12"] != [0.5, 0.5]:
            raise ValueError("The frozen 12-shot personal correction differs from the expected version")
        self.model, self.donors = trained(self.split)
        self.profiles = {}
        for sp in self.split["speakers"]["test"]:
            prof, enrollment = paired.enroll(sp, self.split["ids"]["test_enroll"][:12])
            self.profiles[sp] = prof, self.model.describe(enrollment)

    def case(self, speaker, uid):
        if uid not in self.split["ids"]["test"]:
            raise ValueError(f"{uid} is outside the fixed test split")
        carrier = _carrier(uid, self.split["texts"][uid])
        profile, descriptor = self.profiles[speaker]
        baseline = p3c_baseline(carrier, profile)
        x = mel_shape(baseline)
        own = self.model.predict(x, descriptor, baseline.voiced) - x
        common = np.mean([self.model.predict(x, d, baseline.voiced) - x for d in self.donors], axis=0)
        controls = {"p3c_12": baseline,
                    "personal_half_12": set_mel_shape(baseline, x + 0.5 * own - 0.5 * common)}
        errors = {}
        for name, ctrl in controls.items():
            previous = "test" if name == "p3c_12" else "contrast_test"
            archived = paired.OUT / previous / "wavs" / name / speaker / f"{uid}.wav"
            errors[name] = pcm_replay_error(render_locked(carrier, ctrl), archived)

        real = paired._decode_24k(paired.audio_path(speaker, uid))
        c0 = measured_controls(real)
        reference_features, reference_active = alignment_features(real, c0)
        carrier_features, carrier_active = carrier.alignment
        i, j = _dtw_align_path(carrier_features, reference_features)
        forward = frame_map(carrier.control, c0, i, j)
        backward = frame_map(c0, carrier.control, j, i)
        # Require the bracketing carrier frames to have usable matching real frames
        # on this same path. Neither direction uses a candidate's output as DTW input.
        usable = (carrier.control.voiced & carrier_active & forward.valid
                  & reference_active[forward.lo] & reference_active[forward.hi])
        valid = c0.voiced & reference_active & backward.valid & usable[backward.lo] & usable[backward.hi]
        if not valid.any():
            raise ValueError(f"No matched real voiced frames for {speaker}/{uid}")
        estimates = {}
        for name, ctrl in controls.items():
            env = c0.log_env.copy()
            env[valid] = backward.sample(ctrl.log_env)[valid]
            estimates[name] = env
        return RealClockCase(real, c0, valid, estimates, carrier.seed, errors)
