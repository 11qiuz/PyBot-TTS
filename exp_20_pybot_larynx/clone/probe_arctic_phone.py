"""Train per-reader phone and context trajectories on the BDL/RMS enrollment split."""

from __future__ import annotations

import argparse
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly
from scipy.spatial.distance import cdist

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone import probe_english_vowel_rules as span_capture
from exp_20_pybot_larynx.clone.arctic_spectral_calibration import acoustic_features, centered
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import (
    load_json,
    mel_frames,
    output_shape,
    reference,
    score,
    studio_control,
    write_json,
)
from exp_20_pybot_larynx.clone.probe_english_envelope import alignment_features, log_level
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile, extract_clone_profile_from_wavs
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from exp_v5_eval.metrics import _mel_filterbank
from pybot_webui import engine


OUT = data.OUT.parent / "arctic_phone"
CASES = {
    "phone": ("phone", False, 1.0),
    "joint": ("joint", False, 1.0),
    "joint_source": ("joint", True, 1.0),
    "joint_soft": ("joint", True, 0.7),
}


def capture(studio, profile, item):
    extra = []

    def record(*unused):
        clip, ctrl, settings, onsets = studio_control(studio, profile, item)
        extra.append((clip, onsets))
        return clip.samples, ctrl, settings

    with patch.object(span_capture, "capture", record):
        _, ctrl, settings, spans = span_capture.capture_with_context(
            studio, SimpleNamespace(uid=item["sentence"]), {}, vowels_only=False
        )
    return *extra[0], ctrl, settings, spans


def labels(ctrl, spans):
    n = len(ctrl.voiced)
    phones = np.full((n, 3), "#", dtype="U12")
    phase = np.zeros(n)
    duration = np.zeros(n)
    for i, s in enumerate(spans):
        a, b = s.start, s.end
        if b <= a:
            continue
        left = spans[i - 1].phone if i and spans[i - 1].end + 3 >= a else "#"
        right = spans[i + 1].phone if i + 1 < len(spans) and b + 3 >= spans[i + 1].start else "#"
        phones[a:b] = [s.phone, left, right]
        phase[a:b] = (np.arange(b - a) + 0.5) / (b - a)
        duration[a:b] = np.log(max(1, b - a))
    return phones, phase, duration


def training_example(studio, profile, item, objective="envelope"):
    clip, _, ctrl, _, spans = capture(studio, profile, item)
    real = reference(item)
    natural = measured_controls(real)
    inp, active = alignment_features(clip.samples, ctrl)
    ref, real_active = alignment_features(real, natural)
    dest, src = _dtw_align_path(inp, ref)
    # One midpoint per carrier frame; require the recording to contain speech there.
    positions = np.rint(
        np.bincount(dest, weights=src, minlength=len(inp))
        / np.maximum(1, np.bincount(dest, minlength=len(inp)))
    ).astype(int)
    use = active & real_active[positions]
    use[1::2] = False
    ids = np.flatnonzero(use)
    ss = positions[ids]
    measured = natural.log_env[ss]
    predicted = ctrl.log_env[ids]
    if objective == "output":
        generated = output_shape(_rms_norm(clip.samples, target_dbfs=-20), len(ctrl.voiced))
        actual = output_shape(real, len(natural.voiced))
        mel_delta = actual[ss] - generated[ids]
        filters = _mel_filterbank(SR, 2048, 40)
        centers = np.fft.rfftfreq(2048, 1 / SR)[filters.argmax(1)]
        frequency = np.fft.rfftfreq(ctrl.n_fft, 1 / SR)
        delta = np.array([np.interp(frequency, centers, row) for row in mel_delta])
    else:
        delta = centered(measured) - centered(predicted)
    env = log_env_to_cep(delta, n_cep=80)
    gain = log_level(measured) - log_level(predicted)
    gain -= np.median(gain)
    hz = np.log(np.maximum(natural.f0_hz[ss], 50.0))
    v = natural.voiced[ss]
    hz[~v] = np.nan
    y = np.column_stack([env, gain, hz, v, natural.bap[ss]])
    ph, phase, dur = labels(ctrl, spans)
    return (acoustic_features(ctrl)[ids], ph[ids], phase[ids], dur[ids], ctrl.voiced[ids], y)


class PhoneModel:
    def __init__(self, mode, words, center, scale, centers, weights):
        self.mode, self.words = mode, words
        self.center, self.scale, self.centers, self.weights = center, scale, centers, weights

    def design(self, x, ph, phase, dur, voiced):
        z = np.clip((x - self.center) / self.scale, -4, 4)
        basis = np.maximum(0.0, 1.0 - np.abs((phase[:, None] * 3.0) - np.arange(4)))
        center = ph[:, 0, None] == self.words[None, :]

        def categorical(i):
            return ph[:, i, None] == self.words[None, :]

        left, right = categorical(1), categorical(2)
        blocks = [
            np.ones((len(ph), 1)),
            (center[:, :, None] * basis[:, None, :]).reshape(len(ph), -1),
            left * (1 - phase[:, None]),
            right * phase[:, None],
            center * voiced[:, None],
            center * np.clip(dur[:, None] - 2.8, -2, 2),
            voiced[:, None],
        ]
        if self.mode == "joint":
            radial = np.exp(-cdist(z[:, :24], self.centers, "sqeuclidean") / (24 * 0.65))
            blocks.extend([z, radial, z * voiced[:, None], radial * voiced[:, None]])
        return np.column_stack(blocks)

    @classmethod
    def fit(cls, examples, mode):
        x, ph, phase, dur, voiced, y = [np.concatenate(arrays) for arrays in zip(*examples)]
        center, scale = x.mean(0), np.maximum(x.std(0), 0.09)
        z = np.clip((x - center) / scale, -4, 4)
        rng = np.random.default_rng(20261129)
        centers = z[rng.choice(len(z), size=min(96, len(z)), replace=False), :24].copy()
        for _ in range(4):
            points = z[rng.choice(len(z), size=min(len(z), 8000), replace=False), :24]
            matches = cdist(points, centers, "sqeuclidean").argmin(1)
            for c in np.unique(matches):
                centers[c] = points[matches == c].mean(0)
        model = cls(mode, np.unique(ph), center, scale, centers, None)
        a = model.design(x, ph, phase, dur, voiced)
        penalty = np.eye(a.shape[1]) * max(5, len(y) * 0.00040)
        penalty[0, 0] = 0.01
        # Target F0 is undefined on unvoiced frames and fitted on voiced recordings only.
        hz_rows = np.isfinite(y[:, 81])
        yy = np.nan_to_num(y)
        model.weights = np.linalg.solve(a.T @ a + penalty, a.T @ yy)
        model.weights[:, 81] = np.linalg.solve(
            a[hz_rows].T @ a[hz_rows] + penalty, a[hz_rows].T @ y[hz_rows, 81]
        )
        return model

    def apply(self, ctrl, spans, source, strength):
        ph, phase, dur = labels(ctrl, spans)
        x = acoustic_features(ctrl)
        y = self.design(x, ph, phase, dur, ctrl.voiced) @ self.weights
        target = cep_to_log_env(y[:, :80], n_bins=ctrl.log_env.shape[1])
        target = gaussian_filter1d(np.clip(target, -6.0, 6.0), 0.8, axis=0, mode="nearest")
        out = ctrl.copy()
        use = ph[:, 0] != "#"
        env = ctrl.log_env[use]
        altered = env + strength * target[use]
        level = log_level(env) - log_level(altered)
        if source:
            level += strength * np.clip(y[use, 80:81], -1.1, 1.1)
            f = use & ctrl.voiced
            out.f0_hz[f] = np.exp(
                (1 - 0.72 * strength) * np.log(np.maximum(ctrl.f0_hz[f], 50))
                + 0.72 * strength * np.clip(y[f, 81], np.log(60.0), np.log(310.0))
            )
            out.bap[use] = np.clip(0.28 * ctrl.bap[use] + 0.72 * y[use, 83:89], 0.005, 0.99)
        out.log_env[use] = altered + level
        return out

    def save(self, path):
        np.savez_compressed(
            path,
            mode=self.mode,
            words=self.words,
            center=self.center,
            scale=self.scale,
            centers=self.centers,
            weights=self.weights,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as s:
            return cls(str(s["mode"]), *(s[k] for k in ("words", "center", "scale", "centers", "weights")))


def run(sp, part, objective):
    OUT.mkdir(exist_ok=True, parents=True)
    items = data.by_key(data.load_manifest())
    split = data.load_split()
    enroll = split["enroll_indices"]
    shuffled = np.asarray(enroll)[np.random.default_rng(20261129).permutation(len(enroll))].tolist()
    test = split["test_indices"]
    if part == "dev":
        evaluate, train = shuffled[:8], shuffled[8:104]
        profile = extract_clone_profile_from_wavs(
            [data.REPO / items[sp, s]["path"] for s in train[:12]], name=sp, profile_id=sp
        )
        variants = list(CASES)
    else:
        evaluate, train = test, shuffled
        profile = VoiceCloneProfile.from_json((data.OUT / "profiles" / f"{sp}_n200.json").read_text("utf8"))
        variants = [load_json(OUT / "locked.json")["selected"]]
    assert set(train).isdisjoint(evaluate) and set(enroll).isdisjoint(test)
    assert {items[sp, s]["text"].strip().casefold() for s in train}.isdisjoint(
        items[sp, s]["text"].strip().casefold() for s in evaluate
    )
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    examples = []
    for i, s in enumerate(train):
        examples.append(training_example(studio, profile, items[sp, s], objective))
        if (i + 1) % 20 == 0:
            print(sp, part, "training", i + 1, flush=True)
    models = {}
    for mode in sorted({CASES[name][0] for name in variants}):
        model = PhoneModel.fit(examples, mode)
        model.save(OUT / f"{part}_{sp}_{mode}.npz")
        models[mode] = PhoneModel.load(OUT / f"{part}_{sp}_{mode}.npz")
    rows = []
    for s in evaluate:
        item = items[sp, s]
        clip, onsets, ctrl, settings, spans = capture(studio, profile, item)
        base = _active_slice(clip.samples, None, None)
        start = (base.ctypes.data - clip.samples.ctypes.data) // base.itemsize
        cut = slice(start, start + len(base))
        waves = {"studio": _rms_norm(base)}
        for name in variants:
            mode, src, strength = CASES[name]
            altered = models[mode].apply(ctrl, spans, src, strength)
            wav = synthesize_larynx_v2(altered, **settings)
            engine.soften_mixed_onset_levels(wav, altered, onsets)
            waves[name] = _rms_norm(
                engine.normalize_audio(wav, target_dbfs=clip.params["target_dbfs"])[cut]
            )
        ref = reference(item)
        feat = mel_frames(ref, SR)
        scores = {k: score(feat, v) for k, v in waves.items()}
        row = dict(speaker=sp, sid=s, scores=scores)
        if part == "test":
            low = mel_frames(resample_poly(ref, 1, 2), SR // 2)
            row["below_6khz_db"] = {
                k: score(low, resample_poly(v, 1, 2), SR // 2) for k, v in waves.items()
            }
            for k, v in waves.items():
                (OUT / f"{sp}_{s}_{k}.wav").write_bytes(engine.encode_wav_bytes(v))
        rows.append(row)
    means = {k: float(np.mean([r["scores"][k] for r in rows])) for k in rows[0]["scores"]}
    write_json(
        OUT / f"{part}_{sp}.json",
        dict(training=train, evaluation=evaluate, n_profile=profile.n_clips, means=means, rows=rows),
    )
    print(sp, part, means, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("part", choices=["dev", "lock", "test"])
    ap.add_argument("--speaker", choices=data.SPEAKERS)
    ap.add_argument("--objective", choices=["envelope", "output"], default="envelope")
    args = ap.parse_args()
    if args.objective == "output":
        OUT = data.OUT.parent / "arctic_phone_output"
    if args.part == "lock":
        means = {
            k: float(np.mean([load_json(OUT / f"dev_{sp}.json")["means"][k] for sp in data.SPEAKERS]))
            for k in ["studio", *CASES]
        }
        winner = min(means, key=means.get)
        write_json(OUT / "locked.json", dict(means=means, selected=winner))
        print(means, winner)
    else:
        run(args.speaker, args.part, args.objective)
