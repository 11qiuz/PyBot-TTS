"""Compare direct speaker phone palettes with calibrated output on a shared carrier."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.probe_arctic_label_bank import (
    OUT as TRAINED,
    PHASE,
    LabeledBank,
    frame_features,
    interp_rows,
)
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import (
    load_json,
    mel_frames,
    output_shape,
    score,
    write_json,
)
from exp_20_pybot_larynx.clone.probe_buzz_oracle_ladder import Capture
from exp_20_pybot_larynx.clone.probe_english_envelope import (
    alignment_features,
    exchange_envelope,
    frame_map,
    log_level,
)
from exp_20_pybot_larynx.clone.probe_sparkle_cross_text_identity import descriptor
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.clone.synthesize_arctic_phone import synthesize
from exp_20_pybot_larynx.clone.verify_clone_melcd import _rms_norm
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from pybot_webui import engine

OUT = data.OUT.parent / "timbre_coupling_bank"
FRESH = data.OUT.parent / "arctic_fresh_texts"
SPEAKERS = ("bdl", "rms")
BRANCHES = ("release", "signature", "direct", "oracle")


class CaptureInput(Capture):
    def synthesize_segment(self, *args, english_phone_transform, **kwargs):
        def wrapped(ctrl, spans):
            self.input_control = ctrl.copy()
            self.spans = tuple(spans)
            return english_phone_transform(ctrl, spans)

        return super().synthesize_segment(*args, english_phone_transform=wrapped, **kwargs)


def direct_shape(bank, spans, n_frames, n_bins):
    """Use the registered absolute contours, without a base spectrum or speaker embedding input."""
    shape = np.zeros((n_frames, n_bins))
    supported = np.zeros(n_frames, dtype=bool)
    for index, s in enumerate(spans):
        cat, duration = frame_features(spans, None, index)
        entry = bank.by_phone.get(cat[0])
        if entry is None or s.end <= s.start:
            continue
        contexts, lengths, _, targets = entry
        distance = 0.85 * (contexts[:, 1] != cat[1]) + 0.85 * (contexts[:, 2] != cat[2])
        distance += 0.5 * np.abs(lengths - duration)
        keep = np.argsort(distance, kind="stable")[:16]
        weights = np.exp(-1.5 * (distance[keep] - distance[keep].min()))
        curve = np.tensordot(weights / weights.sum(), targets[keep, :, :80], axes=1)
        n = s.end - s.start
        phase = ((np.arange(n) + 0.5) / n) * len(PHASE) - 0.5
        shape[s.start : s.end] = cep_to_log_env(interp_rows(curve, phase), n_bins=n_bins)
        supported[s.start : s.end] = True
    return shape, supported


@dataclass
class Reader:
    base: object
    options: dict
    spans: tuple
    shapes: dict
    supported: np.ndarray


def reader(studio, bank, speaker, text):
    synthesize(text, speaker, studio=studio)
    base, spans = studio.input_control, studio.spans
    direct, supported = direct_shape(bank, spans, *base.log_env.shape)
    lookup, _, _ = bank.predict(base, spans)
    return Reader(
        base,
        studio.options,
        spans,
        {
            "release": studio.control.log_env,
            "signature": lookup.log_env,
            "direct": direct,
        },
        supported,
    )


def gallery(items, ids):
    centers = []
    for speaker in SPEAKERS:
        points = [descriptor(data.read_wav_24k(data.REPO / items[speaker, s]["path"])).ravel() for s in ids]
        centers.append(np.mean(points, axis=0))
    return centers


def identity(x, centers):
    axis = centers[1] - centers[0]
    pos = np.dot(x - centers[0], axis) / np.dot(axis, axis)
    return dict(
        axis=float(pos),
        to_bdl=float(np.linalg.norm(x - centers[0])),
        to_rms=float(np.linalg.norm(x - centers[1])),
    )


def mapped_references(carrier, wave, refs):
    align, active = alignment_features(wave, carrier)
    mask = carrier.voiced & active
    env, wave_shape = {}, {}
    for sp in SPEAKERS:
        wav, truth = refs[sp]
        obs, obs_active = alignment_features(wav, truth)
        di, si = _dtw_align_path(align, obs)
        mapping = frame_map(carrier, truth, di, si)
        mask &= mapping.valid & (mapping.sample(obs_active.astype(float)) > 0.999)
        env[sp] = mapping.sample(truth.log_env)
        wave_shape[sp] = mapping.sample(output_shape(wav, len(truth.voiced)))
    return mask, env, wave_shape


def difference_metrics(estimated, real):
    # Remove the static per-utterance difference to measure how the two voices differ by sound.
    x = estimated - estimated.mean(axis=0)
    y = real - real.mean(axis=0)
    return dict(
        cos=float(np.sum(x * y) / max(1e-12, np.linalg.norm(x) * np.linalg.norm(y))),
        gain=float(np.sum(x * y) / np.sum(y * y)),
        amp=float(np.linalg.norm(x) / np.linalg.norm(y)),
    )


def wave_metrics(wav, ref_mel, centers):
    return dict(
        mel=score(ref_mel, _rms_norm(data.active_region(wav))), **identity(descriptor(wav).ravel(), centers)
    )


def render(base, shape, mask, settings):
    ctrl = exchange_envelope(base, shape, mask)
    assert np.allclose(log_level(ctrl.log_env), log_level(base.log_env), atol=1e-12)
    for field in ("voiced", "f0_hz", "bap", "rd", "jitter_frac", "shimmer_frac", "glottal_tilt_db_per_oct"):
        assert np.array_equal(getattr(ctrl, field), getattr(base, field))
    return synthesize_larynx_v2(ctrl, **settings)


def save_wav(sid, pivot, target, tag, wave):
    path = OUT / f"{sid}_{pivot}_{target}_{tag}.wav"
    path.write_bytes(engine.encode_wav_bytes(_rms_norm(wave, target_dbfs=-21)))


def test(studio, banks, example, centers, save):
    sid = example["sentence"]
    readers = {sp: reader(studio, banks[sp], sp, example["text"]) for sp in SPEAKERS}
    assert readers["bdl"].spans == readers["rms"].spans, sid
    assert readers["bdl"].base.log_env.shape == readers["rms"].base.log_env.shape, sid
    supported = readers["bdl"].supported & readers["rms"].supported
    refs, mel = {}, {}
    for sp in SPEAKERS:
        wav = data.read_wav_24k(FRESH / "recordings" / f"{sp}_{sid}.wav")
        wav = _rms_norm(data.active_region(wav))
        refs[sp] = wav, measured_controls(wav)
        mel[sp] = mel_frames(wav, SR)
        if save:
            save_wav(sid, "real", sp, "reference", wav)
    row = dict(
        sentence=sid,
        text=example["text"],
        real={s: identity(descriptor(refs[s][0]).ravel(), centers) for s in SPEAKERS},
        carriers={},
    )
    for pivot, p in readers.items():
        ctrl = p.base
        pre = synthesize_larynx_v2(ctrl, **p.options)
        mask, oracles, reference_shapes = mapped_references(ctrl, pre, refs)
        usable = mask & supported
        assert usable.sum() >= 10
        group = dict(
            shared_frames=int(supported.sum()),
            total_frames=len(supported),
            common_periodic_frames=int(usable.sum()),
            conditions={},
        )
        for name in BRANCHES:
            outcome, shapes = {}, {}
            for target, t in readers.items():
                if name == "oracle":
                    shape, replace = oracles[target], usable
                else:
                    shape, replace = t.shapes[name], supported
                wave = render(ctrl, shape, replace, p.options)
                assert len(wave) == len(pre)
                shapes[target] = output_shape(wave, len(mask))[usable]
                outcome[target] = wave_metrics(wave, mel[target], centers)
                if save and pivot == "bdl":
                    save_wav(sid, pivot, target, name, wave)
            group["conditions"][name] = dict(
                targets=outcome,
                dynamic=difference_metrics(
                    shapes["rms"] - shapes["bdl"],
                    reference_shapes["rms"][usable] - reference_shapes["bdl"][usable],
                ),
            )
        row["carriers"][pivot] = group
    return row


def summary(rows):
    result = {}
    paired = {}
    for name in BRANCHES:
        metrics = []
        for r in rows:
            ds = [r["carriers"][pivot]["conditions"][name] for pivot in SPEAKERS]
            m = {}
            for sp in SPEAKERS:
                m[sp + "_axis"] = np.mean([v["targets"][sp]["axis"] for v in ds])
                m[sp + "_distance"] = np.mean([v["targets"][sp]["to_" + sp] for v in ds])
            m["axis_gap"] = m["rms_axis"] - m["bdl_axis"]
            m["own_dist"] = (m["bdl_distance"] + m["rms_distance"]) / 2
            m["mel"] = np.mean([v["targets"][sp]["mel"] for sp in SPEAKERS for v in ds])
            m.update({k: np.mean([v["dynamic"][k] for v in ds]) for k in ds[0]["dynamic"]})
            metrics.append(m)
        paired[name] = metrics
        result[name] = {k: float(np.mean([m[k] for m in metrics])) for k in metrics[0]}
    compare = {}
    boot = np.random.default_rng(240119).integers(len(rows), size=(6000, len(rows)))
    for a, b in (("direct", "release"), ("direct", "signature"), ("signature", "release")):
        diff = {}
        for k in paired[a][0]:
            d = np.array([x[k] - y[k] for x, y in zip(paired[a], paired[b])])
            diff[k] = dict(
                mean=float(d.mean()),
                positive=int((d > 0).sum()),
                ci95=np.quantile(d[boot].mean(axis=1), [0.025, 0.975]).tolist(),
            )
        compare[a + "_minus_" + b] = diff
    result["real"] = {s + "_axis": float(np.mean([r["real"][s]["axis"] for r in rows])) for s in SPEAKERS}
    result["real"]["axis_gap"] = result["real"]["rms_axis"] - result["real"]["bdl_axis"]
    return result, compare


def main():
    OUT.mkdir(exist_ok=True)
    fresh = load_json(FRESH / "frozen_texts.json")["rows"]
    items = data.by_key(data.load_manifest())
    split = data.load_split()
    fresh_ids = {r["sentence"] for r in fresh}
    fresh_text = {r["text"].strip().casefold() for r in fresh}
    assert len(fresh_ids) == len(fresh) == 20
    assert not fresh_ids.intersection(split["enroll_indices"] + split["test_indices"])
    banks = {}
    provenance = {}
    for s in SPEAKERS:
        meta = load_json(TRAINED / f"test_{s}_training.json")
        assert set(meta["training"]) == set(split["enroll_indices"])
        assert not fresh_text.intersection(
            items[s, k]["text"].strip().casefold() for k in meta["training"] + split["test_indices"]
        )
        banks[s] = LabeledBank.load(TRAINED / f"test_{s}_bank.npz")
        provenance[s] = dict(
            enrolled=len(meta["training"]),
            skipped=meta.get("skipped_clock_mismatch", {}),
            tokens=sum(meta["phone_tokens"].values()),
        )
    centers = gallery(items, split["test_indices"])
    studio = CaptureInput()
    rows = []
    for i, example in enumerate(fresh):
        rows.append(test(studio, banks, example, centers, save=i == 0))
        print(i + 1, example["sentence"], flush=True)
    means, differences = summary(rows)
    write_json(
        OUT / "results.json",
        dict(
            protocol="All 20 previously frozen additional prompts. Each compared target pair uses identical phone spans, per-frame envelope power, F0, voicing, excitation, seed and vocoder settings. Repeat independently on both BDL and RMS pre-calibration carriers. Copy spectral shapes only on common phone support; outside, retain shared carrier. Release = deployed target shape stripped of its target power. Signature = labeled target bank only using the original base-spectrum key. Direct = identical bank, 80 coefficient absolute target shapes; nearest 16 by contextual labels and common log-duration only. Token extraction originally required a label matched to the text phone but the absolute shape is from real enrollment audio. Oracle = target take shape on common aligned voiced frames only, shared carrier elsewhere. Same take used by scoring and oracle only. Direction and centers are fixed by 40 disjoint real texts per reader, not the 20 tests. Axis 0=BDL center, 1=RMS center. Dynamic metrics compare paired differences in emitted log-Mel shapes with the pair of recordings at common voiced frames after per-sentence mean subtraction. Bootstrap resamples texts after averaging carriers, does not generalize over speakers.",
            gallery=split["test_indices"],
            training=provenance,
            means=means,
            contrasts=differences,
            rows=rows,
        ),
    )
    print(means, flush=True)


if __name__ == "__main__":
    main()
