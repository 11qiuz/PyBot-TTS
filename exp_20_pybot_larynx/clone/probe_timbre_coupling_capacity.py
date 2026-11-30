"""Refit only the 80 spectral output weights of the released Arctic phone model.

Use python -m exp_20_pybot_larynx.clone.probe_timbre_coupling_capacity at repository root.
Run one witnessed fit within each test utterance to establish attainable settings,
and compare with one fixed speaker-specific fit trained on disjoint enrollment texts.
"""

from copy import copy
from dataclasses import dataclass
import json

import numpy as np
from scipy.linalg import solve

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.arctic_spectral_calibration import acoustic_features
from exp_20_pybot_larynx.clone.check_arctic_candidate_identity import describe
from exp_20_pybot_larynx.clone.probe_arctic_label_bank import LabeledBank, category, generate
from exp_20_pybot_larynx.clone.probe_arctic_phone import PhoneModel, labels
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames, score, write_json
from exp_20_pybot_larynx.clone.probe_buzz_oracle_ladder import Capture
from exp_20_pybot_larynx.clone.probe_english_envelope import (
    alignment_features, exchange_envelope, frame_map, log_level,
)
from exp_20_pybot_larynx.clone.probe_sparkle_cross_text_identity import descriptor
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.clone.synthesize_arctic_phone import synthesize
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from pybot_webui import engine


SAMPLES = data.OUT.parent
BANK = SAMPLES / "arctic_label_bank"
OUT = SAMPLES / "timbre_coupling_capacity"
MODE = "output_energy_shape"
MIX = 0.8


class Inputs(Capture):
    def synthesize_segment(self, *args, english_phone_transform, **kwargs):
        def capture_inputs(ctrl, spans):
            self.incoming = ctrl.copy()
            self.spans = list(spans)
            return english_phone_transform(ctrl, spans)
        return super().synthesize_segment(*args, english_phone_transform=capture_inputs, **kwargs)


@dataclass
class Take:
    incoming: object
    spans: list
    release: object
    settings: dict
    target: np.ndarray
    mask: np.ndarray
    design: np.ndarray
    cut: slice
    real: np.ndarray
    wave: np.ndarray


def get_take(studio, model, bank, speaker, item, path):
    encoded = synthesize(item["text"], speaker, studio=studio)
    wave = engine.normalize_audio(studio.raw, target_dbfs=studio.clip.params["target_dbfs"])
    assert encoded == engine.encode_wav_bytes(wave)
    incoming, spans, release = studio.incoming, studio.spans, studio.control
    actual = generate(incoming, spans, None, bank, [MODE], model)[MODE]
    assert np.array_equal(actual.log_env, release.log_env)
    real = _rms_norm(data.active_region(data.read_wav_24k(path)), target_dbfs=-20)
    reference = measured_controls(real)
    x, active = alignment_features(wave, release)
    y, speaking = alignment_features(real, reference)
    dest, src = _dtw_align_path(x, y)
    align = frame_map(release, reference, dest, src)
    ph, phase, dur = labels(incoming, spans)
    mask = active & align.valid & speaking[align.lo] & speaking[align.hi] & (ph[:, 0] != "#")
    design = model.design(acoustic_features(incoming), ph, phase, dur, incoming.voiced)
    trimmed = _active_slice(wave, None, None)
    offset = (trimmed.ctypes.data - wave.ctypes.data) // wave.itemsize
    return Take(incoming, spans, release, studio.options, align.sample(reference.log_env), mask, design,
                slice(offset, offset + len(trimmed)), real, wave)


def equations(take):
    # Initialization assumes local linearity of the released clipping/smoothing.
    # The real nonlinear released transform is reinstated for every score.
    residual = (take.target[take.mask] - take.release.log_env[take.mask]) / MIX
    residual -= residual.mean(axis=1, keepdims=True)
    x = take.design[take.mask]
    y = log_env_to_cep(residual, n_cep=80)
    return x.T @ x, x.T @ y


def refit(model, gram, cross, ridge):
    result = copy(model)
    result.weights = model.weights.copy()
    result.weights[:, :80] += solve(gram + np.eye(len(gram))*ridge, cross, assume_a="pos")
    return result


def render(take, ctrl):
    for key in ("f0_hz", "voiced", "bap", "rd", "jitter_frac", "shimmer_frac", "glottal_tilt_db_per_oct"):
        assert np.array_equal(getattr(take.release, key), getattr(ctrl, key))
    assert np.allclose(log_level(take.release.log_env), log_level(ctrl.log_env), atol=1e-9)
    return _rms_norm(synthesize_larynx_v2(ctrl, **take.settings)[take.cut], target_dbfs=-20)


def compare(take, ctrl, gold, cent, speaker):
    wav = render(take, ctrl)
    vec = descriptor(wav).ravel()
    other = "rms" if speaker == "bdl" else "bdl"
    direction = cent[speaker] - cent[other]
    axis = (vec-cent[other]) @ direction / (direction @ direction)
    return dict(mel_db=score(gold, wav), identity_axis=float(axis),
                own_distance=float(np.linalg.norm(vec-cent[speaker]))), wav


def band_shape(env):
    # Average log envelope within 24 bands, removing broadband level frame by frame.
    hz = np.fft.rfftfreq(1024, 1/SR)
    edges = np.expm1(np.linspace(np.log1p(150/700), np.log1p(6200/700), 25))*700
    bands = np.stack([env[..., (hz>=lo)&(hz<hi)].mean(axis=-1) for lo,hi in zip(edges,edges[1:])], axis=-1)
    return bands-bands.mean(axis=-1, keepdims=True)


def enrollment_axes(banks):
    axes = {}
    for phone in set(banks["bdl"].by_phone).intersection(banks["rms"].by_phone):
        proto = {}
        for speaker in data.SPEAKERS:
            targets = banks[speaker].by_phone[phone][-1]
            if len(targets) < 8:
                break
            proto[speaker] = band_shape(cep_to_log_env(targets[:,:,:80].mean(axis=0), n_bins=513))
        if len(proto) == 2:
            axes[phone] = ((proto["bdl"]+proto["rms"])/2, proto["rms"]-proto["bdl"])
    return axes


def conditioned_identity(take, speaker, curves, axes):
    ph, phase, _ = labels(take.incoming, take.spans)
    phones = np.asarray([category(p) for p in ph[:,0]])
    keep = take.mask & take.release.voiced & (phase>=0.2) & (phase<=0.8) & np.isin(phones, list(axes))
    idx = np.flatnonzero(keep)
    assert len(idx) >= 8
    phase_bin = np.clip((phase[idx]*9).astype(int), 0, 8)
    midpoint = np.stack([axes[phones[i]][0][j] for i,j in zip(idx, phase_bin)])
    direction = np.stack([axes[phones[i]][1][j] for i,j in zip(idx, phase_bin)])
    denom = np.sum(direction**2)
    sign = 1 if speaker == "rms" else -1
    return len(idx), {name:float(2*sign*np.sum((band_shape(env[idx])-midpoint)*direction)/denom)
                      for name,env in curves.items()}


def identity_errors(rows):
    return {name:float(np.mean([abs(r["context_identity"][name]-r["context_identity"]["recorded"])
                                for r in rows])) for name in rows[0]["context_identity"]}


def main():
    OUT.mkdir(exist_ok=True)
    assert json.loads((BANK/"locked.json").read_text("utf8"))["selected"] == MODE
    split, items = data.load_split(), data.by_key(data.load_manifest())
    fit_ids = split["enroll_indices"][:24]
    gallery_ids = split["test_indices"]
    frozen = json.loads((SAMPLES/"arctic_fresh_texts/frozen_texts.json").read_text("utf8"))
    tests = frozen["rows"][:12]
    assert {i["sentence"] for i in tests}.isdisjoint(fit_ids + gallery_ids)
    assert {i["text"].casefold().strip() for i in tests}.isdisjoint(
        {items["bdl", sid]["text"].casefold().strip() for sid in fit_ids + gallery_ids})
    cent = {s: np.mean([describe(data.REPO/items[s, uid]["path"]) for uid in gallery_ids], axis=0)
            for s in data.SPEAKERS}
    rows = []
    studio = Inputs()
    for speaker in data.SPEAKERS:
        model = PhoneModel.load(BANK/f"test_{speaker}_output.npz")
        bank = LabeledBank.load(BANK/f"test_{speaker}_bank.npz")
        gram = np.zeros((model.weights.shape[0], model.weights.shape[0]))
        cross = np.zeros((len(gram), 80))
        for idx, sid in enumerate(fit_ids):
            item = items[speaker, sid]
            take = get_take(studio, model, bank, speaker, item, data.REPO/item["path"])
            g, c = equations(take)
            gram += g
            cross += c
            if idx%8 == 7:
                print(speaker, "fit", idx+1, flush=True)
        shared = refit(model, gram, cross, 48)
        for idx, item in enumerate(tests):
            sid = item["sentence"]
            take = get_take(studio, model, bank, speaker, item,
                            SAMPLES/"arctic_fresh_texts"/"recordings"/f"{speaker}_{sid}.wav")
            g, c = equations(take)
            fitted = refit(model, g, c, 0.5)
            controls = {"release": take.release, "fixed_fit": generate(
                take.incoming, take.spans, None, bank, [MODE], shared)[MODE],
                "same_take_weights": generate(take.incoming, take.spans, None, bank, [MODE], fitted)[MODE],
                "free_shape_on_supported_frames": exchange_envelope(take.release, take.target, take.mask)}
            metrics, waves = {}, {}
            gold = mel_frames(take.real, SR)
            for name, ctrl in controls.items():
                metrics[name], waves[name] = compare(take, ctrl, gold, cent, speaker)
            assert np.allclose(waves["release"], _rms_norm(take.wave[take.cut], target_dbfs=-20), atol=1e-6)
            other = "rms" if speaker == "bdl" else "bdl"
            direction = cent[speaker] - cent[other]
            natural = float((descriptor(take.real).ravel()-cent[other])@direction/(direction@direction))
            rows.append(dict(speaker=speaker, sid=sid, conditions=metrics, reference_axis=natural,
                             supported_fraction=float(take.mask.mean())))
            if idx == 0:
                for name, wave in {**waves, "real":take.real}.items():
                    (OUT/f"{speaker}_{sid}_{name}.wav").write_bytes(engine.encode_wav_bytes(wave))
            print(speaker, sid, [round(v["mel_db"], 3) for v in metrics.values()], flush=True)
    summary = {m:{k:float(np.mean([r["conditions"][m][k] for r in rows])) for k in rows[0]["conditions"][m]}
               for m in rows[0]["conditions"]}
    summary["natural"] = {"identity_axis":float(np.mean([r["reference_axis"] for r in rows]))}
    write_json(OUT/"results.json", dict(
        method="Frozen output_energy_shape, actual full PhoneModel design and original 80/20 path. Change only the 80 envelope weight columns of the production matrix. Preserve pre-existing profile, label bank, output voicing, pitch, BAP, per-frame total envelope power and all synthesis settings. fixed_fit: one residual refit on 24 enrollment lines per target speaker, ridge 48, no test audio needed to predict. same_take_weights: one weight matrix fitted on evaluated recording itself, ridge 0.5. This is a constructive feasibility witness for each phrase, not an optimum or one deployable per-speaker fit. free_shape_on_supported_frames: direct measured same-take shape restricted to speech and valid aligned phone frames; outside uses release. All output-waveform metrics re-evaluate production clipping, smoothing and mixing. Fit and alignment share the target only in oracle conditions. Identity axis is a projection on independent old40-real speaker centroids (own center 1, opposite center 0). No listening labels.",
        enrollment=fit_ids, gallery=gallery_ids, rows=rows, summary=summary))
    print(json.dumps(summary,indent=2),flush=True)
    pooled_feasibility()


def pooled_feasibility():
    # One set of permissible weights for all the tested texts from each speaker.
    # Cross-validating the very same fit distinguishes feasible from transferable.
    payload = json.loads((OUT/"results.json").read_text("utf8"))
    ids = {row["sid"] for row in payload["rows"]}
    frozen = json.loads((SAMPLES/"arctic_fresh_texts/frozen_texts.json").read_text("utf8"))
    tests = [r for r in frozen["rows"] if r["sentence"] in ids]
    items = data.by_key(data.load_manifest())
    cent = {s: np.mean([describe(data.REPO/items[s, uid]["path"]) for uid in payload["gallery"]], axis=0)
            for s in data.SPEAKERS}
    rows = {(r["speaker"], r["sid"]):r for r in payload["rows"]}
    studio = Inputs()
    banks = {s:LabeledBank.load(BANK/f"test_{s}_bank.npz") for s in data.SPEAKERS}
    axes = enrollment_axes(banks)
    for speaker in data.SPEAKERS:
        model = PhoneModel.load(BANK/f"test_{speaker}_output.npz")
        bank = banks[speaker]
        examples = []
        for item in tests:
            sid = item["sentence"]
            take = get_take(studio, model, bank, speaker, item,
                            SAMPLES/"arctic_fresh_texts"/"recordings"/f"{speaker}_{sid}.wav")
            examples.append((sid, take, *equations(take)))
        gram = sum(e[2] for e in examples)
        cross = sum(e[3] for e in examples)
        pooled = refit(model, gram, cross, 5.0)
        for idx, (sid, take, g, c) in enumerate(examples):
            leave_one_out = refit(model, gram-g, cross-c, 5.0)
            gold = mel_frames(take.real, SR)
            take_model = refit(model, g, c, 0.5)
            one = generate(take.incoming, take.spans, None, bank, [MODE], take_model)[MODE]
            curves = {"current":take.release.log_env, "single_seen":one.log_env, "recorded":take.target}
            for name, fitted in (("pooled_seen_weights", pooled), ("pooled_other_texts", leave_one_out)):
                ctrl = generate(take.incoming, take.spans, None, bank, [MODE], fitted)[MODE]
                curves[name] = ctrl.log_env
                metrics, wav = compare(take, ctrl, gold, cent, speaker)
                rows[speaker,sid]["conditions"][name] = metrics
                if idx == 0:
                    (OUT/f"{speaker}_{sid}_{name}.wav").write_bytes(engine.encode_wav_bytes(wav))
            n, by_condition = conditioned_identity(take, speaker, curves, axes)
            rows[speaker,sid]["context_identity_frames"] = n
            rows[speaker,sid]["context_identity"] = by_condition
        print(speaker, "shared witness finished", flush=True)
    names = list(payload["rows"][0]["conditions"])
    resample = np.random.default_rng(20261129).integers(len(tests), size=(5000, len(tests)))
    for name in names:
        records = [r["conditions"][name] for r in payload["rows"]]
        summary = {k:float(np.mean([r[k] for r in records])) for k in records[0]}
        savings = np.asarray([np.mean([rows[s, t["sentence"]]["conditions"]["release"]["mel_db"] -
            rows[s, t["sentence"]]["conditions"][name]["mel_db"] for s in data.SPEAKERS]) for t in tests])
        summary["gain_over_release_db"] = float(savings.mean())
        summary["paired_by_text_gain_ci95"] = np.quantile(savings[resample].mean(1), [.025,.975]).tolist()
        summary["texts_better"] = int(sum(savings>0))
        payload["summary"][name] = summary
    if "pooled_seen_weights:" not in payload["method"]:
        payload["method"] += " pooled_seen_weights: one additional weight matrix per speaker fitted jointly to all 12 test texts and evaluated in-sample, ridge 5. pooled_other_texts: the same operation with the scored sentence excluded, ridge 5, only other 11 recordings used. No mask from the scored take is used during rendering for either held-out fit."
    payload["context_identity_method"] = "Control-envelope observable. From each speaker's separate 200-enrollment bank, form mean centered 24-band log shapes (150-6200 Hz) for each phone and 1 of 9 phases. A phone needs 8+ tokens per speaker. For voiced central (20-80% duration) supported frames of each test phone, project test shapes relative to the enrollment midpoint onto the enrollment contrast, positive towards target. Equal weight for each speaker/text, position normalized so ideal enrollment prototypes score 1, opposite prototypes -1; measured unseen recordings estimate achievable observed contrast. A same-take witness consumes that take for fitting, but the identity directions themselves never use test recordings. No listening judgement."
    context = {name:float(np.mean([r["context_identity"][name] for r in payload["rows"]]))
               for name in payload["rows"][0]["context_identity"]}
    payload["context_identity_summary"] = context
    payload["context_identity_mae_to_each_of_24_real_takes"] = identity_errors(payload["rows"])
    print("context identity:",context,flush=True)
    write_json(OUT/"results.json", payload)
    print(json.dumps(payload["summary"],indent=2),flush=True)


if __name__ == "__main__":
    main()
