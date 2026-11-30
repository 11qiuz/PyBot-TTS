"""Use the released Arctic phone boundaries to learn per-reader control trajectories.

Reference time labels are used only when building the enrollment database.
The default comparison always renders the normal Studio baseline from text first.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from difflib import SequenceMatcher
import time

import numpy as np
from scipy.signal import resample_poly

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.arctic_spectral_calibration import acoustic_features, centered
from exp_20_pybot_larynx.clone.probe_arctic_phone import PhoneModel, capture, labels
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import (
    load_json,
    mel_frames,
    reference,
    score,
    write_json,
)
from exp_20_pybot_larynx.clone.probe_english_envelope import alignment_features, log_level
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile, extract_clone_profile_from_wavs
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep, retime
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from exp_v5_arch.crossling_frontend import ARPABET_TO_IPA
from pybot_webui import engine


LABS = data.OUT.parent / "arctic_phone_labels"
OUT = data.OUT.parent / "arctic_label_bank"
PHASE = (np.arange(9) + 0.5) / 9
MODES = (
    "regression",
    "bank",
    "mixed",
    "source",
    "bank_only",
    "source_energy",
    "whole_phone",
    "reader_clock",
)
OUTPUT_MODES = ("output", "output_energy", "output_energy_shape")


def category(p):
    # Unstressed vowels and reduced allophones can differ between the two frontends.
    return {"ɚ": "ɝ", "ə": "ʌ", "ɨ": "ɪ", "ɾ": "t", "l̩": "l", "m̩": "m", "n̩": "n", "ɡ": "g"}.get(p, p)


class LabelClockMismatch(ValueError):
    """The label file and local recording do not agree on the utterance duration."""


def read_lab(speaker, sid, length):
    filepath = LABS / speaker / f"{sid}.lab"
    labels = []
    previous = 0.0
    for line in filepath.read_text(encoding="utf8").splitlines():
        fields = line.split()
        if len(fields) < 3 or line.startswith("#"):
            continue
        end = float(fields[0])
        assert previous <= end + 1e-7, (filepath, end)
        if end > length / SR + 0.10:
            raise LabelClockMismatch(f"Label time {end:.3f} exceeds recording duration {length / SR:.3f}")
        sym = fields[2].upper()
        if sym not in ("PAU", "SIL", "SSIL", "H#", "BREATH"):
            known = {"AXR": "ɚ", "NX": "n", "HV": "h"}.get(sym, ARPABET_TO_IPA.get(sym))
            if known is None:
                raise ValueError(f"Unrecognized label {sym} in {filepath}")
            start_fr = int(np.ceil(previous * SR / HOP))
            end_fr = int(np.ceil(end * SR / HOP))
            if end_fr > start_fr:
                labels.append((category(known), start_fr, end_fr))
        previous = end
    assert labels
    if abs(previous - length / SR) >= 0.25:
        raise LabelClockMismatch(f"Labels end at {previous:.3f}, recording ends at {length / SR:.3f}")
    return labels


def match_labels(spans, observed):
    source = [category(s.phone) for s in spans]
    target = [s[0] for s in observed]
    matches = SequenceMatcher(a=source, b=target, autojunk=False)
    return [(a + i, b + i) for a, b, n in matches.get_matching_blocks() for i in range(n)]


def interp_rows(source, where):
    pos = np.clip(where, 0, len(source) - 1)
    low = pos.astype(int)
    high = np.minimum(low + 1, len(source) - 1)
    return source[low] + (pos - low)[:, None] * (source[high] - source[low])


def sample(ctrl, interval, phase):
    start, end = interval
    frames = np.clip(start + phase * (end - start) - 0.5, 0, len(ctrl.voiced) - 1)
    chosen = np.rint(frames).astype(int)
    env = interp_rows(ctrl.log_env, frames)
    return env, ctrl.voiced[chosen], ctrl.f0_hz[chosen], interp_rows(ctrl.bap, frames)


def frame_features(spans, ctrl, i):
    s = spans[i]
    ph = [category(s.phone)]
    for j in (i - 1, i + 1):
        adjacent = 0 <= j < len(spans) and max(s.start, spans[j].start) - min(s.end, spans[j].end) <= 3
        ph.append(category(spans[j].phone) if adjacent else "#")
    dur = s.end - s.start
    return tuple(ph), np.log(max(1, dur))


class LabeledBank:
    def __init__(self, tokens):
        self.by_phone = {}
        for key, group in tokens.items():
            cats = np.array([g[0] for g in group])
            self.by_phone[key] = cats, *[np.stack([g[i] for g in group]) for i in (1, 2, 3)]

    def save(self, path):
        phones = sorted(self.by_phone)
        payload = {"phones": np.asarray(phones)}
        for i, phone in enumerate(phones):
            for field, arr in zip(("contexts", "duration", "signature", "targets"), self.by_phone[phone]):
                payload[f"{field}_{i}"] = arr
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path):
        obj = cls({})
        with np.load(path, allow_pickle=False) as data:
            for i, phone in enumerate(data["phones"]):
                obj.by_phone[str(phone)] = tuple(
                    data[f"{f}_{i}"] for f in ("contexts", "duration", "signature", "targets")
                )
        return obj

    def predict(self, ctrl, spans):
        predicted = ctrl.copy()
        original_level = log_level(ctrl.log_env)
        relative_levels = original_level.copy()
        duration_scales = {}
        for i, s in enumerate(spans):
            cats, duration = frame_features(spans, ctrl, i)
            available = self.by_phone.get(cats[0])
            if available is None or s.end <= s.start:
                continue
            others, length, signature, target = available
            baseline = sample(ctrl, (s.start, s.end), PHASE)[0]
            feat = log_env_to_cep(centered(baseline), n_cep=12)[:, 1:]
            distance = np.mean(np.abs(signature - feat[None, :, :]), axis=(1, 2)) / 3.0
            distance += 0.85 * (others[:, 1] != cats[1]) + 0.85 * (others[:, 2] != cats[2])
            distance += 0.5 * np.abs(length - duration)
            keep = np.argsort(distance, kind="stable")[:16]
            weights = np.exp(-1.5 * (distance[keep] - distance[keep].min()))
            curve = np.tensordot(weights / weights.sum(), target[keep], axes=1)
            n = s.end - s.start
            y = interp_rows(curve, ((np.arange(n) + 0.5) / n) * len(PHASE) - 0.5)
            sl = slice(s.start, s.end)
            env = cep_to_log_env(y[:, :80], n_bins=ctrl.log_env.shape[1])
            predicted.log_env[sl] = env + original_level[sl] - log_level(env)
            relative_levels[sl, 0] = y[:, 80]
            voiced = y[:, 82] >= 0.5
            predicted.voiced[sl] = voiced
            predicted.f0_hz[sl] = np.where(
                voiced, np.exp(np.clip(y[:, 81], np.log(55.0), np.log(330.0))), 0.0
            )
            predicted.bap[sl] = np.clip(y[:, 83:89], 0.005, 0.99)
            duration_scales[s.start] = float(np.exp(np.clip(curve[:, 89].mean(), -0.43, 0.43)))
        return predicted, relative_levels, duration_scales


def training(studio, profile, item, tokens):
    clip, _, ctrl, _, spans = capture(studio, profile, item)
    # Preserve the original sample clock. All labels refer to the full PCM with leading silence.
    wave = data.read_wav_24k(data.REPO / item["path"])
    real = measured_controls(_rms_norm(wave))
    truth = read_lab(item["speaker"], item["sentence"], len(wave))
    matches = match_labels(spans, truth)
    ph, phase, dur = labels(ctrl, spans)
    x = acoustic_features(ctrl)
    all_ref_frames = []
    for a, b in matches:
        _, s, e = truth[b]
        all_ref_frames.extend(range(s, min(len(real.voiced), e)))
    real_level = log_level(real.log_env)
    central_real = np.median(real_level[all_ref_frames])
    central_ctrl = np.median(log_level(ctrl.log_env[ph[:, 0] != "#"]))
    f0_med = np.median(real.f0_hz[real.voiced])
    inputs, observations = [], []
    for a, b in matches:
        span = spans[a]
        start, end = (truth[b][1], min(len(real.voiced), truth[b][2]))
        count = span.end - span.start
        if end - start < 3 or count < 2:
            continue
        frame = np.arange(span.start, span.end, 2)
        env, voi, hz, bap = sample(real, (start, end), phase[frame])
        delta = log_env_to_cep(centered(env) - centered(ctrl.log_env[frame]), n_cep=80)
        gain = (log_level(env) - central_real) - (log_level(ctrl.log_env[frame]) - central_ctrl)
        pitch = np.where(voi, np.log(np.maximum(hz, 50.0)), np.nan)
        observations.append(np.column_stack([delta, gain, pitch, voi, bap]))
        inputs.append(frame)
        target, voice, pitch, noise = sample(real, (start, end), PHASE)
        # Fill missing pitch anchors with neighboring voiced anchors to permit averaging.
        voiced = np.flatnonzero(voice)
        lp = (
            np.interp(np.arange(len(PHASE)), voiced, np.log(pitch[voiced]))
            if len(voiced)
            else np.full(len(PHASE), np.log(f0_med))
        )
        inst = np.column_stack(
            [
                log_env_to_cep(centered(target), n_cep=80),
                log_level(target) - central_real + central_ctrl,
                lp,
                voice,
                noise,
                np.full(len(PHASE), np.log((end - start) / count)),
            ]
        )
        cat, duration = frame_features(spans, ctrl, a)
        carrier = sample(ctrl, (span.start, span.end), PHASE)[0]
        sig = log_env_to_cep(centered(carrier), n_cep=12)[:, 1:]
        tokens[cat[0]].append((cat, duration, sig, inst.astype("f")))
    frames = np.concatenate(inputs)
    return (
        x[frames],
        ph[frames],
        phase[frames],
        dur[frames],
        ctrl.voiced[frames],
        np.concatenate(observations),
    ), (len(matches), len(spans))


def generate(ctrl, spans, regression, bank, branches, output_model=None):
    reg = regression.apply(ctrl, spans, False, 1.0) if any(m not in OUTPUT_MODES for m in branches) else None
    emitted = output_model.apply(ctrl, spans, False, 1.0) if output_model is not None else None
    if tuple(branches) == ("output",):
        return {"output": emitted}
    natural, level, duration_scales = bank.predict(ctrl, spans)
    old = log_level(ctrl.log_env)
    area = np.zeros(len(old), bool)
    for span in spans:
        area[span.start : span.end] = True
    mask = area & natural.voiced & ctrl.voiced
    shift = np.median(old[mask] - level[mask]) if mask.any() else 0.0
    result = {}
    for mode in branches:
        if mode in OUTPUT_MODES:
            out = emitted.copy()
            if mode == "output_energy_shape":
                env = 0.8 * out.log_env[area] + 0.2 * natural.log_env[area]
                out.log_env[area] = env + old[area] - log_level(env)
            if mode != "output":
                out.log_env[area] += 0.65 * np.clip(level[area] + shift - old[area], -1.5, 1.5)
            result[mode] = out
            continue
        out = reg.copy()
        blend = {
            "regression": 0.0,
            "mixed": 0.4,
            "source": 0.4,
            "source_energy": 0.4,
            "bank": 0.8,
            "bank_only": 1.0,
            "whole_phone": 1.0,
            "reader_clock": 1.0,
        }[mode]
        env = (1.0 - blend) * reg.log_env + blend * natural.log_env
        out.log_env[area] = env[area] + old[area] - log_level(env[area])
        if mode in ("source", "source_energy", "whole_phone", "reader_clock"):
            out.log_env[area] += 0.65 * np.clip(level[area] + shift - old[area], -1.5, 1.5)
        if mode in ("source", "whole_phone", "reader_clock"):
            out.voiced[area] = natural.voiced[area]
            out.f0_hz[area] = natural.f0_hz[area]
            out.f0_hz[mask] = np.sqrt(ctrl.f0_hz[mask] * natural.f0_hz[mask])
            out.bap[area] = 0.75 * natural.bap[area] + 0.25 * ctrl.bap[area]
        if mode == "reader_clock":
            pos = []
            cursor = 0
            for s in spans:
                scale = duration_scales.get(s.start, 1.0)
                if s.end <= s.start:
                    continue
                pos.append(np.arange(cursor, s.start))
                pos.append(np.linspace(s.start, s.end - 1, max(1, round((s.end - s.start) * scale))))
                cursor = s.end
            pos.append(np.arange(cursor, len(ctrl.voiced)))
            positions = np.concatenate(pos)
            out = retime(out, positions, len(positions) * HOP)
        result[mode] = out
    return result


def audit_alignment(sp):
    items = data.by_key(data.load_manifest())
    sids = data.load_split()["enroll_indices"][:12]
    profile = VoiceCloneProfile.from_json((data.OUT / "profiles" / f"{sp}_n200.json").read_text("utf8"))
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    rows = []
    for sid in sids:
        item = items[sp, sid]
        clip, _, ctrl, _, spans = capture(studio, profile, item)
        wave = data.read_wav_24k(data.REPO / item["path"])
        real = data.active_region(wave)
        # active_region casts to float64; find the deterministic sample offset before casting.
        raw64 = np.asarray(wave, dtype=float)
        trimmed = data.active_region(raw64)
        offset = (trimmed.ctypes.data - raw64.ctypes.data) // raw64.itemsize
        assert np.array_equal(real, trimmed)
        real = _rms_norm(real)
        observed = measured_controls(real)
        x, _ = alignment_features(clip.samples, ctrl)
        y, _ = alignment_features(real, observed)
        di, si = _dtw_align_path(x, y)
        mapped = (
            np.bincount(di, weights=si, minlength=len(x)) / np.maximum(1, np.bincount(di, minlength=len(x)))
            + offset / HOP
        )
        lab = read_lab(sp, sid, len(wave))
        pairs = match_labels(spans, lab)
        errors, hits, total = [], 0, 0
        for i, j in pairs:
            s = spans[i]
            if s.end <= s.start:
                continue
            _, lo, hi = lab[j]
            pos = mapped[s.start : s.end]
            errors.extend([abs(pos[0] - lo), abs(pos[-1] - (hi - 1))])
            hits += int(((pos >= lo) & (pos < hi)).sum())
            total += len(pos)
        rows.append(
            dict(
                sid=sid,
                matched=len(pairs),
                n_text=len(spans),
                frames_inside_label=hits,
                frames=total,
                median_boundary_error_ms=float(np.median(errors) * 1000 * HOP / SR),
            )
        )
    result = dict(
        rows=rows,
        frames_inside_label_fraction=sum(r["frames_inside_label"] for r in rows)
        / sum(r["frames"] for r in rows),
        median_utterance_boundary_error_ms=float(np.median([r["median_boundary_error_ms"] for r in rows])),
    )
    OUT.mkdir(exist_ok=True, parents=True)
    write_json(OUT / f"alignment_{sp}.json", result)
    print(sp, result["frames_inside_label_fraction"], result["median_utterance_boundary_error_ms"])


def run(sp, part, wait_for_labels=False):
    OUT.mkdir(exist_ok=True, parents=True)
    items = data.by_key(data.load_manifest())
    split = data.load_split()
    shuffled = np.asarray(split["enroll_indices"])[
        np.random.default_rng(20261129).permutation(200)
    ].tolist()
    developing = part in ("dev", "combine_dev")
    if developing:
        train, evaluate = shuffled[8:104], shuffled[:8]
        profile = extract_clone_profile_from_wavs(
            [data.REPO / items[sp, s]["path"] for s in train[:12]], name=sp, profile_id=sp
        )
        branches = MODES if part == "dev" else OUTPUT_MODES
    else:
        train, evaluate = shuffled, split["test_indices"]
        profile_text = (data.OUT / "profiles" / f"{sp}_n200.json").read_text("utf8")
        profile = VoiceCloneProfile.from_json(profile_text)
        (OUT / f"{sp}_n200.json").write_text(profile_text, encoding="utf8")
        branches = []
        if part == "test":
            locked = load_json(OUT / "locked.json")
            branches = list(dict.fromkeys([locked["label_only_best"], locked["selected"]]))
    assert set(train).isdisjoint(evaluate) and set(split["test_indices"]).isdisjoint(shuffled)
    assert not {items[sp, s]["text"].strip().casefold() for s in train}.intersection(
        items[sp, s]["text"].strip().casefold() for s in evaluate
    )
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    prefix = "dev" if developing else "test"
    reg_file, bank_file = OUT / f"{prefix}_{sp}_reg.npz", OUT / f"{prefix}_{sp}_bank.npz"
    meta_file = OUT / f"{prefix}_{sp}_training.json"
    if part in ("test", "combine_dev") and meta_file.exists():
        saved = load_json(meta_file)
        assert saved["training"] == train and saved["profile_n"] == profile.n_clips
        regression = PhoneModel.load(reg_file)
        bank = LabeledBank.load(bank_file)
    else:
        regression, bank, saved = fit(studio, profile, items, sp, train, wait_for_labels)
        regression.save(reg_file)
        bank.save(bank_file)
        write_json(meta_file, saved)
    if part == "train":
        return
    output_model = None
    if any(k in OUTPUT_MODES for k in branches):
        output_model = PhoneModel.load(OUT.parent / "arctic_phone_output" / f"{prefix}_{sp}_joint.npz")
        if part == "test":
            output_model.save(OUT / f"test_{sp}_output.npz")
    evaluate_split(
        studio, profile, items, sp, part, train, evaluate, regression, bank, saved, branches, output_model
    )


def fit(studio, profile, items, sp, train, wait_for_labels):
    collected = {}
    skipped = {}
    while len(collected) < len(train):
        ready = [sid for sid in train if sid not in collected and (LABS / sp / f"{sid}.lab").is_file()]
        if not ready:
            if not wait_for_labels:
                raise FileNotFoundError(f"Missing {len(train) - len(collected)} enrollment label files")
            time.sleep(4)
            continue
        for sid in ready:
            utt_tokens = defaultdict(list)
            try:
                one, count = training(studio, profile, items[sp, sid], utt_tokens)
                collected[sid] = one, count, utt_tokens
            except LabelClockMismatch as exc:
                skipped[sid] = str(exc)
                collected[sid] = None
            if len(collected) % 20 == 0:
                print(sp, "extracted", len(collected), "of", len(train), flush=True)
    examples, counts, tokens = [], [], defaultdict(list)
    for sid in train:
        if sid in skipped:
            continue
        one, count, utt_tokens = collected.pop(sid)
        examples.append(one)
        counts.append(count)
        for key, group in utt_tokens.items():
            tokens[key].extend(group)
    regression = PhoneModel.fit(examples, "joint")
    bank = LabeledBank(tokens)
    saved = dict(
        training=train,
        skipped_clock_mismatch=skipped,
        profile_n=profile.n_clips,
        matched_phones=np.sum(counts, axis=0).tolist(),
        phone_tokens={k: len(v) for k, v in tokens.items()},
    )
    return regression, bank, saved


def evaluate_split(
    studio, profile, items, sp, part, train, evaluate, regression, bank, saved, branches, output_model=None
):
    rows = []
    for sid in evaluate:
        item = items[sp, sid]
        clip, onsets, ctrl, settings, spans = capture(studio, profile, item)
        base = _active_slice(clip.samples, None, None)
        start = (base.ctypes.data - clip.samples.ctypes.data) // base.itemsize
        cut = slice(start, start + len(base))
        waves = {"studio": _rms_norm(base)}
        for key, changed in generate(ctrl, spans, regression, bank, branches, output_model).items():
            wav = synthesize_larynx_v2(changed, **settings)
            if key != "reader_clock":
                engine.soften_mixed_onset_levels(wav, changed, onsets)
            wav = engine.normalize_audio(wav, target_dbfs=clip.params["target_dbfs"])
            waves[key] = _rms_norm(_active_slice(wav, None, None) if key == "reader_clock" else wav[cut])
        real = reference(item)
        feat = mel_frames(real, SR)
        row = dict(speaker=sp, sid=sid, scores={k: score(feat, v) for k, v in waves.items()})
        if part == "test":
            low = mel_frames(resample_poly(real, 1, 2), SR // 2)
            row["below_6khz_db"] = {
                k: score(low, resample_poly(v, 1, 2), SR // 2) for k, v in waves.items()
            }
            for key, wave in waves.items():
                (OUT / f"{sp}_{sid}_{key}.wav").write_bytes(engine.encode_wav_bytes(wave))
        rows.append(row)
    means = {k: float(np.mean([r["scores"][k] for r in rows])) for k in rows[0]["scores"]}
    write_json(
        OUT / f"{part}_{sp}.json",
        dict(
            train=train,
            evaluate=evaluate,
            matched_phones=saved["matched_phones"],
            phone_tokens=saved["phone_tokens"],
            means=means,
            rows=rows,
        ),
    )
    print(sp, part, means, flush=True)


def summarize():
    splits = {sp: load_json(OUT / f"test_{sp}.json") for sp in data.SPEAKERS}
    locked = load_json(OUT / "locked.json")
    modes = list(dict.fromkeys([locked["label_only_best"], locked["selected"]]))
    shared = splits[data.SPEAKERS[0]]["evaluate"]
    assert all(obj["evaluate"] == shared for obj in splits.values())
    bootstrap = np.random.default_rng(123).integers(len(shared), size=(8000, len(shared)))
    result = {"texts": len(shared), "speakers": list(data.SPEAKERS)}
    for metric in ("scores", "below_6khz_db"):
        summary = {}
        output = np.asarray(
            [
                [
                    r[metric]["joint"]
                    for r in load_json(OUT.parent / "arctic_phone_output" / f"test_{sp}.json")["rows"]
                ]
                for sp in data.SPEAKERS
            ]
        )
        studio = np.asarray([[r[metric]["studio"] for r in splits[sp]["rows"]] for sp in data.SPEAKERS])
        for mode in modes:
            scores = np.asarray([[r[metric][mode] for r in splits[sp]["rows"]] for sp in data.SPEAKERS])
            entry = dict(
                mean=float(scores.mean()), by_speaker=dict(zip(data.SPEAKERS, scores.mean(axis=1).tolist()))
            )
            for name, comparison in (("studio", studio), ("output", output)):
                gain = comparison - scores
                ci = np.quantile(gain.mean(axis=0)[bootstrap].mean(axis=1), [0.025, 0.975])
                entry[name] = dict(
                    gain=float(gain.mean()), improved=int((gain > 0).sum()), ci95=ci.tolist()
                )
            summary[mode] = entry
        result[metric] = summary
    write_json(OUT / "paired_summary.json", result)
    print(result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("part", choices=["dev", "combine_dev", "lock", "train", "test", "audit", "summary"])
    ap.add_argument("--speaker", choices=data.SPEAKERS)
    ap.add_argument("--wait-for-labels", action="store_true")
    args = ap.parse_args()
    if args.part == "lock":
        m = {
            k: float(np.mean([load_json(OUT / f"dev_{sp}.json")["means"][k] for sp in data.SPEAKERS]))
            for k in MODES
        }
        label_only_best = min(m, key=m.get)
        for k in OUTPUT_MODES:
            m[k] = float(
                np.mean([load_json(OUT / f"combine_dev_{sp}.json")["means"][k] for sp in data.SPEAKERS])
            )
        write_json(
            OUT / "locked.json",
            dict(
                means=m,
                selected=min(m, key=m.get),
                label_only_best=label_only_best,
                kind="published_labels",
            ),
        )
        print(m)
    elif args.part == "summary":
        summarize()
    elif args.part == "audit":
        audit_alignment(args.speaker)
    else:
        run(args.speaker, args.part, args.wait_for_labels)
