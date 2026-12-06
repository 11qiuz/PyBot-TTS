"""Run the M14 same-sentence control replacements on the real and M12 clocks."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import pickle
from time import perf_counter
from unittest.mock import patch
import zlib

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, HOP, N_CEP, REPO_ROOT, SR
from exp_20_pybot_larynx.acoustics.knowledge import _interp_phase_bins
from exp_20_pybot_larynx.acoustics.knowledge_stage5 import _interp_phase_bins_cubic
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames, score
from exp_20_pybot_larynx.clone.probe_english_envelope import exchange_envelope, log_level
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.clone.profile import extract_clone_profile_from_wavs
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env, log_env_to_cep, retime
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_20_pybot_larynx.multilingual import renderer
from exp_20_pybot_larynx.multilingual.build_sf_native_multilingual_kb import _bin_segment
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import N_BINS_M, _BIN_CENTERS_M
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent, lookup_ipa_info
from exp_v5_eval.metrics import check_wav_sanity

from .m14_data import AUDITION_IDS, ReferenceAlignmentError, analyze, corpus, reference_spans, train_english_aligner


OUT = EXP_DIR / "samples/m14_naturalness"
PROFILE_OPTIONS = dict(
    quality_tier="hq", base_policy="auto", deep_habit=False, xling_clone=True,
    habit_strength=0.35, clone_strength=0.90, return_events=True,
)
DB_PER_NEPER = 20.0 / np.log(10.0)


@dataclass
class Baseline:
    wave: np.ndarray
    control: LarynxControl
    events: list[PhoneEvent]
    kwargs: dict
    seconds: float
    base_id: str

    @property
    def spans(self):
        return np.asarray([(e.start_fr, e.end_fr) for e in self.events])


@dataclass
class Paired:
    wave: np.ndarray
    real: LarynxControl
    spans: np.ndarray
    carrier: LarynxControl
    speech: np.ndarray
    matched: np.ndarray
    vowel: np.ndarray


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    local = path.with_suffix(".tmp")
    local.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    local.replace(path)


def profile_for(speaker, paths):
    return extract_clone_profile_from_wavs(paths, name=speaker, profile_id=f"m14_{speaker}_{len(paths)}")


def seed_for(key):
    return zlib.crc32(key.encode("utf-8")) % 1_000_000


def render_baseline(text, lang, profile, seed, *, controls_only=False):
    captured = []

    def tap(control, **kwargs):
        captured.append(kwargs)
        if controls_only:
            count = control.n_samples if control.n_samples is not None else len(control.voiced) * control.hop
            return np.zeros(count)
        return synthesize_larynx_v2(control, **kwargs)

    started = perf_counter()
    with patch.object(renderer, "synthesize_larynx_v2", tap):
        wave, ctrl, meta = renderer.synthesize_multilingual_native(
            text, target_profile=profile, target_enroll_lang=lang, seed=seed, **PROFILE_OPTIONS,
        )
    elapsed = perf_counter() - started
    events = [e for e in meta["events"] if not e.is_pause]
    if len(captured) != 1 or not events or {e.lang for e in events} != {lang}:
        raise ValueError(f"M14 expects one monolingual {lang} render")
    hq = meta["clone"].get("scaled_timbre_field", {})
    if not hq.get("local_expert_field"):
        raise ValueError(f"M12 local experts were not applied: {list(meta['clone'])}")
    return Baseline(wave, ctrl, events, captured[0], elapsed, meta["base_id"])


def _time_map(dest_count, src_count, dest_spans, src_spans):
    """Map corresponding phone and silence intervals without stretching adjacent phones through pauses."""
    pos = np.zeros(dest_count, dtype=np.float64)
    valid = np.zeros(dest_count, dtype=bool)
    dest_stops = [0, *dest_spans.ravel(), dest_count]
    src_stops = [0, *src_spans.ravel(), src_count]
    for a, b, s, e in zip(dest_stops, dest_stops[1:], src_stops, src_stops[1:]):
        if b <= a or e <= s:
            continue
        fraction = (np.arange(b - a) + 0.5) / (b - a)
        pos[a:b] = np.clip(s + fraction * (e - s) - 0.5, s, e - 1)
        valid[a:b] = True
    return pos, valid


def put_on_clock(source, src_spans, dest, dest_spans):
    pos, covered = _time_map(len(dest.voiced), len(source.voiced), dest_spans, src_spans)
    control = retime(source, pos, dest.n_samples)
    control.voiced[~covered] = False
    control.f0_hz[~covered] = 0.0
    control.bap[~covered] = 0.995
    control.log_env[~covered] = -16.0
    return control


def pair(case, data, aligner, baseline):
    wave, real = analyze(case)
    spans = reference_spans(case, data, aligner, wave, real, baseline.events)
    return pair_on_spans(wave, real, spans, baseline, case.key)


def pair_on_spans(wave, real, spans, baseline, key):
    carrier = put_on_clock(baseline.control, baseline.spans, real, spans)
    phone = np.zeros(len(real.voiced), dtype=bool)
    vowel = phone.copy()
    for event, (a, b) in zip(baseline.events, spans):
        phone[a:b] = True
        if event.is_vowel:
            vowel[a:b] = True
    level = log_level(real.log_env)[:, 0]
    threshold = np.percentile(level[phone], 90) - 34.0 / DB_PER_NEPER
    speech = phone & (real.voiced | (level > threshold))
    matched = speech & (real.voiced == carrier.voiced)
    if int(matched.sum()) < 20:
        raise ReferenceAlignmentError(f"Too few matched speech frames in {key}")
    return Paired(wave, real, spans, carrier, speech, matched, vowel)


def render(control, kwargs):
    return np.asarray(synthesize_larynx_v2(control, **kwargs), dtype=np.float64)


def coverage(paired):
    voiced, vowel = paired.real.voiced, paired.vowel
    regions = {
        "vowels": paired.speech & voiced & vowel,
        "other_voiced": paired.speech & voiced & ~vowel,
        "unvoiced": paired.speech & ~voiced,
    }
    return {
        tag: {"matched": int(np.count_nonzero(paired.matched & frames)), "total": int(frames.sum())}
        for tag, frames in regions.items()
    }


def energy_delta(carrier, donor, mask):
    gap = (log_level(donor.log_env) - log_level(carrier.log_env))[:, 0]
    return gap[mask] - np.median(gap[mask])


def five_bin_envelope(real, events, spans):
    result = real.log_env.copy()
    reference_level = np.median(real.log_env[real.voiced, :256]) if real.voiced.any() else 0.0
    cep = log_env_to_cep(real.log_env - reference_level, n_cep=N_CEP)
    for event, (a, b) in zip(events, spans):
        bins = _bin_segment(cep[a:b], N_BINS_M).astype(np.float16).astype(np.float64)
        u = np.linspace(0.0, 1.0, b - a) if b > a + 1 else np.array([0.5])
        info = lookup_ipa_info(event.ipa)
        interp = _interp_phase_bins if info.manner in ("stop", "affricate") else _interp_phase_bins_cubic
        coarse = interp(bins[:, :24], u, _BIN_CENTERS_M)
        fine = _interp_phase_bins(bins[:, 24:], u, _BIN_CENTERS_M)
        result[a:b] = cep_to_log_env(np.column_stack((coarse, fine))) + reference_level
    return result


def phone_regions(paired):
    """Choose equal numbers of edge and core frames inside each phone and voicing class."""
    edge = np.zeros_like(paired.matched)
    core = np.zeros_like(paired.matched)
    for a, b in paired.spans:
        all_indices = np.arange(a, b)
        distance = np.minimum(all_indices - a, b - 1 - all_indices)
        for voiced in (True, False):
            use = paired.matched[a:b] & (paired.real.voiced[a:b] == voiced)
            indices, order = all_indices[use], np.argsort(distance[use], kind="stable")
            count = min(4, len(indices) // 3)
            if count:
                edge[indices[order[:count]]] = True
                core[indices[order[-count:]]] = True
    return edge, core


def wave_metrics(wave, reference_mel):
    if not np.isfinite(wave).all():
        raise ValueError("Non-finite audio")
    prepared = visible_wave(wave)
    return {"mel_lsd_db": score(reference_mel, prepared), "duration_s": len(wave) / SR}


def equalized_wavs(out, sounds, active_samples=None, *, target_db=-20.0):
    duration = active_samples or {name: (0, len(wave)) for name, wave in sounds.items()}
    levels = {name: np.sqrt(np.mean(wave[slice(*duration[name])] ** 2)) for name, wave in sounds.items()}
    if min(levels.values()) < 1e-7:
        raise ValueError("Silent listening condition")
    common_level = min(10 ** (target_db / 20), *(0.95 * levels[k] / np.max(np.abs(y)) for k, y in sounds.items()))
    out.mkdir(parents=True, exist_ok=True)
    for name, wave in sounds.items():
        wave = wave * (common_level / levels[name])
        result = check_wav_sanity(wave, SR)
        if not result["ok"]:
            raise ValueError(f"{out.name}/{name}: {result['issues']}")
        sf.write(out / f"{name}.wav", wave, SR, subtype="PCM_16")
    return float(20 * np.log10(common_level))


def diagnostics(case, data, aligner, profile, out):
    seed = seed_for(case.key)
    base = render_baseline(case.text, case.lang, profile, seed)
    replay = render(base.control, base.kwargs)
    m12_gain = min(10 ** (-19.5 / 20) / np.sqrt(np.mean(replay ** 2) + 1e-18), 0.96 / np.max(np.abs(replay)))
    max_replay_error = float(np.max(np.abs(base.wave - m12_gain * replay)))
    if max_replay_error > 5e-13:
        raise ValueError(f"{case.key}: M12 replay differs by {max_replay_error}")
    paired = pair(case, data, aligner, base)
    real, clock, matched = paired.real, paired.carrier, paired.matched
    shape = exchange_envelope(clock, real.log_env, matched)
    level = clock.copy()
    both = shape.copy()
    gain = energy_delta(clock, real, matched)
    level.log_env[matched] += gain[:, None]
    both.log_env[matched] += gain[:, None]
    if not np.allclose(log_level(shape.log_env), log_level(clock.log_env), rtol=0.0, atol=1e-12):
        raise ValueError("The shape-only experiment altered frame power")

    pitch = clock.copy()
    pitch.f0_hz[paired.speech] = real.f0_hz[paired.speech]
    pitch.voiced[paired.speech] = real.voiced[paired.speech]
    bap = clock.copy()
    bap.bap[matched] = real.bap[matched]
    both_bap = both.copy()
    both_bap.bap[matched] = real.bap[matched]
    back = put_on_clock(real, paired.spans, base.control, base.spans)
    roundtrip = put_on_clock(back, base.spans, real, paired.spans)
    # Reference pauses are identical in the original and round-trip controls.
    in_phone = np.zeros_like(matched)
    for a, b in paired.spans:
        in_phone[a:b] = True
    for field in ("f0_hz", "voiced", "log_env", "bap"):
        getattr(roundtrip, field)[~in_phone] = getattr(real, field)[~in_phone]
    five = exchange_envelope(clock, five_bin_envelope(real, base.events, paired.spans), matched)
    five.log_env[matched] += gain[:, None]
    edge, core = phone_regions(paired)

    options = {
        "clock": clock, "shape": shape, "level": level, "shape_level": both, "pitch": pitch, "bap": bap,
        "shape_level_bap": both_bap, "c0_m12": real, "c0_roundtrip": roundtrip,
        "five": five, "edge": exchange_envelope(clock, real.log_env, edge), "core": exchange_envelope(clock, real.log_env, core),
    }
    tracked = {name: render(ctrl, base.kwargs) for name, ctrl in options.items()}
    waves = {"real": paired.wave, "c0": render(real, {"seed": seed}), "m12": base.wave, **tracked}
    if any(len(v) != len(paired.wave) for k, v in waves.items() if k != "m12"):
        raise ValueError(f"{case.key}: diagnostic waveforms disagree on the real clock")
    real_span = [int(paired.spans[0, 0] * HOP), min(len(paired.wave), int(paired.spans[-1, 1] * HOP))]
    m12_span = [int(base.spans[0, 0] * HOP), min(len(base.wave), int(base.spans[-1, 1] * HOP))]
    normalized_at = equalized_wavs(out / "wavs" / case.key, waves, {k: m12_span if k == "m12" else real_span for k in waves})
    reference_mel = mel_frames(visible_wave(paired.wave), SR)
    results = {name: wave_metrics(wave, reference_mel) for name, wave in waves.items() if name != "real"}
    paired_voiced = matched & real.voiced
    pitch_error = np.mean(np.abs(12 * np.log2(clock.f0_hz[paired_voiced] / real.f0_hz[paired_voiced]))) if paired_voiced.any() else None
    return {
        "key": case.key, "uid": case.uid, "lang": case.lang, "speaker": case.speaker,
        "text": case.text, "annotation": case.annotation, "seed": seed, "base": base.base_id,
        "measures": results, "coverage": coverage(paired), "edge_and_core_frames": int(edge.sum()),
        "m12_render_seconds": base.seconds, "m12_replay_max_abs": max_replay_error, "listening_rms_dbfs": normalized_at,
        "annotated_span_duration_ratio": (m12_span[1] - m12_span[0]) / (real_span[1] - real_span[0]),
        "matched_pitch_mae_semitones": float(pitch_error) if pitch_error is not None else None,
        "timeline": [{"ipa": ev.ipa, "m12": s.tolist(), "real": t.tolist()} for ev, s, t in zip(base.events, base.spans, paired.spans)],
        "wav_samples": {name: len(wave) for name, wave in waves.items()},
    }


def summary(rows):
    table = {}
    for lang in ("zh", "en"):
        cases = [r for r in rows if r["lang"] == lang]
        if not cases:
            continue
        metrics = {name: float(np.mean([r["measures"][name]["mel_lsd_db"] for r in cases])) for name in cases[0]["measures"]}
        table[lang] = {
            "n": len(cases), "mel_lsd_db_mean": metrics,
            "coverage": {
                label: {k: sum(r["coverage"][label][k] for r in cases) for k in ("matched", "total")}
                for label in cases[0]["coverage"]
            },
            "m12_replay_max_abs": max(r["m12_replay_max_abs"] for r in cases),
        }
    return table


def load_aligner(data):
    # Cache only the local, training-only aligner for subsequent evaluations.
    aligner_path = OUT / "english_aligner.pkl"
    if aligner_path.is_file():
        with aligner_path.open("rb") as stream:
            return pickle.load(stream)
    started = perf_counter()
    aligner = train_english_aligner(data)
    aligner_path.parent.mkdir(parents=True, exist_ok=True)
    with aligner_path.with_suffix(".tmp").open("wb") as stream:
        pickle.dump(aligner, stream)
    aligner_path.with_suffix(".tmp").replace(aligner_path)
    print(f"English aligner trained in {perf_counter() - started:.1f}s", flush=True)
    return aligner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "dev")
    args = parser.parse_args()
    data = corpus()
    aligner = load_aligner(data)
    cases = data.dev
    profiles = {sp: profile_for(sp, data.references[sp]) for sp in sorted({c.speaker for c in cases})}
    protocol = {
        "reference_paths": {
            speaker: [p.relative_to(REPO_ROOT).as_posix() for p in data.references[speaker]]
            for speaker in sorted(data.references)
        },
        "fitting_ids": sorted(c.key for c in data.train), "listening_ids": AUDITION_IDS,
        "development_ids": [c.key for c in data.dev], "locked_ids": [c.key for c in data.test],
        "profile_options": PROFILE_OPTIONS, "hop_seconds": HOP / SR, "sample_rate": SR,
    }
    write_json(args.out / "protocol.json", protocol)
    rows = []
    for case in cases:
        row = diagnostics(case, data, aligner, profiles[case.speaker], args.out)
        rows.append(row)
        write_json(args.out / "rows" / f"{case.key}.json", row)
        print(case.key, {k: round(row["measures"][k]["mel_lsd_db"], 2) for k in ("m12", "clock", "shape_level", "pitch", "bap", "c0")}, flush=True)
    write_json(args.out / "summary.json", summary(rows))


if __name__ == "__main__":
    main()
