"""Test whether three target clips carry personal context or only a generic speaker colour.

Run from the repository root:
    python -m exp_20_pybot_larynx.clone.probe_context_personal_calibration

The question is narrow. Three clips of the target can only be trusted for a small
number of numbers. So the corpus supplies the shape of a change and the target
supplies only how large it is.

Corpus side, held fixed while the target is scored
--------------------------------------------------
1. Position direction P. For each rime-tone, the half difference between the same
   sound at a phrase stop and inside a phrase. Two independent sources:
     Studio  the studio Mandarin speakers, measured through the same three-clip V10
             pipeline the target goes through.
     BZNSYP  the single 女 narrator, measured directly from the annotated corpus: each
             rime middle is cut from the harmonic envelope at 20 ms / 5 ms and the
             character's break level supplies the stop/keep decision.
2. Vowel direction V. For each rime, its speaker-free spectral colour relative to the
   other rimes, i.e. how that speaker changes a vowel when they change vowel identity.
   This is the direction the earlier 我 experiment found to be real.

Target side
-----------
Three enrolment clips give exactly one amplitude per direction, by least squares on
enrolment syllables. No per-line tuning, none for 我.

Scored against the unmodified V10 emitted shape, all conditions sharing one frozen
DTW path:

    v10        V10, no edit
    generic    V10 + 1.0 x P_bznsyp
    self       V10 + a_self x P_bznsyp
    wrong      V10 + a_wrong x P_bznsyp   (matched wrong speaker's own P table)
    flipped    V10 - a_self x P_bznsyp
    vowel      V10 + a_vowel_self x V_bznsyp

Six original recordings are held out whole. Held-out natural audio is opened only
after every condition has been frozen from text.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, HOP, SR
from exp_20_pybot_larynx.clone import probe_zh_final_coverage as coverage
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _read_wav, _rms_norm
from exp_20_pybot_larynx.clone.verify_studio_pairs import recordings_by_speaker
from exp_v15_bznsyp_tts.index_bznsyp_v15 import _read_text_graceful, read_bznsyp_wav_24k

BZNSYP = EXP_DIR.parent / "legacy" / "exp_v15_bznsyp_tts" / "bznsyp_data" / "BZNSYP"
OUTPUT = EXP_DIR / "samples" / "context_personal_calibration"
WRONG_NAMED = ("SSB0502", "SSB1593")
CONDITIONS = ("v10", "generic", "self", "wrong", "flipped", "vowel")
GRID = np.geomspace(250, 4500, 24)
MIN_MID_SHARE = .20        # smallest audible share of a threshold syllable
BZ_MAX_PER_CELL = 32       # BZNSYP exemplars per (rime, tone, region) cell
BZ_MIN_CELL = 20           # cells below this are not used
BZ_MAX_LINES = 900         # corpus lines measured, keeps one pass near half a minute
BZ_MIDDLE = (.35, .65)     # rime middle used for a BZNSYP syllable
MIN_FOLD_SYLLABLES = 4     # paired syllables a fold needs before its amplitude is used
CACHE = OUTPUT / "cache.npz"
ST_MIN_SYLLABLES = 6       # studio syllables needed before a cell counts
MIN_TARGET = 3             # enrolment syllables needed to fit one amplitude
MIN_WRONG = 8              # enrolment syllables a matched wrong speaker must share


# ---------------------------------------------------------------- helpers


def rms(vector):
    return float(np.sqrt(np.mean(np.square(vector))))


def centre(stack):
    return np.mean(np.stack(stack), axis=0)


def band_shape(env):
    return coverage.frame_shape(env)


def median_shape(env, frames):
    return np.median(coverage.frame_shape(env[frames]), axis=0)


def syllable_parts(ctrl, spans):
    """Audible middle frames of each syllable, plus whether it clears the threshold."""
    parts = {}
    for span in spans:
        middle = np.arange(span.split_fr, span.end_fr)
        act = middle[ctrl.voiced[middle]] if len(middle) else middle
        if not len(act):
            parts[span.index] = None
            continue
        share = len(act) / max(1, span.end_fr - span.split_fr)
        parts[span.index] = dict(active=act, audible=share >= MIN_MID_SHARE, share=share)
    return parts


def stop_or_keep(text, index):
    """Phrase stop from the written punctuation, which is what a reader can see."""
    letters = [j for j, ch in enumerate(text) if "\u4e00" <= ch <= "\u9fff"]
    pos = letters[index]
    return not (pos + 1 < len(text) and text[pos + 1] not in "，。！？；：,…!?;:.")


# ---------------------------------------------------------------- BZNSYP corpus


def consonant(phone):
    m = re.fullmatch(r"([a-z]+)[a-z]\d", phone)
    return m.group(1) if m else ""


def final_of(phone):
    m = re.fullmatch(r"[a-z]+?([a-z]+)\d", phone)
    return m.group(1) if m else ""


def bznsyp_syllables():
    """The BZNSYP narrator's syllables with the gold break mark that follows each one.

    The transcript looks like "000001<TAB>卡#2尔普#2。" so the cell is one hanzi plus
    the break level written immediately after it. Pause lines are rejected because
    they would leave the syllable mapping ambiguous.
    """
    lines = _read_text_graceful(BZNSYP / "ProsodyLabeling" / "000001-010000.txt").splitlines()
    rows = []
    for i, head in enumerate(lines[:-1]):
        m = re.match(r"^(\d{6})\t(.+)$", head)
        if not m:
            continue
        phones = lines[i + 1].lower().split()
        if not phones or "sp" in phones:
            continue
        cells = re.findall(r"([\u4e00-\u9fff])(?:#(\d))?", m[2])
        if not cells or len(cells) != len(phones):
            continue
        marks = [int(b or 0) for _, b in cells]
        for j, ((ch, _), phone) in enumerate(zip(cells, phones, strict=True)):
            if not phone[-1].isdigit() or not phone.endswith(final_of(phone) + phone[-1]):
                continue
            rows.append(dict(uid=m[1], index=j, hanzi=ch, onset=consonant(phone),
                             final=final_of(phone), tone=int(phone[-1]),
                             region="stop" if marks[j] else "keep", boundary=marks[j]))
    return rows


def bznsyp_intervals(uid):
    """Annotated syllable spans of one BZNSYP line, in transcript order.

    The TextGrid parser groups an onset plus the phone carrying the tone digit into one
    syllable, so the resulting list aligns one-to-one with the transcript's hanzi.
    """
    from exp_v15_bznsyp_tts.index_bznsyp_v15 import _parse_interval_file
    return _parse_interval_file(BZNSYP / "PhoneLabeling" / (uid + ".interval"))


def bznsyp_shapes(wav, spans, indexes):
    """Median rime-middle shape for several syllables of one line.

    Only the syllables that will be used are cut out of the line, so the expensive
    harmonic-envelope pass runs on a short window instead of the whole sentence. The
    window keeps 100 ms of context on both sides so the tracker starts voiced.
    """
    out = {}
    for index in indexes:
        if index >= len(spans):
            continue
        span = spans[index]
        a, b = span["split_s"], span["end_s"]
        start = max(0, int((a - .1) * SR))
        stop = min(len(wav), int((b + .1) * SR))
        if stop - start < int(.05 * SR):
            continue
        env, voiced = coverage.analyse(wav[start:stop])
        shapes = coverage.frame_shape(env)
        times = (start + np.arange(len(voiced)) * HOP) / SR
        low, high = a + BZ_MIDDLE[0] * (b - a), a + BZ_MIDDLE[1] * (b - a)
        chosen = (times >= low) & (times <= high)
        if chosen.sum() < 3 or (chosen & voiced).sum() < .5 * chosen.sum():
            continue
        frames = np.flatnonzero(chosen & voiced)
        out[index] = np.median(shapes[frames], axis=0)
    return out


def bznsyp_directions(verbose=True):
    """Position and vowel directions from the BZNSYP narrator alone, cached on disk.

    One cell per (rime, tone) region, with syllables drawn from many lines; the line
    identity is kept in the support report because two syllables of the same line are
    not independent observations. The pass is slow enough that the result is cached, so
    repeated runs of the probe do not pay for it again.
    """
    if CACHE.exists():
        blob = np.load(CACHE, allow_pickle=True)
        position = {}
        for i, key in enumerate(blob["pos_keys"]):
            final, tone = str(key).rsplit("|", 1)
            position[(final, int(tone))] = blob["pos"][i]
        vowel = {str(k): blob["vow"][i] for i, k in enumerate(blob["vow_keys"])}
        support = json.loads(str(blob["support"]))
        if verbose:
            print(f"  BZNSYP directions from cache: {len(position)} position cells, "
                  f"{len(vowel)} rimes", flush=True)
        return position, vowel, support
    rows = bznsyp_syllables()
    per_uid = defaultdict(list)
    for r in rows:
        per_uid[r["uid"]].append(r)
    cells = defaultdict(lambda: {"stop": [], "keep": []})
    for uid, items in sorted(per_uid.items())[:BZ_MAX_LINES]:
        for r in items:
            bucket = cells[(r["final"], r["tone"])][r["region"]]
            if len(bucket) < BZ_MAX_PER_CELL:
                bucket.append(r)
    wanted = defaultdict(list)
    for halves in cells.values():
        for region in ("stop", "keep"):
            for r in halves[region]:
                wanted[r["uid"]].append(r)
    shapes, measured, rejected = {}, 0, 0
    for i, uid in enumerate(sorted(wanted)):
        spans = bznsyp_intervals(uid)
        if not spans:
            rejected += len(wanted[uid])
            continue
        wav = read_bznsyp_wav_24k(BZNSYP / "Wave" / (uid + ".wav"))
        got = bznsyp_shapes(wav, spans, [r["index"] for r in wanted[uid]])
        for r in wanted[uid]:
            shape = got.get(r["index"])
            if shape is None:
                rejected += 1
                continue
            shapes[(r["uid"], r["index"])] = shape
            measured += 1
        if verbose and (i + 1) % 200 == 0:
            print(f"  BZNSYP lines {i+1}/{len(wanted)}", flush=True)
    position, colours = {}, defaultdict(list)
    for key, halves in cells.items():
        stop = [shapes[(r["uid"], r["index"])] for r in halves["stop"] if (r["uid"], r["index"]) in shapes]
        keep = [shapes[(r["uid"], r["index"])] for r in halves["keep"] if (r["uid"], r["index"]) in shapes]
        for r in halves["stop"] + halves["keep"]:
            if (r["uid"], r["index"]) in shapes:
                colours[r["final"]].append(shapes[(r["uid"], r["index"])])
        if min(len(stop), len(keep)) < BZ_MIN_CELL:
            continue
        position[key] = (centre(stop) - centre(keep)) / 2
    vowel = {f: centre(v) for f, v in colours.items() if len(v) >= BZ_MIN_CELL}
    support = dict(lines=len(wanted), syllables_seen=len(rows), measured=measured, rejected=rejected,
                   position_cells={f"{k[0]}{k[1]}": len(position.get(k, ())) for k in sorted(position)},
                   cell_counts={f"{k[0]}{k[1]}": {x: len(y) for x, y in halves.items()}
                                for k, halves in cells.items() if k in position},
                   vowel_rimes={f: len(v) for f, v in sorted(colours.items())})
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    pos_keys = sorted(position)
    vow_keys = sorted(vowel)
    np.savez_compressed(
        CACHE,
        pos=np.stack([position[k] for k in pos_keys]) if pos_keys else np.zeros((0, 30)),
        pos_keys=np.array([f"{k[0]}|{k[1]}" for k in pos_keys]),
        vow=np.stack([vowel[k] for k in vow_keys]) if vow_keys else np.zeros((0, 30)),
        vow_keys=np.array(vow_keys),
        support=np.array(json.dumps(support, ensure_ascii=False)))
    return position, vowel, support


# ---------------------------------------------------------------- studio corpus


def studio_groups(records):
    """Three enrollment clips per studio speaker, fixed by recording id."""
    groups = {}
    for (lang, speaker), rows in records.items():
        if lang != "zh" or len(rows) < 3:
            continue
        groups[speaker] = [dict(uid=r.uid, text=r.text,
                                wav=_active_slice(_read_wav(r.path), r.start, r.stop))
                           for r in sorted(rows, key=lambda x: x.uid)[:3]]
    missing = [n for n in WRONG_NAMED if n not in groups]
    if missing:
        raise ValueError(f"Missing studio speakers: {missing}")
    return groups


def studio_measure(groups, assets):
    """Same three-clip V10 pipeline the target uses; keep one shape per syllable."""
    kb, base, phase = assets
    measured = {}
    for name, clips in groups.items():
        profile = coverage.extract_clone_profile([_rms_norm(g["wav"]) for g in clips],
                                                 name=name, profile_id=name)
        rows = []
        for clip in clips:
            text_only = coverage.Clip(clip["uid"], 0, clip["text"], np.empty(0))
            ctrl, spans, _, v10 = coverage.plan(text_only, profile, kb, base, phase)
            env, _ = coverage.analyse(v10)
            parts = syllable_parts(ctrl, spans)
            for span in spans:
                part = parts.get(span.index)
                if part is None or not part["audible"]:
                    continue
                rows.append(dict(uid=clip["uid"], final=span.final, onset=span.onset,
                                 tone=int(span.tone),
                                 region="stop" if stop_or_keep(clip["text"], span.index) else "keep",
                                 shape=median_shape(env, part["active"])))
        measured[name] = rows
        if (len(measured) % 1) == 0:
            print(f"studio speaker {name}: {len(rows)} syllables", flush=True)
    return measured


def studio_directions(measured):
    """Studio position and vowel directions, one vote per speaker."""
    pos, vow = {}, {}
    for name, rows in measured.items():
        cells = defaultdict(lambda: {"stop": [], "keep": []})
        for r in rows:
            cells[(r["final"], r["tone"])][r["region"]].append(r["shape"])
        for key, halves in cells.items():
            if min(len(halves["stop"]), len(halves["keep"])) >= ST_MIN_SYLLABLES:
                pos[key] = (centre(halves["stop"]) - centre(halves["keep"])) / 2
        by_rime = defaultdict(list)
        for r in rows:
            by_rime[r["final"]].append(r["shape"])
        for final, shapes in by_rime.items():
            if len(shapes) >= ST_MIN_SYLLABLES:
                vow[final] = centre(shapes)
    return pos, vow


# ---------------------------------------------------------------- target fit


def clip_cells(measured):
    cells = defaultdict(lambda: {"stop": [], "keep": []})
    for r in measured:
        cells[(r["final"], r["tone"])][r["region"]].append(r["shape"])
    return cells


def fit_amplitude(measured, position, min_rows=MIN_TARGET):
    """Least-squares weight on a fixed position direction, from enrolment syllables only.

    Each cell contributes the half difference between its stop and keep syllables, so
    the speaker's vowel colour cancels and only the change is left to fit.
    """
    num = den = 0.
    used = 0
    for key, halves in clip_cells(measured).items():
        design = position.get(key)
        if design is None or min(len(halves["stop"]), len(halves["keep"])) < 1:
            continue
        target = (centre(halves["stop"]) - centre(halves["keep"])) / 2
        num += float(np.dot(design, target))
        den += float(np.dot(design, design))
        used += 2
    if used < min_rows or den <= 1e-9:
        return None, used
    return float(num / den), used


def fit_vowel(measured, vowel):
    """Weight on the vowel direction, over every rime pair the enrolment covers."""
    cells = clip_cells(measured)
    have = {k[0]: centre([s for v in cells[k].values() for s in v]) for k in cells if k[0] in vowel}
    if len(have) < 2:
        return None, 0
    num = den = 0.
    names = sorted(have)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            design = vowel[a] - vowel[b]
            num += float(np.dot(design, have[a] - have[b]))
            den += float(np.dot(design, design))
    return (float(num / den) if den > 1e-9 else None), len(have)


def coverage_budget(measured, position):
    cells = clip_cells(measured)
    usable = [k for k, v in cells.items() if k in position
              and min(len(v["stop"]), len(v["keep"])) >= 1]
    return len(usable), sum(min(len(cells[k]["stop"]), len(cells[k]["keep"])) for k in usable) * 2


def matched_wrong(target_measured, wrong_measured, position, allow_empty=False):
    """The wrong speaker whose usable coverage is closest to the target's.

    The target's own table is never used for the wrong speaker; each candidate fits
    its own amplitude against the same fixed direction and the same counts. When the
    target carries no paired reading there is nothing to match, and the caller is told
    so instead of being handed a number that would pretend otherwise.
    """
    want = coverage_budget(target_measured, position)
    rows = []
    for name, measured in wrong_measured.items():
        amp, used = fit_amplitude(measured, position)
        cover, syll = coverage_budget(measured, position)
        if amp is None or used < MIN_WRONG:
            continue
        rows.append(dict(name=name, amplitude=amp, syllables=used, cells=cover,
                         cover_gap=cover - want[0], syllable_gap=syll - want[1],
                         distance=abs(cover - want[0]) + abs(syll - want[1]) / 10.))
    if not rows:
        if allow_empty:
            return dict(name=None, amplitude=None, reason="no studio speaker has a matched table",
                        target_coverage=dict(cells=want[0], syllables=want[1]))
        raise ValueError("No studio speaker carries enough matched coverage")
    rows.sort(key=lambda r: r["distance"])
    if want[1] == 0 and allow_empty:
        return dict(name=None, amplitude=None, reason="target has no paired reading to match",
                    target_coverage=dict(cells=want[0], syllables=want[1]),
                    candidates=[{k: r[k] for k in ("name", "amplitude", "syllables", "cells")}
                                for r in rows])
    best = dict(rows[0])
    best["target_coverage"] = dict(cells=want[0], syllables=want[1])
    best["alternatives"] = [{k: r[k] for k in ("name", "amplitude", "syllables", "cells")}
                            for r in rows[1:]]
    return best


# ---------------------------------------------------------------- scoring


def natural_matches(clip, ctrl, spans, emitted_env, emitted_voiced):
    """One frozen DTW path between the natural clip and the V10 wave of the same text."""
    natural = coverage.analyse(clip.wav)
    matches = coverage.matched_frames(natural, (emitted_env, emitted_voiced), ctrl, spans)
    return natural, matches


def scale(table, amp):
    """A fixed direction times one number; an unset amplitude leaves the condition empty."""
    if amp is None:
        return {}
    return {k: amp * v for k, v in table.items()}


def tone_key(span):
    return (span.final, int(span.tone))


def rime_key(span):
    return span.final


def condition_errors(natural, emitted, matches, delta, keys):
    """RMS shape error of one condition, over the frames of one frozen alignment.

    `keys` maps a span index to the direction key used for it, so the same scoring code
    serves both the position directions (keyed by rime and tone) and the vowel
    directions (keyed by rime alone).
    """
    real_shape = band_shape(natural[0])
    emit_shape = band_shape(emitted[0])
    per_final, all_frames = [], []
    for span, ref, frames in matches:
        use = frames - span.split_fr
        span_len = max(1, span.end_fr - span.split_fr)
        phase = (use + .5) / span_len
        keep = (phase >= BZ_MIDDLE[0]) & (phase <= BZ_MIDDLE[1])
        ref, frames = ref[keep], frames[keep]
        if len(ref) < 2:
            continue
        predicted = emit_shape[frames]
        if delta is not None:
            term = delta.get(keys(span))
            if term is not None:
                predicted = predicted + term[None, :]
        error = np.sqrt(np.mean((real_shape[ref] - predicted) ** 2, axis=1))
        all_frames.append(error)
        per_final.append(dict(hanzi=span.hanzi, final=span.final, frames=int(len(ref)),
                              db=round(float(np.mean(error)), 5)))
    flat = np.concatenate(all_frames) if all_frames else np.zeros(0)
    return dict(db=round(float(np.mean(flat)), 5) if len(flat) else None,
                finals=per_final, frames=int(len(flat)))


def summary(rows):
    sources = sorted({r["source"] for r in rows})
    result = {}
    for mode in CONDITIONS:
        per_source = {}
        for src in sources:
            vals = [r["scores"][mode]["db"] for r in rows
                    if r["source"] == src and r["scores"][mode]["db"] is not None]
            per_source[str(src)] = round(float(np.mean(vals)), 5) if vals else None
        result[mode] = dict(equal_source=round(float(np.mean([v for v in per_source.values() if v is not None])), 5),
                            per_source=per_source)
    for mode in CONDITIONS:
        if mode == "v10":
            continue
        valid = [r for r in rows if r["scores"][mode]["db"] is not None
                 and r["scores"]["v10"]["db"] is not None]
        wins = dict(
            clips=sum(r["scores"][mode]["db"] < r["scores"]["v10"]["db"] for r in valid),
            sources=sum(1 for src in sources
                        if result[mode]["per_source"][str(src)] is not None
                        and result[mode]["per_source"][str(src)] < result["v10"]["per_source"][str(src)]))
        result[mode]["vs_v10"] = wins
    for mode in ("wrong", "flipped", "generic", "vowel"):
        valid = [r for r in rows if r["scores"]["self"]["db"] is not None
                 and r["scores"][mode]["db"] is not None]
        result["self_beat_" + mode] = dict(
            clips=sum(r["scores"]["self"]["db"] < r["scores"][mode]["db"] for r in valid),
            sources=sum(1 for src in sources
                        if result["self"]["per_source"][str(src)] is not None
                        and result[mode]["per_source"][str(src)] is not None
                        and result["self"]["per_source"][str(src)] < result[mode]["per_source"][str(src)]))
    return result


# ---------------------------------------------------------------- driver


def run(out):
    clips = coverage.load_clips(coverage.DEMO / "sparkle_manifest.json")
    assets = (coverage.AcousticKnowledgeStage7.load(coverage.STAGE7_KNOWLEDGE_PATH),
              coverage.load_base_speaker_profile(),
              coverage.load_speaker_assets_v15()["glottal_bank"].coherent_phasor)
    position, vowel, bz_support = bznsyp_directions()
    print("BZNSYP direction cells", len(position), len(vowel), flush=True)
    wrong_measured = studio_measure(studio_groups(recordings_by_speaker()), assets)
    studio_pos, studio_vow = studio_directions(wrong_measured)
    target_by_source = defaultdict(list)
    for c in clips:
        target_by_source[c.source].append(c)
    # Enrollment clips for a held-out recording come from three other recordings. The
    # recordings are walked in order so a different triple serves each fold; taking the
    # first available one would give several folds the same enrollment.
    recordings = sorted(target_by_source)
    enrollment = {}
    for held in recordings:
        others = [r for r in recordings if r != held]
        start = recordings.index(held) % max(1, len(others) - 2)
        picks = [others[(start + k) % len(others)] for k in range(3)]
        enrollment[held] = [target_by_source[r][0] for r in picks]
    rows, fold_rows = [], []
    for held in recordings:
        enroll = enrollment[held]
        profile = coverage.extract_clone_profile(
            [_rms_norm(c.wav) for c in enroll], name="花火", profile_id=f"except_{held}")
        measured = []
        for clip in enroll:
            text_only = coverage.Clip(clip.uid, 0, clip.text, np.empty(0))
            ctrl, spans, _, v10 = coverage.plan(text_only, profile, *assets)
            env, _ = coverage.analyse(v10)
            parts = syllable_parts(ctrl, spans)
            for span in spans:
                part = parts.get(span.index)
                if part is None or not part["audible"]:
                    continue
                measured.append(dict(uid=clip.uid, final=span.final, tone=int(span.tone),
                                     region="stop" if stop_or_keep(clip.text, span.index) else "keep",
                                     shape=median_shape(env, part["active"])))
        amp_self, used_self = fit_amplitude(measured, position)
        amp_vowel, used_vowel = fit_vowel(measured, vowel)
        budget = coverage_budget(measured, position)
        wrong = matched_wrong(measured, wrong_measured, position, allow_empty=True)
        fold_rows.append(dict(held=held, enroll=[c.uid for c in enroll],
                              seconds=round(sum(len(c.wav) for c in enroll) / SR, 2),
                              syllables=len(measured), cells=len(clip_cells(measured)),
                              cells_with_direction=sum(1 for k in clip_cells(measured) if k in position),
                              paired_cells=budget[0], paired_syllables=budget[1],
                              amplitude_self=amp_self, amplitude_used=used_self,
                              amplitude_vowel=amp_vowel, vowel_rimes=used_vowel,
                              wrong=wrong))
        print(f"held {held}: paired={budget[1]} amp={amp_self} vowel={amp_vowel} "
              f"wrong={(wrong or {}).get('name')}", flush=True)
        for clip in target_by_source[held]:
            text_only = coverage.Clip(clip.uid, clip.source, clip.text, np.empty(0))
            ctrl, spans, _, v10 = coverage.plan(text_only, profile, *assets)
            emitted = coverage.analyse(v10)
            row = dict(id=clip.uid, source=held, text=clip.text, scores={})
            natural, matches = natural_matches(clip, ctrl, spans, emitted[0], emitted[1])
            dirs = dict(
                generic=position,
                self=scale(position, amp_self),
                wrong=scale(position, (wrong or {}).get("amplitude")),
                flipped=scale(position, None if amp_self is None else -amp_self),
                vowel=scale(vowel, amp_vowel))
            row["scores"]["v10"] = condition_errors(natural, emitted, matches, None, tone_key)
            for mode in CONDITIONS[1:]:
                keyfn = rime_key if mode == "vowel" else tone_key
                row["scores"][mode] = condition_errors(natural, emitted, matches, dirs[mode], keyfn)
            row["frames"] = row["scores"]["v10"]["frames"]
            rows.append(row)
    estimable = [f for f in fold_rows if f["amplitude_self"] is not None]
    report = dict(
        question="three target clips: personal context or generic speaker colour",
        bznsyp=bz_support, fold=fold_rows,
        control_budget=dict(
            folds=len(fold_rows), folds_with_self_amplitude=len(estimable),
            paired_syllables=[f["paired_syllables"] for f in fold_rows],
            paired_cells=[f["paired_cells"] for f in fold_rows],
            audible_syllables=[f["syllables"] for f in fold_rows],
            note="A fold needs a paired reading (same rime and tone at a stop and inside a "
                 "phrase) before the position amplitude has any data to fit."),
        studio=dict(speakers=sorted(wrong_measured),
                    syllables={k: len(v) for k, v in wrong_measured.items()},
                    position_cells=len(studio_pos), vowel_rimes=len(studio_vow)),
        summary=summary(rows), rows=[dict(r, scores={k: {kk: vv for kk, vv in v.items()
                                                       if kk != "finals"}
                                              for k, v in r["scores"].items()}) for r in rows])
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                     encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = run(args.out)
    print(json.dumps({k: v for k, v in result["summary"].items() if k in CONDITIONS}, indent=2))
