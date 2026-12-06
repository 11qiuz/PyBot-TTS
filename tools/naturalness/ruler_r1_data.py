"""Freeze and synthesize the RULER-R1 stimuli used to validate naturalness rulers.

Three stimulus groups are produced for one fixed LJSpeech reader:

* ``ladder``: on the recorded phone clock, controls are blended from the C0 analysis
  of the take (alpha=0) to the text-only English base placed on that clock (alpha=1).
  The intended order is known by construction.
* ``reread``: the LJSpeech texts that were read twice.  Each direction keeps one take
  as the reference, the other take as a valid alternative reading, and a text-only
  base rendering of the same text.
* ``retest``: the text-only base rendered with several seeds, giving a nuisance-only
  difference for the minimum detectable effect.

Historical M15-M18 renderings are only indexed, never regenerated.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from exp_20_pybot_larynx import EXP_DIR

from .m15_lj_data import LJ, STAGE11, read_json, words, write_json

OUT = EXP_DIR / "samples/ruler_r1"
SAMPLES = EXP_DIR / "samples"
LEVELS = (0.0, 1 / 3, 2 / 3, 1.0)
LEVEL_NAMES = ("ladder_0", "ladder_1", "ladder_2", "ladder_3")
RETEST_OFFSETS = (101, 202, 303)
PER_STRATUM = 10
CANDIDATES_PER_STRATUM = 16
EARLIER_STUDIES = ("m15_lj_prosody", "m16_vowel_spectrum", "m17_vowel_trajectory", "m18_unvoiced_events")
# Historical arms compared with the text-only baseline of the same study folder.
HISTORY = {
    "m15_lj_prosody/heldout/wavs": ("mean", "independent", "joint"),
    "m16_vowel_spectrum/wavs": ("mean", "direct", "aligned"),
    "m16_vowel_spectrum/detail_followup/wavs": ("direct", "retain_detail", "detail_only"),
    "m17_vowel_trajectory/wavs": ("m16_coarse", "context", "trajectory", "average", "centered"),
    "m17_vowel_trajectory/unvoiced_energy/wavs": ("phone_level", "context_level", "context_curve"),
    "m18_unvoiced_events/wavs": ("uniform", "histogram", "native_anchor", "event"),
}


def rank(uid):
    return sha256(("ruler-r1/" + uid).encode("utf-8")).digest()


def file_sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _texts_in(node, found):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "text" and isinstance(value, str):
                found.add(words(value))
            elif key == "words" and isinstance(value, str):
                found.add(value)
            else:
                _texts_in(value, found)
    elif isinstance(node, list):
        for value in node:
            _texts_in(value, found)


def earlier_splits():
    return sorted(p for study in EARLIER_STUDIES for p in (SAMPLES / study).rglob("split.json"))


def excluded_texts():
    excluded = {words(r["text"]) for r in read_json(STAGE11)["utterances"]}
    for path in earlier_splits():
        _texts_in(read_json(path), excluded)
    return excluded


def transcripts():
    rows = {}
    for line in (LJ / "metadata.csv").read_text(encoding="utf-8").splitlines():
        uid, original, normalized = line.split("|")
        rows[uid] = (normalized or original).strip()
    return rows


def freeze(out=OUT):
    """Freeze ordered candidate prompts; ``build`` keeps the first that align per stratum."""
    path = out / "split.json"
    sources = {p.relative_to(SAMPLES).as_posix(): file_sha(p) for p in earlier_splits()}
    if path.is_file():
        split = read_json(path)
        if split["stage11_sha256"] != file_sha(STAGE11):
            raise ValueError("The Stage 11 baseline manifest changed")
        missing = set(split["earlier_split_sha256"]) - set(sources)
        changed = {k for k in split["earlier_split_sha256"] if k in sources and sources[k] != split["earlier_split_sha256"][k]}
        if missing or changed:
            raise ValueError(f"Earlier splits changed: {sorted(missing | changed)}")
        return split
    excluded = excluded_texts()
    lines = transcripts()
    count = Counter(words(v) for v in lines.values())
    group = {"short": [], "long": []}
    for uid in sorted(lines, key=rank):
        text = lines[uid]
        key = words(text)
        n = len(key.split())
        if uid.startswith("LJ050-") or key in excluded or count[key] != 1 or not 6 <= n <= 16:
            continue
        if not re.fullmatch(r"[A-Z][A-Za-z', \-]*\.", text) or text.count(",") > 1:
            continue
        if re.match(r"(?:And|But|Or|Because|Which|Whose|Chapter|Volume)\b", text):
            continue
        items = group["short" if n <= 10 else "long"]
        if len(items) < CANDIDATES_PER_STRATUM:
            items.append({"id": uid, "text": text})
        if all(len(v) == CANDIDATES_PER_STRATUM for v in group.values()):
            break
    if any(len(v) != CANDIDATES_PER_STRATUM for v in group.values()):
        raise ValueError("Insufficient new LJSpeech prompts for RULER-R1")
    split = {"schema": "ruler-r1-v1", "candidates": group, "per_stratum": PER_STRATUM,
             "levels": list(LEVELS), "retest_offsets": list(RETEST_OFFSETS),
             "stage11_sha256": file_sha(STAGE11), "earlier_split_sha256": sources,
             "excluded_text_count": len(excluded)}
    write_json(path, split)
    return split


def blend(ref, base, alpha):
    """Interpolate two controls that share one clock; voicing switches at the midpoint."""
    if len(ref.voiced) != len(base.voiced) or ref.n_samples != base.n_samples:
        raise ValueError("Blended controls must share a clock")
    alpha = float(alpha)
    out = (ref if alpha < 0.5 else base).copy()
    out.log_env = (1.0 - alpha) * ref.log_env + alpha * base.log_env
    out.bap = (1.0 - alpha) * ref.bap + alpha * base.bap
    both = ref.voiced & base.voiced & (ref.f0_hz > 0) & (base.f0_hz > 0)
    out.f0_hz[both] = np.exp((1.0 - alpha) * np.log(ref.f0_hz[both]) + alpha * np.log(base.f0_hz[both]))
    return out


def build(out=OUT, log=print):
    from .m14_data import ReferenceAlignmentError
    from .m14_probe import put_on_clock, seed_for
    from .m14_ruler import decode
    from .m15_lj import align, analyze, load_aligner, save_wave, speech_file
    from .m15_lj_model import base_control, render

    split = freeze(out)
    aligner = load_aligner()
    stimuli, chosen, skipped = [], [], []

    def add(group, case, condition, path, ref=None, text=None):
        stimuli.append({"key": f"{group}/{case}/{condition}", "group": group, "case": case,
                        "condition": condition, "path": Path(path).relative_to(EXP_DIR).as_posix(),
                        "ref": None if ref is None else Path(ref).relative_to(EXP_DIR).as_posix(),
                        "text": text})

    for label in ("short", "long"):
        kept = 0
        for case in split["candidates"][label]:
            if kept == PER_STRATUM:
                break
            uid, text = case["id"], case["text"]
            seed = seed_for(uid)
            phones, spans, base, subharm = base_control(text, seed)
            original = decode(speech_file(uid))
            ref = analyze(original)
            try:
                ref_spans = align(aligner, original, ref, phones)
            except ReferenceAlignmentError as failure:
                skipped.append({"id": uid, "note": str(failure)})
                continue
            on_clock = put_on_clock(base, spans, ref, ref_spans)
            folder = out / "ladder" / uid
            human = folder / "human.wav"
            save_wave(human, original)
            for name, alpha in zip(LEVEL_NAMES, LEVELS):
                wave = render(blend(ref, on_clock, alpha), seed, subharm)
                if len(wave) != len(original):
                    raise ValueError("Ladder rendering changed the recorded sample count")
                save_wave(folder / f"{name}.wav", wave)
                add("ladder", uid, name, folder / f"{name}.wav", human, text)
            add("ladder", uid, "human", human, human, text)
            save_wave(folder / "base.wav", render(base, seed, subharm))
            add("retest", uid, "seed_0", folder / "base.wav", human, text)
            for offset in RETEST_OFFSETS:
                _, _, other, other_sub = base_control(text, seed + offset)
                path = folder / f"base_seed{offset}.wav"
                save_wave(path, render(other, seed + offset, other_sub))
                add("retest", uid, f"seed_{offset}", path, human, text)
            chosen.append({**case, "stratum": label})
            kept += 1
            log(f"Ladder {label} {kept}/{PER_STRATUM}: {uid}")
        if kept != PER_STRATUM:
            raise ValueError(f"Only {kept} {label} RULER-R1 prompts aligned")

    m15 = SAMPLES / "m15_lj_prosody"
    repeats = read_json(m15 / "repeats.json")["rows"]
    for row in repeats:
        uid, donor = row["id"], row["donor"]
        seed = seed_for(uid)
        _, _, base, subharm = base_control(row["text"], seed)
        folder = out / "reread" / uid
        path = folder / "base.wav"
        save_wave(path, render(base, seed, subharm))
        own = m15 / "repeat_wavs" / uid / "human.wav"
        other = m15 / "repeat_wavs" / donor / "human.wav"
        if not (own.is_file() and other.is_file()):
            raise FileNotFoundError(f"Missing repeated LJSpeech takes for {uid}")
        add("reread", uid, "human", own, own, row["text"])
        add("reread", uid, "other_human", other, own, row["text"])
        add("reread", uid, "base", path, own, row["text"])
        add("reread", uid, "c0", m15 / "repeat_wavs" / uid / "c0.wav", own, row["text"])
    log(f"Re-read directions: {len(repeats)}")

    texts = transcripts()
    for folder, arms in HISTORY.items():
        root = SAMPLES / folder
        study = folder.removesuffix("/wavs")
        for case_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            uid = case_dir.name
            human = case_dir / "human.wav"
            ref = human if human.is_file() else LJ / "wavs" / f"{uid}.wav"
            for arm in ("baseline", *arms):
                wav = case_dir / f"{arm}.wav"
                if wav.is_file():
                    stimuli.append({"key": f"history:{study}/{uid}/{arm}", "group": "history", "study": study,
                                    "case": uid, "condition": arm, "path": wav.relative_to(EXP_DIR).as_posix(),
                                    "ref": ref.relative_to(EXP_DIR).as_posix() if ref.is_relative_to(EXP_DIR) else str(ref),
                                    "text": texts.get(uid)})
    manifest = {"schema": "ruler-r1-stimuli-v1", "split_sha256": file_sha(out / "split.json"),
                "chosen": chosen, "skipped": skipped, "stimuli": stimuli}
    write_json(out / "stimuli.json", manifest)
    counts = Counter(s["group"] for s in stimuli)
    log(f"Wrote {len(stimuli)} stimuli: {dict(counts)}")
    return manifest


def resolve(entry_path):
    path = Path(entry_path)
    return path if path.is_absolute() else EXP_DIR / path


def load_stimuli(out=OUT):
    manifest = read_json(out / "stimuli.json")
    if manifest["split_sha256"] != file_sha(out / "split.json"):
        raise ValueError("RULER-R1 stimuli do not match the frozen split")
    return manifest


def dumps(payload):
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)
