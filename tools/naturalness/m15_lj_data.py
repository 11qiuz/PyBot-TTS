"""Read the frozen LJSpeech split and extract vowel-nucleus trajectories for M15."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import pickle
import re

import numpy as np
from scipy.fft import dct, idct

from exp_20_pybot_larynx import EXP_DIR, HOP, SR
from exp_20_pybot_larynx.clone.probe_english_envelope import log_level
from exp_20_pybot_larynx.crossling.en_articulation import classify_articulatory_class
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep

OUT = EXP_DIR / "samples/m15_lj_prosody"
LJ = EXP_DIR / "crossling_data/ljspeech_raw/LJSpeech-1.1"
STAGE11 = EXP_DIR / "crossling_data/ljspeech_s11/manifest.json"
TOKENS = EXP_DIR / "crossling_data/en_stage10_train_tokens.pkl"
N_KNOTS = 5
PHASE = (np.arange(N_KNOTS) + .5) / N_KNOTS
CEP = np.array([2, 3, 4, 5, 6, 8, 11, 14])
N_CEP_MOTION = int(CEP[-1]) + 1
DB_PER_NEPER = 20 / np.log(10)
GROUPS = (slice(0, 1), slice(1, 4), slice(4, 7), slice(7, 7 + 2 * len(CEP)))
N_FEATURES = GROUPS[-1].stop
GROUP_NAMES = ("duration", "pitch", "level", "spectral_motion")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def words(text):
    return " ".join(re.findall(r"[a-z]+", text.casefold()))


def rank(key):
    return sha256(("m15-ljspeech-2026/" + key).encode("utf-8")).digest()


def freeze_split(out=OUT):
    path = out / "split.json"
    if path.is_file():
        return read_json(path)

    source = LJ / "metadata.csv"
    transcripts = {}
    by_text = defaultdict(list)
    for line in source.read_text(encoding="utf-8").splitlines():
        uid, original, normalized = line.split("|")
        text = (normalized or original).strip()
        transcripts[uid] = text
        by_text[words(text)].append(uid)

    stage = read_json(STAGE11)
    previous_ids = set(stage["train_ids"]) | set(stage["heldout_ids"])
    reserved_texts = {words(u["text"]) for u in stage["utterances"]}
    reserved_texts.update(words(transcripts[uid]) for uid in previous_ids)
    repeats = [
        {"words": text, "takes": [{"id": uid, "text": transcripts[uid]} for uid in sorted(ids, key=rank)]}
        for text, ids in sorted(by_text.items()) if len(text.split()) >= 3 and len(ids) > 1
    ]
    repeated_words = {x["words"] for x in repeats}
    train = [uid for uid in stage["train_ids"] if words(transcripts[uid]) not in repeated_words]

    buckets = defaultdict(list)
    excluded_texts = reserved_texts | repeated_words
    for uid, text in transcripts.items():
        if uid in previous_ids or uid.startswith("LJ050-") or words(text) in excluded_texts:
            continue
        if not re.fullmatch(r"[A-Z][A-Za-z' ,\-]*\.", text) or text.count(",") > 1:
            continue
        if re.match(r"(?:And|But|Or|Because|Which|Whose|Chapter|Volume)\b", text):
            continue
        count = len(words(text).split())
        if 6 <= count <= 16 and len(by_text[words(text)]) == 1:
            buckets["short" if count <= 10 else "long"].append({"id": uid, "text": text})

    dev, test, excerpts = [], [], []
    for label in ("short", "long"):
        selected = sorted(buckets[label], key=lambda x: rank(x["id"]))[:16]
        if len(selected) != 16:
            raise ValueError(f"Insufficient new LJSpeech {label} texts")
        dev.extend(selected[:6])
        test.extend(selected[6:])
        excerpts.append(selected[6]["id"])

    chosen = [x["id"] for x in dev + test] + [x["id"] for r in repeats for x in r["takes"]]
    if not all((LJ / "wavs" / f"{uid}.wav").is_file() for uid in chosen):
        raise FileNotFoundError("Missing frozen LJSpeech audio")
    data = {
        "schema": "m15-lj-v1", "metadata_sha256": sha256(source.read_bytes()).hexdigest(),
        "stage11_manifest_sha256": sha256(STAGE11.read_bytes()).hexdigest(),
        "fit_ids": train, "dev": dev, "heldout": test, "listen_ids": excerpts, "repeats": repeats,
    }
    verify_split(data)
    write_json(path, data)
    return data


def verify_split(split):
    stage = read_json(STAGE11)
    fit = set(split["fit_ids"])
    by_id = {u["id"]: words(u["text"]) for u in stage["utterances"]}
    train_texts = {by_id[uid] for uid in fit}
    dev = {words(c["text"]) for c in split["dev"]}
    heldout = {words(c["text"]) for c in split["heldout"]}
    repeats = {r["words"] for r in split["repeats"]}
    if not (fit <= set(stage["train_ids"]) and len(dev) == 12 and len(heldout) == 20):
        raise ValueError("Invalid LJSpeech data split")
    if train_texts & repeats or (dev | heldout) & (set(by_id.values()) | repeats) or dev & heldout:
        raise ValueError("LJSpeech transcripts overlap between data splits")
    if split["stage11_manifest_sha256"] != sha256(STAGE11.read_bytes()).hexdigest():
        raise ValueError("The Stage 11 training manifest changed")


@dataclass(frozen=True)
class Vowel:
    phone: int
    phrase: int
    stress: int
    context: str
    features: tuple[str, ...]


def vowel_contexts(phones):
    phrases = np.zeros(len(phones), dtype=int)
    for i, ph in enumerate(phones[:-1]):
        phrases[i + 1] = phrases[i] + (float(ph.get("pause_after_ms", 0.0)) >= 25.0)
    indices = [i for i, ph in enumerate(phones) if ph["is_vowel"]]
    counts, visited = Counter(phrases[indices]), Counter()
    rows = []
    for j, i in enumerate(indices):
        ph = phones[i]
        phrase = int(phrases[i])
        count = counts[phrase]
        pos = visited[phrase]
        visited[phrase] += 1
        prev = phones[indices[j - 1]] if pos else None
        nxt = phones[indices[j + 1]] if pos + 1 < count else None
        previous_stress = -1 if prev is None else min(int(prev["stress"] or 0), 1)
        next_stress = -1 if nxt is None else min(int(nxt["stress"] or 0), 1)
        stress = int(ph["stress"] or 0)
        phase = "single" if count == 1 else "end" if nxt is None else "start" if prev is None else "middle"
        arpabet = ph["arpabet"].rstrip("012")
        left = classify_articulatory_class(phones[i - 1]["ipa"]) if i and phrases[i - 1] == phrase else 0
        right = classify_articulatory_class(phones[i + 1]["ipa"]) if i + 1 < len(phones) and phrases[i + 1] == phrase else 0
        context = f"{min(stress, 1)}/{previous_stress}/{next_stress}/{phase}"
        keys = (
            "intercept", f"vowel={arpabet}", f"stress={stress}", f"vowel/stress={arpabet}/{stress}",
            f"context={context}", f"relative={min(4, 5 * pos // count)}", f"position={phase}",
            f"next_class={right}", f"prev_class={left}", f"classes={left}/{right}",
            f"vowel/classes={arpabet}/{left}/{right}", f"function={int(ph['is_func'])}",
            f"prev_word={prev is not None and prev['word_idx'] == ph['word_idx']}",
            f"next_word={nxt is not None and nxt['word_idx'] == ph['word_idx']}",
            f"word_edges={int(ph['is_word_initial'])}/{int(ph['is_word_final'])}",
        )
        rows.append(Vowel(i, phrase, stress, context, keys))
    return rows, phrases


def phases(length):
    return np.clip(length * PHASE - .5, 0., length - 1.)


def sample_curve(array, length):
    centers = phases(length)
    lo, hi = centers.astype(int), np.ceil(centers).astype(int)
    w = (centers - lo).reshape((N_KNOTS,) + (1,) * (array.ndim - 1))
    return array[lo] * (1 - w) + array[hi] * w


def fit_curve(values):
    return dct(values, norm="ortho", axis=0)[:3]


def expand_curve(coefs, length):
    dimensions = coefs.shape[1:]
    knots = idct(np.concatenate([coefs, np.zeros((N_KNOTS - len(coefs), *dimensions))]), norm="ortho", axis=0)
    pos = np.clip((np.arange(length) + .5) * N_KNOTS / length - .5, 0, N_KNOTS - 1)
    lo, hi = pos.astype(int), np.ceil(pos).astype(int)
    w = (pos - lo).reshape((length,) + (1,) * len(dimensions))
    return knots[lo] * (1 - w) + knots[hi] * w


def observations(vowels, spans, f0, voiced, cep_for, minimum=.65):
    """Use a common feature definition for the cached and newly analyzed alignments."""
    valid_pitch = voiced & (f0 >= 65.) & (f0 <= 430.)
    if not np.any(valid_pitch):
        return np.empty((0, N_FEATURES)), np.empty(0, dtype=int)
    pitch_ref = float(np.median(f0[valid_pitch]))
    good = []
    for j, v in enumerate(vowels):
        a, b = spans[v.phone]
        if b - a < 5 or np.mean(valid_pitch[a:b]) < minimum:
            continue
        s = np.flatnonzero(valid_pitch[a:b])
        knots = np.interp(phases(b - a), s, 12 * np.log2(f0[a + s] / pitch_ref))
        spectrum = cep_for(v.phone, a, b)
        if spectrum.shape[0] != N_KNOTS or not np.isfinite(spectrum).all():
            raise ValueError("Invalid aligned vowel cepstra")
        good.append((j, b - a, knots, spectrum))
    if not good:
        return np.empty((0, N_FEATURES)), np.empty(0, dtype=int)

    env = cep_to_log_env(np.concatenate([r[3] for r in good]))
    levels = DB_PER_NEPER * log_level(env).reshape(len(good), N_KNOTS)
    level_ref = np.median(levels[:, 1:4])
    rows = []
    for (_, length, pitch, spectrum), level in zip(good, levels):
        spec = fit_curve(spectrum[:, CEP])[1:]
        rows.append(np.r_[np.log(length), fit_curve(pitch), fit_curve(level - level_ref), spec.ravel()])
    return np.stack(rows), np.asarray([r[0] for r in good])


def control_observations(vowels, spans, ctrl):
    cep = log_env_to_cep(ctrl.log_env)
    return observations(vowels, spans, ctrl.f0_hz, ctrl.voiced, lambda _, a, b: sample_curve(cep[a:b], b-a))


def training_observations(split):
    verify_split(split)
    with TOKENS.open("rb") as fh:
        data = pickle.load(fh)
    fit = set(split["fit_ids"])
    if not fit <= set(data["train_ids"]) or data["speaker"] != "ljspeech" or (data["sr"], data["hop"]) != (SR, HOP):
        raise ValueError("Expected the aligned native LJSpeech training data")
    matrices, contexts, edges, used = [], [], [], []
    for utt in data["utterances"]:
        if utt["id"] not in fit:
            continue
        phones = utt["phones"]
        vowels, _ = vowel_contexts(phones)
        spans = np.asarray([(p["p_start"], p["p_end"]) for p in phones], dtype=int)
        array, take = observations(vowels, spans, utt["f0_hz"], utt["voiced"],
                                   lambda i, a, b: np.asarray(phones[i]["cep_5"], dtype=float))
        if not len(take):
            continue
        offset = len(contexts)
        for row, (i, j) in enumerate(zip(take, take[1:])):
            if j == i + 1 and vowels[i].phrase == vowels[j].phrase:
                edges.append((offset + row, offset + row + 1))
        contexts.extend(vowels[i] for i in take)
        matrices.append(array)
        used.append(utt["id"])
    if len(used) < 1000:
        raise ValueError("Insufficient isolated aligned recordings for M15")
    return np.concatenate(matrices), contexts, np.asarray(edges), used
