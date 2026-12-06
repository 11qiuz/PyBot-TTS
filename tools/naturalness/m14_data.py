"""Local, disjoint speech samples and the reference time maps for M14."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from itertools import groupby
from pathlib import Path
import re

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, HOP, N_FFT, REPO_ROOT, SR
from exp_20_pybot_larynx.acoustics.knowledge import get_splits, load_v15_index_cached
from exp_20_pybot_larynx.clone.probe_p3_xling import _decode_24k
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent
from exp_v6_vocoder.vocoder import VocoderFeatures
from exp_v11_align_gmm.gmm_hmm_aligner import _align_with_trained_gmm, _train_and_align_gmm
from exp_v15_bznsyp_tts.index_bznsyp_v15 import _parse_interval_file


PAIRED = EXP_DIR / "samples" / "paired_timbre" / "data"
CORPORA = EXP_DIR / "crossling_data"
BZNSYP = REPO_ROOT / "legacy/exp_v15_bznsyp_tts/bznsyp_data/BZNSYP"
DEV_ZH = ("000044", "001519", "007434", "008626")
DEV_ZH_MALE = ("SSB00730001", "SSB00730050", "SSB00730341", "SSB00730390")
TEST_ZH = ("001222", "009086", "000547", "000988", "002100", "002724", "003366", "004885", "007631", "008651")
EN_FIT_SPEAKERS = ("aew", "clb", "jmk", "ksp")
AUDITION_IDS = ("007434", "SSB00730050", "a0221", "a0292")


class ReferenceAlignmentError(ValueError):
    """The reference labels and the synthesis phone plan cannot be paired."""


@dataclass(frozen=True)
class Case:
    lang: str
    speaker: str
    uid: str
    text: str
    wav: Path
    annotation: str

    @property
    def key(self):
        return f"{self.speaker}_{self.uid}"


@dataclass(frozen=True)
class Corpus:
    train: tuple[Case, ...]
    dev: tuple[Case, ...]
    test: tuple[Case, ...]
    regression: Case
    references: dict[str, tuple[Path, ...]]
    reference_texts: dict[str, tuple[str, ...]]
    zh_bounds: dict[str, dict]


def stable_order(keys):
    return sorted(keys, key=lambda key: hashlib.sha256(f"PyBotTTS-M14/{key}".encode()).digest())


def normalized(text):
    return "".join(re.findall(r"[^\W_]", text.casefold()))


def arctic_case(speaker, uid, text, wav=None):
    wav = wav if wav is not None else PAIRED / "wav" / speaker / f"{uid}.wav"
    return Case("en", speaker, uid, text, wav, "ARCTIC GMM-HMM")


def corpus():
    zh_train, zh_dev, zh_test = get_splits()
    bz_index = load_v15_index_cached()
    train_meta = bz_index["train_utt_metas"]
    held_meta = bz_index["held_utt_metas"]
    assert set(DEV_ZH) <= set(zh_dev) and set(TEST_ZH) <= set(zh_test)

    def bz(uid, metas):
        return Case("zh", "bznsyp", uid, metas[uid]["text"], BZNSYP / "Wave" / f"{uid}.wav", "BZNSYP onset/rime")

    def ssb(speaker):
        tag = speaker.lower()
        root = CORPORA / f"zh_male_{tag}"
        data = json.loads((root / f"alignments_{tag}.json").read_text(encoding="utf-8"))

        def case(uid, metadata):
            return Case("zh", speaker, uid, metadata["text"].rstrip("。") + "。", root / "wav" / f"{uid}.wav", "AISHELL GMM-HMM onset/rime")

        train = [case(uid, data["zh_train"][uid]) for uid in stable_order(data["zh_train"])]
        held = [case(uid, row) for uid, row in data["zh_heldout"].items()]
        return train, held, data["zh_all"]

    tr73, ho73, b73 = ssb("SSB0073")
    tr139, ho139, b139 = ssb("SSB0139")
    bz_opts = [bz(uid, train_meta) for uid in stable_order(zh_train)[:1000]]
    bz_opts = [c for c in bz_opts if 8 <= len(c.text) <= 25 and "？" not in c.text and "！" not in c.text]
    zh_tr = bz_opts[24:56] + [c for c in tr73[24:] if 8 <= len(c.text) <= 28][:32]
    zh_dv = [bz(uid, train_meta) for uid in DEV_ZH] + [next(c for c in ho73 if c.uid == uid) for uid in DEV_ZH_MALE]
    zh_te = [bz(uid, held_meta) for uid in TEST_ZH] + ho139

    arctic = json.loads((PAIRED / "split.json").read_text(encoding="utf-8"))
    texts, ids = arctic["texts"], arctic["ids"]
    en_tr = [
        arctic_case(speaker, uid, texts[uid])
        for speaker in EN_FIT_SPEAKERS
        for uid in ids["train"]
    ]
    en_dv = [
        arctic_case("ahw" if i in (0, 2, 3, 6) else "slp", uid, texts[uid])
        for i, uid in enumerate(ids["dev"])
    ]
    slt = {
        row["arctic_file"].removeprefix("slt-").removesuffix(".wav"): row
        for row in json.loads((CORPORA / "slt_full/manifest.json").read_text(encoding="utf-8"))["utterances"]
    }
    en_te = [
        arctic_case("bdl", uid, texts[uid]) if i % 2 == 0
        else arctic_case("slt", uid, texts[uid], REPO_ROOT / slt[uid]["path"])
        for i, uid in enumerate(ids["test"])
    ]
    assert all(normalized(texts[uid]) == normalized(slt[uid]["text"]) for uid in ids["test"])
    regression = arctic_case("bdl", "a0317", texts["a0317"])

    enroll = {
        "bznsyp": tuple(bz_opts[:12]),
        "SSB0073": tuple(tr73[:12]),
        "SSB0139": tuple(tr139[:12]),
        "ahw": tuple(arctic_case("ahw", uid, texts[uid]) for uid in ids["dev_enroll"]),
        "slp": tuple(arctic_case("slp", uid, texts[uid]) for uid in ids["dev_enroll"]),
        "bdl": tuple(arctic_case("bdl", uid, texts[uid]) for uid in ids["test_enroll"]),
        "slt": tuple(arctic_case("slt", uid, texts[uid], REPO_ROOT / slt[uid]["path"]) for uid in ids["test_enroll"]),
        **{
            sp: tuple(arctic_case(sp, uid, texts[uid]) for uid in ids["train_enroll"])
            for sp in EN_FIT_SPEAKERS
        },
    }
    train, dev, test = tuple(zh_tr + en_tr), tuple(zh_dv + en_dv), tuple(zh_te + en_te)
    train_texts, dev_texts, test_texts = (set(normalized(c.text) for c in phase) for phase in (train, dev, test))
    if train_texts & (dev_texts | test_texts) or dev_texts & test_texts:
        raise ValueError("M14 fitting, development and evaluation transcripts overlap")
    enrollment_texts = {normalized(c.text) for clips in enroll.values() for c in clips}
    if enrollment_texts & (train_texts | dev_texts | test_texts):
        raise ValueError("M14 enrollment transcripts overlap the experiment")
    if len(test_texts) != 40 or len(dev_texts) != 16 or normalized(regression.text) in (train_texts | dev_texts):
        raise ValueError("M14 needs 16 distinct development texts and 40 distinct evaluation texts")
    for c in (*train, *dev, *test, regression, *(c for clips in enroll.values() for c in clips)):
        if not c.wav.is_file():
            raise FileNotFoundError(c.wav)
    return Corpus(
        train, dev, test, regression,
        {sp: tuple(c.wav for c in clips) for sp, clips in enroll.items()},
        {sp: tuple(c.text for c in clips) for sp, clips in enroll.items()},
        {uid: row for uid, row in (b73 | b139).items()},
    )


def analyze(case):
    wave = _decode_24k(case.wav)
    env, f0, voiced, bap = analyze_true_harmonic_env(wave, bap_scale=1.0)
    return wave, LarynxControl(f0, voiced, env, bap, n_samples=len(wave))


def _features(wave, ctrl, start, stop):
    return VocoderFeatures(
        f0_hz=ctrl.f0_hz[start:stop],
        voiced=ctrl.voiced[start:stop],
        log_env=ctrl.log_env[start:stop],
        bap=ctrl.bap[start:stop, :5],
        sr=SR, hop_samples=HOP, n_fft=N_FFT, n_samples=wave.size,
    )


def _quiet(wave, n_frames):
    padded = np.pad(wave, (HOP, 2 * HOP))
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * HOP)[::HOP][:n_frames]
    energy = np.mean(windows * windows, axis=1)
    return energy < np.percentile(energy, 90) * 10 ** (-3.4)


def _speech_edges(wave, ctrl):
    quiet = _quiet(wave, len(ctrl.voiced))
    active = np.flatnonzero(~quiet)
    if not len(active):
        raise ValueError("Reference contains no detectable speech")
    return max(0, int(active[0]) - 2), min(len(quiet), int(active[-1]) + 3), quiet


def train_english_aligner(data):
    records = []
    for c in data.train:
        if c.lang != "en":
            continue
        wave, ctrl = analyze(c)
        start, stop, _ = _speech_edges(wave, ctrl)
        speech = wave[start * HOP:stop * HOP]
        phones = [p["ipa"] for p in plan_en_v2(c.text)["phones"]]
        records.append({"id": c.key, "wav": speech, "feats": _features(speech, ctrl, start, stop), "ipas": phones})
    aligner, _ = _train_and_align_gmm(records, n_em=2)
    return aligner


def _gmm_spans(aligner, wave, ctrl, events):
    start, stop, quiet = _speech_edges(wave, ctrl)
    speech = wave[start * HOP:stop * HOP]
    feat = _features(speech, ctrl, start, stop)
    bounds = _align_with_trained_gmm(aligner, speech, feat, [e.ipa for e in events])
    spans = np.asarray([(a + start, b + start) for a, _, b in bounds], dtype=int)
    if spans.shape != (len(events), 2) or np.any(spans[:, 1] <= spans[:, 0]):
        raise ReferenceAlignmentError("GMM alignment did not cover the utterance")
    gaps = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    quiet_gaps = [(int(a), int(b)) for a, b in gaps.reshape(-1, 2) if start < a and b < stop and b - a >= 10]
    for i, (left, right) in enumerate(zip(events, events[1:])):
        if left.word_id == right.word_id or not (left.is_phrase_final or left.pause_after_ms >= 25):
            continue
        a, boundary = spans[i]
        _, b = spans[i + 1]
        possible = [
            (s, e) for s, e in quiet_gaps
            if a + 2 <= s < b - 2 and a + 2 < e <= b - 2 and abs((s + e) / 2 - boundary) <= 16
        ]
        if possible:
            pause_start, pause_end = min(possible, key=lambda gap: abs(sum(gap) / 2 - boundary))
            spans[i, 1], spans[i + 1, 0] = pause_start, pause_end
    return spans


def _zh_spans(case, data, events):
    if case.speaker == "bznsyp":
        labeled = _parse_interval_file(BZNSYP / "PhoneLabeling" / f"{case.uid}.interval")
        if labeled is None:
            raise ReferenceAlignmentError(f"Missing onset/rime intervals for {case.uid}")
        bounds = [[round(row[k] * SR / HOP) for k in ("start_s", "split_s", "end_s")] for row in labeled]
    else:
        row = data.zh_bounds[case.uid]
        offset = round(row["trim_start_sample"] / HOP)
        bounds = [
            [offset + s["syl_start"], offset + max(s["syl_start"], s["f_split"]), offset + s["syl_end"]]
            for s in row["syllables"]
        ]
    syllables = [list(group) for _, group in groupby(events, key=lambda e: e.word_id)]
    if len(bounds) != len(syllables):
        raise ReferenceAlignmentError(f"{case.key}: {len(bounds)} reference syllables vs {len(syllables)} from M12")
    spans = []
    for phones, (start, split, end) in zip(syllables, bounds):
        _, _, onset, _ = phones[0].word_id.split("_", 3)
        # The labels observe the onset/rime split. Use model proportions inside the rime.
        if onset and len(phones) > 1 and start < split < end:
            spans.append((start, split))
            phones, start = phones[1:], split
        widths = np.array([p.end_fr - p.start_fr for p in phones])
        divisions = start + np.rint((end - start) * np.r_[0, widths.cumsum()] / widths.sum()).astype(int)
        spans.extend(zip(divisions[:-1], divisions[1:]))
    return np.asarray(spans, dtype=int)


def reference_spans(case, data, aligner, wave, ctrl, events: list[PhoneEvent], *, force_align=False):
    if case.lang == "zh" and not force_align:
        spans = _zh_spans(case, data, events)
    else:
        spans = _gmm_spans(aligner, wave, ctrl, events)
    spans = np.clip(spans, 0, len(ctrl.voiced))
    if (np.any(spans[:, 1] <= spans[:, 0]) or np.any(spans[1:, 0] < spans[:-1, 1])
            or len(spans) != len(events)):
        raise ReferenceAlignmentError(f"Invalid reference spans for {case.key}: {spans.tolist()}")
    return spans
