"""Zero-ML Korean (`ko`) LanguageFrontend using Unicode Hangul G2P, Standard Phonology & K-ToBI."""
from __future__ import annotations

import math
from pathlib import Path
import re
from threading import Lock
from typing import Any
import zlib

import numpy as np
from scipy.signal import lfilter

from exp_20_pybot_larynx.crossling.en_prosody_stage10 import _qta_smooth_2nd_order
from exp_20_pybot_larynx.frontend.prosody_rules import _F0_AR1_SIGMA
from exp_20_pybot_larynx.multilingual.schema import (
    PhoneEvent,
    lookup_ipa_info,
    normalize_prosody_tag,
)

PROSODY_KO_TABLES_PATH = Path(__file__).resolve().parent / "prosody_ko_tables.npz"

_HANGUL_SYLL_BASE = 0xAC00
_HANGUL_SYLL_END = 0xD7A3

_CHO_LIST: tuple[str, ...] = (
    "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ",
    "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
)
_JUNG_LIST: tuple[str, ...] = (
    "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ", "ㅙ",
    "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
)
_JONG_LIST: tuple[str, ...] = (
    "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ",
    "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ",
    "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
)

# 7 coda representative neutralization (받침의 대표음)
_CODA_REP: dict[str, str] = {
    "": "",
    "ㄱ": "ㄱ", "ㄲ": "ㄱ", "ㅋ": "ㄱ", "ㄳ": "ㄱ", "ㄺ": "ㄱ",
    "ㄴ": "ㄴ", "ㄵ": "ㄴ", "ㄶ": "ㄴ",
    "ㄷ": "ㄷ", "ㅌ": "ㄷ", "ㅅ": "ㄷ", "ㅆ": "ㄷ", "ㅈ": "ㄷ", "ㅊ": "ㄷ", "ㅎ": "ㄷ",
    "ㄹ": "ㄹ", "ㄼ": "ㄹ", "ㄽ": "ㄹ", "ㄾ": "ㄹ", "ㅀ": "ㄹ",
    "ㅁ": "ㅁ", "ㄻ": "ㅁ",
    "ㅂ": "ㅂ", "ㅍ": "ㅂ", "ㅄ": "ㅂ", "ㄿ": "ㅂ",
    "ㅇ": "ㅇ",
}

_SINGLE_LIAISON_ONSET: dict[str, str] = {
    "ㄱ": "ㄱ", "ㄲ": "ㄲ", "ㄴ": "ㄴ", "ㄷ": "ㄷ", "ㄹ": "ㄹ",
    "ㅁ": "ㅁ", "ㅂ": "ㅂ", "ㅅ": "ㅅ", "ㅆ": "ㅆ", "ㅈ": "ㅈ",
    "ㅊ": "ㅊ", "ㅋ": "ㅋ", "ㅌ": "ㅌ", "ㅍ": "ㅍ",
}

_DOUBLE_LIAISON: dict[str, tuple[str, str]] = {
    "ㄳ": ("ㄱ", "ㅆ"),
    "ㄵ": ("ㄴ", "ㅈ"),
    "ㄺ": ("ㄹ", "ㄱ"),
    "ㄻ": ("ㄹ", "ㅁ"),
    "ㄼ": ("ㄹ", "ㅂ"),
    "ㄽ": ("ㄹ", "ㅆ"),
    "ㄾ": ("ㄹ", "ㅌ"),
    "ㄿ": ("ㄹ", "ㅍ"),
    "ㅄ": ("ㅂ", "ㅆ"),
}

_H_AFTER_CONSONANT_ASP: dict[str, tuple[str, str]] = {
    "ㄱ": ("", "ㅋ"),
    "ㄷ": ("", "ㅌ"),
    "ㅂ": ("", "ㅍ"),
    "ㅈ": ("", "ㅊ"),
    "ㄺ": ("ㄹ", "ㅋ"),
    "ㄼ": ("ㄹ", "ㅍ"),
    "ㄵ": ("ㄴ", "ㅊ"),
}

_H_BEFORE_CONSONANT_ASP: dict[str, str] = {
    "ㄱ": "ㅋ",
    "ㄷ": "ㅌ",
    "ㅈ": "ㅊ",
}

_NASALIZE_OBSTRUENT: dict[str, str] = {
    "ㄱ": "ㅇ",
    "ㄷ": "ㄴ",
    "ㅂ": "ㅁ",
}

_TENSIFY_ONSET: dict[str, str] = {
    "ㄱ": "ㄲ",
    "ㄷ": "ㄸ",
    "ㅂ": "ㅃ",
    "ㅅ": "ㅆ",
    "ㅈ": "ㅉ",
}

_LAX_VOICED_MAP: dict[str, str] = {
    "k": "ɡ",
    "t": "d",
    "p": "b",
    "tɕ": "dʑ",
}

_CHO_TO_IPA: dict[str, str] = {
    "ㄱ": "k",
    "ㄲ": "k͈",
    "ㄴ": "n",
    "ㄷ": "t",
    "ㄸ": "t͈",
    "ㄹ": "ɾ",
    "ㅁ": "m",
    "ㅂ": "p",
    "ㅃ": "p͈",
    "ㅅ": "s",
    "ㅆ": "s͈",
    "ㅇ": "",
    "ㅈ": "tɕ",
    "ㅉ": "tɕ͈",
    "ㅊ": "tɕʰ",
    "ㅋ": "kʰ",
    "ㅌ": "tʰ",
    "ㅍ": "pʰ",
    "ㅎ": "h",
}

_CODA_TO_ALLO: dict[str, tuple[str, str, bool]] = {
    "ㄱ": ("k", "k_coda", True),
    "ㄷ": ("t", "t_coda", True),
    "ㅂ": ("p", "p_coda", True),
    "ㄴ": ("n", "n", True),
    "ㅁ": ("m", "m", True),
    "ㅇ": ("ŋ", "ŋ", True),
    "ㄹ": ("l", "l", True),
}

_JUNG_TO_IPAS: dict[str, tuple[str, ...]] = {
    "ㅏ": ("a",),
    "ㅓ": ("ʌ",),
    "ㅗ": ("o",),
    "ㅜ": ("u",),
    "ㅡ": ("ɯ",),
    "ㅣ": ("i",),
    "ㅐ": ("ɛ",),
    "ㅔ": ("e",),
    "ㅑ": ("j", "a"),
    "ㅕ": ("j", "ʌ"),
    "ㅛ": ("j", "o"),
    "ㅠ": ("j", "u"),
    "ㅒ": ("j", "ɛ"),
    "ㅖ": ("j", "e"),
    "ㅘ": ("w", "a"),
    "ㅙ": ("w", "ɛ"),
    "ㅚ": ("w", "e"),
    "ㅝ": ("w", "ʌ"),
    "ㅞ": ("w", "e"),
    "ㅟ": ("w", "i"),
    "ㅢ": ("ɯ", "i"),
}

_PALATAL_JUNG = frozenset({"ㅣ", "ㅑ", "ㅕ", "ㅛ", "ㅠ", "ㅒ", "ㅖ", "ㅟ"})
_STRONG_AP_ONSETS = frozenset({"pʰ", "tʰ", "kʰ", "tɕʰ", "p͈", "t͈", "k͈", "s͈", "tɕ͈", "s", "ɕ", "h"})

_CONSONANT_DEFAULT_MS: dict[str, float] = {
    "p": 62.0,
    "b": 48.0,
    "pʰ": 86.0,
    "p͈": 88.0,
    "p_coda": 55.0,
    "t": 60.0,
    "d": 46.0,
    "tʰ": 84.0,
    "t͈": 86.0,
    "t_coda": 55.0,
    "k": 64.0,
    "ɡ": 48.0,
    "kʰ": 88.0,
    "k͈": 90.0,
    "k_coda": 56.0,
    "tɕ": 74.0,
    "dʑ": 58.0,
    "tɕʰ": 94.0,
    "tɕ͈": 96.0,
    "s": 90.0,
    "ɕ": 94.0,
    "s͈": 106.0,
    "h": 68.0,
    "ɦ": 32.0,
    "m": 58.0,
    "n": 54.0,
    "ŋ": 64.0,
    "ɾ": 34.0,
    "l": 60.0,
    "j": 44.0,
    "w": 46.0,
}

_SINO_DIGITS = ("영", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구")
_SINO_SMALL = ("", "십", "백", "천")
_SINO_BIG = ("", "만", "억", "조")

_KO_TABLE_LOCK = Lock()
_KO_DUR_CACHE_PATH: str | None = None
_KO_DUR_CACHE: dict[str, float] | None = None

_PAUSE_PUNCT_MS: dict[str, float] = {
    ",": 150.0,
    "，": 150.0,
    "、": 140.0,
    ";": 190.0,
    "；": 190.0,
    ":": 170.0,
    "：": 170.0,
    ".": 220.0,
    "。": 220.0,
    "!": 230.0,
    "！": 230.0,
    "?": 230.0,
    "？": 230.0,
    "…": 250.0,
}


def is_ko_frontend_ready() -> bool:
    """Pure-Python/NumPy Korean frontend requires no external package and is always ready."""
    return True


def clear_ko_prosody_cache() -> None:
    global _KO_DUR_CACHE_PATH, _KO_DUR_CACHE
    with _KO_TABLE_LOCK:
        _KO_DUR_CACHE_PATH = None
        _KO_DUR_CACHE = None


def load_ko_prosody_tables(path: Path | str = PROSODY_KO_TABLES_PATH) -> dict[str, float]:
    """Load optional empirical per-phone median durations (`allow_pickle=False`)."""
    global _KO_DUR_CACHE_PATH, _KO_DUR_CACHE
    p = Path(path)
    p_str = str(p.resolve()) if p.is_file() else str(p)
    with _KO_TABLE_LOCK:
        if _KO_DUR_CACHE is not None and _KO_DUR_CACHE_PATH == p_str:
            return _KO_DUR_CACHE
    tbl: dict[str, float] = {}
    if p.is_file():
        with np.load(p, allow_pickle=False) as d:
            keys = d["phone_keys"]
            durs = d["med_dur_ms"]
            for k, val in zip(keys, durs):
                v = float(val)
                if math.isfinite(v) and v > 5.0:
                    tbl[str(k)] = v
    with _KO_TABLE_LOCK:
        _KO_DUR_CACHE = tbl
        _KO_DUR_CACHE_PATH = p_str
    return tbl


def _sino_int_to_ko(num: int) -> str:
    if num < 0:
        return "마이너스 " + _sino_int_to_ko(-num)
    if num == 0:
        return "영"
    secs: list[int] = []
    n = num
    while n > 0:
        secs.append(n % 10000)
        n //= 10000
    parts: list[str] = []
    for idx in range(len(secs) - 1, -1, -1):
        sec = secs[idx]
        if sec == 0:
            continue
        buf: list[str] = []
        for u in range(3, -1, -1):
            d = (sec // (10 ** u)) % 10
            if d == 0:
                continue
            if not (d == 1 and u > 0):
                buf.append(_SINO_DIGITS[d])
            buf.append(_SINO_SMALL[u])
        sec_str = "".join(buf)
        if sec == 1 and idx == 1:
            sec_str = ""
        parts.append(sec_str + _SINO_BIG[idx])
    return "".join(parts) or "영"


def _sino_num_str_to_ko(s: str) -> str:
    val = s.strip()
    if not val:
        return val
    neg = val.startswith("-")
    if neg:
        val = val[1:]
    if "." in val:
        a, b = val.split(".", 1)
        head = _sino_int_to_ko(int(a)) if a else "영"
        tail = "".join(_SINO_DIGITS[int(ch)] if ch.isdigit() else ch for ch in b)
        out = f"{head} 점 {tail}"
    else:
        if len(val) > 12 or (len(val) > 1 and val.startswith("0")):
            out = "".join(_SINO_DIGITS[int(ch)] if ch.isdigit() else ch for ch in val)
        else:
            out = _sino_int_to_ko(int(val))
    return ("마이너스 " + out) if neg else out


def normalize_korean_numbers(text: str) -> str:
    """Expand ASCII numbers, percentages, and years into Sino-Korean Hangul."""
    s = str(text or "")
    s = re.sub(r"(-?\d+(?:\.\d+)?)\s*%", lambda m: f"{_sino_num_str_to_ko(m.group(1))} 퍼센트", s)
    s = re.sub(r"(\d{1,4})\s*년", lambda m: f"{_sino_num_str_to_ko(m.group(1))}년", s)
    s = re.sub(r"(?<![A-Za-z0-9_.])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_.%])", lambda m: _sino_num_str_to_ko(m.group(1)), s)
    return s


def decompose_hangul_syllable(ch: str) -> tuple[str, str, str] | None:
    """Decompose a precomposed Hangul syllable `U+AC00..U+D7A3` into `(cho, jung, jong)`."""
    if len(ch) != 1:
        return None
    cp = ord(ch)
    if not (_HANGUL_SYLL_BASE <= cp <= _HANGUL_SYLL_END):
        return None
    off = cp - _HANGUL_SYLL_BASE
    cho = _CHO_LIST[off // 588]
    jung = _JUNG_LIST[(off % 588) // 28]
    jong = _JONG_LIST[off % 28]
    return cho, jung, jong


def _apply_eojeol_phonology(sylls: list[list[str]]) -> list[tuple[str, str, str]]:
    """Apply standard Korean phonological rules (표준발음법) across one Hangul word."""
    n = len(sylls)
    if n == 0:
        return []

    # 1. Palatalization (구개음화): ㄷ/ㅌ + 이/히 -> 지/치
    for i in range(n - 1):
        jong = sylls[i][2]
        cho_n, jung_n, _ = sylls[i + 1]
        if jung_n == "ㅣ":
            if cho_n == "ㅇ":
                if jong == "ㄷ":
                    sylls[i][2] = ""
                    sylls[i + 1][0] = "ㅈ"
                elif jong == "ㅌ":
                    sylls[i][2] = ""
                    sylls[i + 1][0] = "ㅊ"
                elif jong == "ㄾ":
                    sylls[i][2] = "ㄹ"
                    sylls[i + 1][0] = "ㅊ"
            elif cho_n == "ㅎ" and jong == "ㄷ":
                sylls[i][2] = ""
                sylls[i + 1][0] = "ㅊ"

    # 2. ㅎ aspiration (격음화) & ㅎ deletion (탈락)
    for i in range(n - 1):
        jong = sylls[i][2]
        cho_n = sylls[i + 1][0]
        if jong in ("ㅎ", "ㄶ", "ㅀ"):
            rem = {"ㅎ": "", "ㄶ": "ㄴ", "ㅀ": "ㄹ"}[jong]
            if cho_n in _H_BEFORE_CONSONANT_ASP:
                sylls[i][2] = rem
                sylls[i + 1][0] = _H_BEFORE_CONSONANT_ASP[cho_n]
            elif cho_n == "ㅅ":
                sylls[i][2] = rem
                sylls[i + 1][0] = "ㅆ"
            elif cho_n == "ㅇ":
                if jong == "ㅎ":
                    sylls[i][2] = ""
                elif jong == "ㄶ":
                    sylls[i][2] = ""
                    sylls[i + 1][0] = "ㄴ"
                else:
                    sylls[i][2] = ""
                    sylls[i + 1][0] = "ㄹ"
            elif cho_n == "ㄴ" and jong in ("ㅎ", "ㄶ"):
                sylls[i][2] = "ㄴ"
        elif cho_n == "ㅎ" and jong in _H_AFTER_CONSONANT_ASP:
            new_j, new_c = _H_AFTER_CONSONANT_ASP[jong]
            sylls[i][2] = new_j
            sylls[i + 1][0] = new_c

    # 3. Liaison (연음화) before ㅇ onset (non-empty coda excluding ㅇ=[ŋ])
    for i in range(n - 1):
        jong = sylls[i][2]
        cho_n = sylls[i + 1][0]
        if cho_n != "ㅇ" or not jong or jong == "ㅇ":
            continue
        if jong in _DOUBLE_LIAISON:
            nj, nc = _DOUBLE_LIAISON[jong]
            sylls[i][2] = nj
            sylls[i + 1][0] = nc
        elif jong in _SINGLE_LIAISON_ONSET:
            sylls[i][2] = ""
            sylls[i + 1][0] = _SINGLE_LIAISON_ONSET[jong]

    # 4. Coda simplification & neutralization to 7 representatives
    for i in range(n):
        sylls[i][2] = _CODA_REP.get(sylls[i][2], "")

    # 5 & 6. Nasalization (비음화) and Liquidization (유음화)
    for i in range(n - 1):
        jong = sylls[i][2]
        cho_n = sylls[i + 1][0]
        if not jong or cho_n == "ㅇ":
            continue
        if jong in _NASALIZE_OBSTRUENT and cho_n in ("ㄴ", "ㅁ"):
            sylls[i][2] = _NASALIZE_OBSTRUENT[jong]
        elif cho_n == "ㄹ" and jong in ("ㄱ", "ㄷ", "ㅂ", "ㅁ", "ㅇ"):
            sylls[i + 1][0] = "ㄴ"
            if jong in _NASALIZE_OBSTRUENT:
                sylls[i][2] = _NASALIZE_OBSTRUENT[jong]
        elif jong == "ㄴ" and cho_n == "ㄹ":
            sylls[i][2] = "ㄹ"
        elif jong == "ㄹ" and cho_n == "ㄴ":
            sylls[i + 1][0] = "ㄹ"

    # 7. Post-obstruent tensification (경음화)
    for i in range(n - 1):
        jong = sylls[i][2]
        cho_n = sylls[i + 1][0]
        if jong in ("ㄱ", "ㄷ", "ㅂ") and cho_n in _TENSIFY_ONSET:
            sylls[i + 1][0] = _TENSIFY_ONSET[cho_n]

    return [(s[0], s[1], s[2]) for s in sylls]


def korean_text_to_phones(text: str) -> list[dict[str, Any]]:
    """Convert raw Korean Hangul text into structured IPA phone dictionaries with eojeol/pause metadata.

    Shared verbatim between `KoreanFrontend.plan_run` and `build_ko_tokens.py` so training
    alignment and inference phonology match 100%.
    """
    norm = normalize_korean_numbers(text)
    if not norm.strip():
        return []

    tokens = re.findall(r"[\uac00-\ud7a3]+|[,.?!;:\u2026，、。！？；：]+|\s+", norm)
    out: list[dict[str, Any]] = []
    eojeol_idx = 0
    prev_is_voiced_seg = False
    prev_ipa: str | None = None
    pending_pause_ms = 0.0

    for tok in tokens:
        if tok.isspace():
            prev_is_voiced_seg = False
            prev_ipa = None
            continue
        if not ("\uac00" <= tok[0] <= "\ud7a3"):
            p_ms = 0.0
            for ch in tok:
                p_ms = max(p_ms, _PAUSE_PUNCT_MS.get(ch, 0.0))
            if p_ms > 0.0:
                pending_pause_ms = max(pending_pause_ms, p_ms)
                prev_is_voiced_seg = False
                prev_ipa = None
                if out and not out[-1].get("is_pause", False):
                    out.append({"is_pause": True, "pause_ms": p_ms, "punct": tok})
            continue

        decomposed: list[list[str]] = []
        for ch in tok:
            d = decompose_hangul_syllable(ch)
            if d is not None:
                decomposed.append([d[0], d[1], d[2]])
        if not decomposed:
            continue

        phon_sylls = _apply_eojeol_phonology(decomposed)
        e_id = f"ko_e{eojeol_idx}"
        e_start_idx = len(out)
        n_sylls = len(phon_sylls)

        for s_idx, (cho, jung, jong) in enumerate(phon_sylls):
            # Initial consonant
            if cho != "ㅇ":
                c_ipa = _CHO_TO_IPA.get(cho, "k")
                if cho == "ㄹ":
                    c_ipa = "l" if prev_ipa == "l" else "ɾ"
                elif cho == "ㅅ" and jung in _PALATAL_JUNG:
                    c_ipa = "ɕ"
                elif cho == "ㅎ" and s_idx > 0 and prev_is_voiced_seg:
                    # Intervocalic / post-sonorant Korean ㅎ weakens to a voiced glottal transition [ɦ]
                    c_ipa = "ɦ"
                elif prev_is_voiced_seg and c_ipa in _LAX_VOICED_MAP:
                    c_ipa = _LAX_VOICED_MAP[c_ipa]

                out.append(
                    {
                        "is_pause": False,
                        "ipa": c_ipa,
                        "allophone": c_ipa,
                        "is_coda": False,
                        "is_vowel": False,
                        "eojeol_idx": eojeol_idx,
                        "word_id": e_id,
                        "syll_idx": s_idx,
                        "n_sylls": n_sylls,
                        "pause_prev_ms": pending_pause_ms if len(out) == e_start_idx else 0.0,
                        "pause_after_ms": 0.0,
                    }
                )
                pending_pause_ms = 0.0
                c_info = lookup_ipa_info(c_ipa)
                prev_is_voiced_seg = bool(c_info.voiced)
                prev_ipa = c_ipa

            # Medial vowel / diphthong
            v_ipas = _JUNG_TO_IPAS.get(jung, ("ʌ",))
            if jung == "ㅢ":
                if n_sylls >= 3 and s_idx == n_sylls - 1 and cho == "ㅇ" and jong == "":
                    # Genitive / post-stem particle 의 -> [에]
                    v_ipas = ("e",)
                elif s_idx > 0 or cho != "ㅇ":
                    v_ipas = ("i",)
            for v_pos, v_ipa in enumerate(v_ipas):
                is_glide = v_ipa in ("j", "w")
                out.append(
                    {
                        "is_pause": False,
                        "ipa": v_ipa,
                        "allophone": v_ipa,
                        "is_coda": False,
                        "is_vowel": not is_glide,
                        "eojeol_idx": eojeol_idx,
                        "word_id": e_id,
                        "syll_idx": s_idx,
                        "n_sylls": n_sylls,
                        "pause_prev_ms": pending_pause_ms if (v_pos == 0 and len(out) == e_start_idx) else 0.0,
                        "pause_after_ms": 0.0,
                    }
                )
                pending_pause_ms = 0.0
                prev_is_voiced_seg = True
                prev_ipa = v_ipa

            # Final coda consonant
            if jong and jong in _CODA_TO_ALLO:
                f_ipa, f_allo, f_coda = _CODA_TO_ALLO[jong]
                out.append(
                    {
                        "is_pause": False,
                        "ipa": f_ipa,
                        "allophone": f_allo,
                        "is_coda": f_coda,
                        "is_vowel": False,
                        "eojeol_idx": eojeol_idx,
                        "word_id": e_id,
                        "syll_idx": s_idx,
                        "n_sylls": n_sylls,
                        "pause_prev_ms": 0.0,
                        "pause_after_ms": 0.0,
                    }
                )
                f_info = lookup_ipa_info(f_ipa)
                prev_is_voiced_seg = bool(f_info.voiced)
                prev_ipa = f_allo

        eojeol_idx += 1

    # Remove trailing standalone pause item if nothing follows it
    while out and out[-1].get("is_pause", False):
        out.pop()

    # Annotate boundary pauses & within-word neighbor metadata
    for i, item in enumerate(out):
        if item.get("is_pause", False):
            continue
        if i + 1 < len(out) and out[i + 1].get("is_pause", False):
            item["pause_after_ms"] = float(out[i + 1]["pause_ms"])
        if i > 0 and out[i - 1].get("is_pause", False):
            item["pause_prev_ms"] = float(out[i - 1]["pause_ms"])
        item["same_word_prev"] = (
            i > 0 and (not out[i - 1].get("is_pause", False)) and out[i - 1]["eojeol_idx"] == item["eojeol_idx"]
        )
        item["same_word_next"] = (
            i + 1 < len(out) and (not out[i + 1].get("is_pause", False)) and out[i + 1]["eojeol_idx"] == item["eojeol_idx"]
        )
    return out


class KoreanFrontend:
    """Pluggable Korean (`ko`) frontend producing IPA PhoneEvents + Seoul K-ToBI F0."""

    lang: str = "ko"

    def plan_run(
        self,
        text_or_units: Any,
        *,
        base_f0_hz: float,
        speed: float = 1.0,
        pause_scale: float = 1.0,
        seed: int = 2026,
        clause_pos: tuple[float, float] = (0.0, 1.0),
        is_clause_final: bool = True,
        start_fr: int = 0,
        is_question: bool | None = None,
        embedded_in_zh: bool = False,
        expressive_seg: Any | None = None,
    ) -> tuple[list[PhoneEvent], np.ndarray, np.ndarray]:
        txt = str(text_or_units or "").strip() if isinstance(text_or_units, str) else "".join(
            str(u.get("token") or u.get("hanzi") or "") for u in (text_or_units or [])
        ).strip()
        if not txt:
            return [], np.zeros(0, dtype=np.float64), np.zeros(0, dtype=bool)

        phones = korean_text_to_phones(txt)
        if not phones:
            return [], np.zeros(0, dtype=np.float64), np.zeros(0, dtype=bool)

        dur_tbl = load_ko_prosody_tables()
        eff_speed = max(0.60, min(1.60, float(speed)))
        eff_pause = max(0.40, min(2.00, float(pause_scale)))
        eff_base = float(np.clip(base_f0_hz * (1.01 if embedded_in_zh else 1.0), 65.0, 440.0))
        q_flag = bool(is_question) if is_question is not None else txt.rstrip().endswith(("?", "？"))

        # Group eojeols into Accentual Phrases (AP): reset on pauses or every ~4-6 syllables
        ap_id = 0
        ap_sylls = 0
        last_eojeol = -1
        last_syll = -1
        ap_first_ipa: dict[int, str] = {}
        ap_syll_count: dict[int, int] = {}
        ap_global_syll: list[tuple[int, int]] = []  # (ap_id, syll_idx_within_ap)

        for it in phones:
            if it.get("is_pause", False):
                ap_id += 1
                ap_sylls = 0
                last_eojeol = -1
                last_syll = -1
                ap_global_syll.append((-1, 0))
                continue
            eo = int(it["eojeol_idx"])
            sy = int(it["syll_idx"])
            if last_eojeol != -1 and eo != last_eojeol:
                # Start new AP if current AP already has >= 4 syllables or upcoming word >= 3 syllables
                if ap_sylls >= 4 or int(it["n_sylls"]) >= 3:
                    ap_id += 1
                    ap_sylls = 0
            if ap_id not in ap_first_ipa:
                ap_first_ipa[ap_id] = str(it["allophone"])
            if eo != last_eojeol or sy != last_syll:
                cur_sy = ap_syll_count.get(ap_id, 0)
                ap_syll_count[ap_id] = cur_sy + 1
                ap_sylls = cur_sy + 1
                last_eojeol = eo
                last_syll = sy
            ap_global_syll.append((ap_id, max(0, ap_syll_count.get(ap_id, 1) - 1)))

        n_raw = len(phones)
        p0, p1 = float(clause_pos[0]), float(clause_pos[1])
        events: list[PhoneEvent] = []
        f0_chunks: list[np.ndarray] = []
        voi_chunks: list[np.ndarray] = []
        cur_fr = int(start_fr)
        prev_pause_ms = 0.0

        for idx_p, it in enumerate(phones):
            is_last_nonpause = all(phones[k].get("is_pause", False) for k in range(idx_p + 1, n_raw))
            if it.get("is_pause", False):
                p_ms = max(45.0, min(420.0, float(it["pause_ms"]) * eff_pause / max(0.75, eff_speed)))
                nf = max(2, int(round(p_ms / 5.0)))
                dur_act = float(nf * 5.0)
                events.append(
                    PhoneEvent(
                        ipa="sil",
                        allophone="sil",
                        lang="ko",
                        phone_key="sil",
                        prosody_tag=0,
                        start_fr=cur_fr,
                        end_fr=cur_fr + nf,
                        is_pause=True,
                        pause_prev_ms=dur_act,
                        pause_after_ms=dur_act,
                    )
                )
                f0_chunks.append(np.zeros(nf, dtype=np.float64))
                voi_chunks.append(np.zeros(nf, dtype=bool))
                cur_fr += nf
                prev_pause_ms = dur_act
                continue

            cur_ap, sy_in_ap = ap_global_syll[idx_p]
            n_ap_sy = max(1, ap_syll_count.get(cur_ap, 1))
            strong_init = ap_first_ipa.get(cur_ap, "") in _STRONG_AP_ONSETS

            # Seoul K-ToBI: strong onset -> H-H-L-H; lax/sonorant onset -> L-H-L-H
            if strong_init:
                if sy_in_ap == 0:
                    ap_st = 1.80
                    tone_tag = 2
                elif sy_in_ap == n_ap_sy - 1 and n_ap_sy >= 2:
                    ap_st = 0.90
                    tone_tag = 1
                elif sy_in_ap == 1 and n_ap_sy <= 3:
                    ap_st = 1.25
                    tone_tag = 1
                else:
                    ap_st = -0.35
                    tone_tag = 0
            else:
                if sy_in_ap == 0:
                    ap_st = -1.40
                    tone_tag = 0
                elif sy_in_ap == 1:
                    ap_st = 1.40
                    tone_tag = 2
                elif sy_in_ap == n_ap_sy - 1 and n_ap_sy >= 3:
                    ap_st = 0.85
                    tone_tag = 1
                else:
                    ap_st = -0.30
                    tone_tag = 0

            utt_u = p0 + (p1 - p0) * (float(idx_p) / float(max(1, n_raw - 1)))
            decl_st = 1.0 - 2.6 * utt_u
            base_st = ap_st + decl_st
            is_ip_end = is_last_nonpause and is_clause_final
            if is_ip_end:
                end_st = base_st + (3.5 if q_flag else -2.4)
            else:
                end_st = base_st - (0.25 if tone_tag == 2 else 0.0)

            ipa_s = str(it["ipa"])
            allo_s = str(it["allophone"])
            is_vow = bool(it["is_vowel"])
            is_coda = bool(it["is_coda"])
            pk = f"ko:{allo_s}"
            info = lookup_ipa_info(ipa_s)

            if is_vow:
                raw_ms = dur_tbl.get(pk, 92.0)
                if idx_p > 0 and not phones[idx_p - 1].get("is_pause", False) and not phones[idx_p - 1]["is_vowel"]:
                    raw_ms *= 0.90
                if is_last_nonpause and is_clause_final:
                    raw_ms *= 1.28
            else:
                raw_ms = dur_tbl.get(pk, _CONSONANT_DEFAULT_MS.get(allo_s, _CONSONANT_DEFAULT_MS.get(ipa_s, 60.0)))
                if is_coda and is_last_nonpause and is_clause_final:
                    raw_ms *= 1.15
                if is_coda and info.manner == "stop":
                    raw_ms = float(np.clip(raw_ms, 35.0, 68.0))
                elif info.voiceless_obstruent and info.manner in ("stop", "affricate"):
                    raw_ms = float(np.clip(raw_ms, 35.0, 92.0))
                elif ipa_s == "ɦ":
                    raw_ms = float(np.clip(raw_ms, 20.0, 36.0))
                elif ipa_s in ("j", "w"):
                    raw_ms = max(35.0, float(raw_ms))

            seg_ms = max(22.0, raw_ms / eff_speed)
            nf = max(2, int(round(seg_ms / 5.0)))

            if info.voiceless_obstruent:
                f0_seg = np.zeros(nf, dtype=np.float64)
                voi_seg = np.zeros(nf, dtype=bool)
            else:
                st_seg = np.linspace(base_st, end_st, nf, dtype=np.float64)
                f0_seg = np.clip(eff_base * (2.0 ** (st_seg / 12.0)), 62.0, 460.0)
                voi_seg = np.ones(nf, dtype=bool)

            ptag = normalize_prosody_tag("ko", tone_tag, ipa_s)
            nxt_is_pause = (idx_p + 1 < n_raw) and bool(phones[idx_p + 1].get("is_pause", False))
            p_after = float(it["pause_after_ms"])
            same_prev = bool(it.get("same_word_prev", False)) and prev_pause_ms < 20.0
            same_next = bool(it.get("same_word_next", False)) and p_after < 20.0
            wpos = 1 if not same_prev else (3 if not same_next else 2)
            if (not same_prev) and (not same_next):
                wpos = 0

            events.append(
                PhoneEvent(
                    ipa=ipa_s,
                    allophone=allo_s,
                    lang="ko",
                    phone_key=pk,
                    prosody_tag=ptag,
                    start_fr=cur_fr,
                    end_fr=cur_fr + nf,
                    word_id=str(it["word_id"]),
                    word_pos=wpos,
                    is_vowel=is_vow,
                    is_coda=is_coda,
                    is_func_word=False,
                    is_phrase_final=(nxt_is_pause or (is_last_nonpause and is_clause_final)),
                    is_pause=False,
                    pause_prev_ms=prev_pause_ms,
                    pause_after_ms=p_after,
                    same_word_prev=same_prev,
                    same_word_next=same_next,
                    gain_db=(0.5 if tone_tag == 2 else (-0.4 if is_coda else 0.0)),
                )
            )
            f0_chunks.append(f0_seg)
            voi_chunks.append(voi_seg)
            cur_fr += nf
            prev_pause_ms = 0.0

        f0_all = np.concatenate(f0_chunks) if f0_chunks else np.zeros(0, dtype=np.float64)
        voi_all = np.concatenate(voi_chunks) if voi_chunks else np.zeros(0, dtype=bool)

        vm = voi_all & (f0_all > 40.0)
        if np.any(vm):
            vi = vm.astype(np.int8)
            dv = np.diff(np.pad(vi, (1, 1)))
            for s, e in zip(np.flatnonzero(dv == 1), np.flatnonzero(dv == -1)):
                if (e - s) >= 3:
                    lf0 = 12.0 * np.log2(f0_all[s:e] / eff_base)
                    lf0_f = _qta_smooth_2nd_order(lf0, tau_ms=22.0, hop_ms=5.0)
                    lf0_b = _qta_smooth_2nd_order(lf0[::-1], tau_ms=22.0, hop_ms=5.0)[::-1]
                    f0_all[s:e] = np.clip(eff_base * (2.0 ** (0.5 * (lf0_f + lf0_b) / 12.0)), 62.0, 460.0)

            if _F0_AR1_SIGMA > 0.0 and len(f0_all) > 4:
                rng_u = np.random.default_rng(zlib.crc32(f"s15_ko|{int(seed)}|{n_raw}".encode("utf-8")) & 0xFFFFFFFF)
                rho = 0.76
                eps = rng_u.normal(0.0, 0.08 * math.sqrt(1.0 - rho * rho), size=len(f0_all))
                ar1 = lfilter((1.0,), (1.0, -rho), eps)
                f0_all[vm] = np.clip(f0_all[vm] * (2.0 ** (np.clip(ar1[vm], -0.35, 0.35) / 12.0)), 62.0, 460.0)

            from exp_20_pybot_larynx.multilingual.renderer import slew_limit_voiced_f0

            slew_limit_voiced_f0(f0_all, voi_all, max_step_st=0.65, n_iter=12)

        return events, f0_all, voi_all


__all__ = [
    "PROSODY_KO_TABLES_PATH",
    "KoreanFrontend",
    "clear_ko_prosody_cache",
    "decompose_hangul_syllable",
    "is_ko_frontend_ready",
    "korean_text_to_phones",
    "load_ko_prosody_tables",
    "normalize_korean_numbers",
]
