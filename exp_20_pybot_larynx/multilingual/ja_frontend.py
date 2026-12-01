"""Zero-ML Japanese (`ja`) LanguageFrontend using `pyopenjtalk` G2P + Tokyo Pitch Accent."""
from __future__ import annotations

import math
from pathlib import Path
import re
from threading import Lock
from typing import Any
import zlib

import numpy as np
from scipy.signal import lfilter

from exp_20_pybot_larynx import HOP
from exp_20_pybot_larynx.crossling.en_prosody_stage10 import _qta_smooth_2nd_order
from exp_20_pybot_larynx.frontend.prosody_rules import _F0_AR1_SIGMA
from exp_20_pybot_larynx.multilingual.schema import (
    PhoneEvent,
    lookup_ipa_info,
    normalize_prosody_tag,
)

PROSODY_JA_TABLES_PATH = Path(__file__).resolve().parent / "prosody_ja_tables.npz"

_DEVOICED_VOWELS = frozenset({"A", "I", "U", "E", "O"})
_JA_VOWELS = frozenset({"a", "i", "u", "e", "o", "A", "I", "U", "E", "O"})
_FRICATIVE_NEXT = frozenset({"s", "sh", "f", "h", "hy"})
_CONSONANT_DEFAULT_MS: dict[str, float] = {
    "p": 70.0,
    "b": 55.0,
    "t": 68.0,
    "d": 52.0,
    "k": 72.0,
    "ɡ": 55.0,
    "ts": 88.0,
    "tɕ": 88.0,
    "dʑ": 72.0,
    "dz": 70.0,
    "s": 96.0,
    "ɕ": 98.0,
    "z": 66.0,
    "ʑ": 66.0,
    "ɸ": 84.0,
    "h": 72.0,
    "ç": 78.0,
    "m": 58.0,
    "n": 54.0,
    "ɲ": 58.0,
    "ɾ": 36.0,
    "w": 52.0,
    "j": 48.0,
    "v": 58.0,
}

# Shared OpenJTalk -> Universal IPA mapping (used by both JapaneseFrontend and build_ja_tokens)
OPENJTALK_TO_IPA: dict[str, str] = {
    "a": "a",
    "i": "i",
    "u": "ɯ",
    "e": "e",
    "o": "o",
    "A": "a",
    "I": "i",
    "U": "ɯ",
    "E": "e",
    "O": "o",
    "N": "ɴ",
    "p": "p",
    "b": "b",
    "t": "t",
    "d": "d",
    "k": "k",
    "g": "ɡ",
    "s": "s",
    "sh": "ɕ",
    "z": "z",
    "j": "dʑ",
    "ts": "ts",
    "ch": "tɕ",
    "f": "ɸ",
    "h": "h",
    "hy": "ç",
    "m": "m",
    "n": "n",
    "ny": "ɲ",
    "r": "ɾ",
    "w": "w",
    "y": "j",
    "v": "v",
    "kw": "k",
    "gw": "ɡ",
    "dz": "dz",
}

_PALATAL_SPLIT: dict[str, tuple[str, str]] = {
    "ky": ("k", "j"),
    "gy": ("ɡ", "j"),
    "py": ("p", "j"),
    "by": ("b", "j"),
    "my": ("m", "j"),
    "ry": ("ɾ", "j"),
    "ty": ("t", "j"),
    "dy": ("d", "j"),
}

_LAB_RE = re.compile(
    r"^[^^]+\^([^-]+)-([^+]+)\+([^=]+)=[^/]*"
    r"/A:([^+]+)\+([^+]+)\+([^/]+)/B:"
    r".*?/F:([^_]+)_([^#]+)#([^_]+)_"
)

_JA_TABLE_LOCK = Lock()
_JA_DUR_CACHE_PATH: str | None = None
_JA_DUR_CACHE: dict[str, float] | None = None


def is_ja_frontend_ready() -> bool:
    """Return True when `pyopenjtalk` (zero-neural G2P dictionary) can be imported."""
    try:
        import pyopenjtalk  # noqa: F401
        return True
    except Exception:
        return False


def clear_ja_prosody_cache() -> None:
    global _JA_DUR_CACHE_PATH, _JA_DUR_CACHE
    with _JA_TABLE_LOCK:
        _JA_DUR_CACHE_PATH = None
        _JA_DUR_CACHE = None


def load_ja_prosody_tables(path: Path | str = PROSODY_JA_TABLES_PATH) -> dict[str, float]:
    """Load optional empirical per-phone median durations (`allow_pickle=False`)."""
    global _JA_DUR_CACHE_PATH, _JA_DUR_CACHE
    p = Path(path)
    p_str = str(p.resolve()) if p.is_file() else str(p)
    with _JA_TABLE_LOCK:
        if _JA_DUR_CACHE is not None and _JA_DUR_CACHE_PATH == p_str:
            return _JA_DUR_CACHE
    tbl: dict[str, float] = {}
    if p.is_file():
        with np.load(p, allow_pickle=False) as d:
            keys = d["phone_keys"]
            durs = d["med_dur_ms"]
            for k, val in zip(keys, durs):
                v = float(val)
                if math.isfinite(v) and v > 5.0:
                    tbl[str(k)] = v
    with _JA_TABLE_LOCK:
        _JA_DUR_CACHE = tbl
        _JA_DUR_CACHE_PATH = p_str
    return tbl


def split_openjtalk_phone(p3: str) -> list[tuple[str, float, bool]]:
    """Map an OpenJTalk phoneme to `[(ipa, dur_frac, is_devoiced), ...]` consistently for frontend & KB."""
    tok = str(p3 or "").strip()
    if tok in _PALATAL_SPLIT:
        c_ipa, g_ipa = _PALATAL_SPLIT[tok]
        return [(c_ipa, 0.56, False), (g_ipa, 0.44, False)]
    devoiced = tok in _DEVOICED_VOWELS
    ipa = OPENJTALK_TO_IPA.get(tok)
    if ipa is None:
        ipa = OPENJTALK_TO_IPA.get(tok.lower(), "ə")
    return [(ipa, 1.0, devoiced)]


def _parse_int_or_none(s: str) -> int | None:
    if not s or s == "xx":
        return None
    try:
        return int(s)
    except ValueError:
        return None


def parse_openjtalk_fullcontext(labels: list[str]) -> list[dict[str, Any]]:
    """Parse OpenJTalk full-context labels into structured phone tokens."""
    out: list[dict[str, Any]] = []
    for line in labels:
        m = _LAB_RE.match(line.strip())
        if not m:
            continue
        p2, p3, p4, a1_s, a2_s, a3_s, f1_s, f2_s, f3_s = m.groups()
        out.append(
            {
                "prev": p2,
                "phone": p3,
                "next": p4,
                "a1": _parse_int_or_none(a1_s),
                "a2": _parse_int_or_none(a2_s),
                "a3": _parse_int_or_none(a3_s),
                "f1": _parse_int_or_none(f1_s),
                "f2": _parse_int_or_none(f2_s),
                "f3": _parse_int_or_none(f3_s),
            }
        )
    return out


class JapaneseFrontend:
    """Pluggable Japanese (`ja`) frontend producing IPA PhoneEvents + Tokyo Pitch Accent F0."""

    lang: str = "ja"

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

        import pyopenjtalk

        labels = pyopenjtalk.extract_fullcontext(txt)
        parsed = parse_openjtalk_fullcontext(labels)
        if not parsed:
            return [], np.zeros(0, dtype=np.float64), np.zeros(0, dtype=bool)

        # Trim outer sil markers cleanly
        while parsed and parsed[0]["phone"] == "sil":
            parsed.pop(0)
        while parsed and parsed[-1]["phone"] == "sil":
            parsed.pop()
        if not parsed:
            return [], np.zeros(0, dtype=np.float64), np.zeros(0, dtype=bool)

        dur_tbl = load_ja_prosody_tables()
        eff_speed = max(0.60, min(1.60, float(speed)))
        eff_pause = max(0.40, min(2.00, float(pause_scale)))
        eff_base = float(np.clip(base_f0_hz * (1.01 if embedded_in_zh else 1.0), 65.0, 440.0))
        q_txt = txt.rstrip().endswith(("?", "？"))
        q_flag = bool(is_question) if is_question is not None else q_txt

        # Assign accent phrase IDs & breath groups (phrase breaks when a2 drops back to 1 or pause occurs)
        phrase_id = 0
        breath_id = 0
        prev_a2: int | None = None
        last_phrase_f3: int | None = None
        for idx_p, item in enumerate(parsed):
            ph = item["phone"]
            if ph in ("pau", "sil"):
                phrase_id += 1
                breath_id += 1
                prev_a2 = None
                item["phrase_id"] = -1
                item["breath_id"] = breath_id
                continue
            a2 = item["a2"]
            if prev_a2 is not None and a2 is not None and a2 == 1 and prev_a2 > 1 and parsed[idx_p - 1]["phone"] not in ("pau", "sil"):
                # New accent phrase starts on consonant/onset preceding mora 1
                phrase_id += 1
            elif item["phone"] == "cl" and idx_p > 0 and parsed[idx_p - 1]["phone"] not in ("pau", "sil"):
                pass
            item["phrase_id"] = phrase_id
            item["breath_id"] = breath_id
            if a2 is not None:
                prev_a2 = a2
            if item["f3"] is not None:
                last_phrase_f3 = item["f3"]
        if is_question is None and last_phrase_f3 == 1:
            q_flag = True

        # Track accented phrase count per breath group for Tokyo downstep
        phrase_meta: dict[int, tuple[int, int, int]] = {}
        downsteps_by_phrase: dict[int, int] = {}
        seen_accented_in_breath: dict[int, int] = {}
        for it in parsed:
            pid = int(it["phrase_id"])
            if pid < 0 or pid in phrase_meta:
                continue
            mora_cnt = max(1, int(it["f1"] or 1))
            acc_type = int(it["f2"] or 0)
            bid = int(it["breath_id"])
            ds = seen_accented_in_breath.get(bid, 0)
            phrase_meta[pid] = (mora_cnt, acc_type, bid)
            downsteps_by_phrase[pid] = ds
            if acc_type > 0:
                seen_accented_in_breath[bid] = ds + 1

        n_raw = len(parsed)
        total_morae_est = max(1, sum(1 for x in parsed if x["phone"] in _JA_VOWELS or x["phone"] in ("N", "cl")))
        p0, p1 = float(clause_pos[0]), float(clause_pos[1])

        events: list[PhoneEvent] = []
        f0_chunks: list[np.ndarray] = []
        voi_chunks: list[np.ndarray] = []
        cur_fr = int(start_fr)
        prev_pause_ms = 0.0
        extra_cl_ms = 0.0

        for idx_p, it in enumerate(parsed):
            tok = it["phone"]
            nxt_tok = parsed[idx_p + 1]["phone"] if idx_p + 1 < n_raw else "sil"
            prv_tok = parsed[idx_p - 1]["phone"] if idx_p > 0 else "sil"
            is_last_nonpause = all(parsed[k]["phone"] in ("pau", "sil") for k in range(idx_p + 1, n_raw))

            if tok in ("pau", "sil"):
                p_ms = max(45.0, min(420.0, 165.0 * eff_pause / max(0.75, eff_speed)))
                nf = max(2, int(round(p_ms / 5.0)))
                events.append(
                    PhoneEvent(
                        ipa="sil",
                        allophone="sil",
                        lang="ja",
                        phone_key="sil",
                        prosody_tag=0,
                        start_fr=cur_fr,
                        end_fr=cur_fr + nf,
                        is_pause=True,
                        pause_prev_ms=float(nf * 5.0),
                        pause_after_ms=float(nf * 5.0),
                    )
                )
                f0_chunks.append(np.zeros(nf, dtype=np.float64))
                voi_chunks.append(np.zeros(nf, dtype=bool))
                cur_fr += nf
                prev_pause_ms = float(nf * 5.0)
                extra_cl_ms = 0.0
                continue

            if tok == "cl":
                # Geminate moraic consonant: merge into following fricative, else crisp voiceless stop hold
                cl_ms = max(40.0, dur_tbl.get("ja:cl", 72.0) / eff_speed)
                if nxt_tok in _FRICATIVE_NEXT:
                    extra_cl_ms += cl_ms
                    continue
                nf = max(4, int(round(cl_ms / 5.0)))
                dur_act = float(nf * 5.0)
                events.append(
                    PhoneEvent(
                        ipa="sil",
                        allophone="sil",
                        lang="ja",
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

            pid = int(it["phrase_id"])
            mora_cnt, acc_type, _bid = phrase_meta.get(pid, (1, 0, 0))
            a2 = max(1, int(it["a2"] or 1))
            ds_cnt = downsteps_by_phrase.get(pid, 0)

            # Tokyo Japanese H / L pattern for accent phrase (mora_cnt, acc_type)
            if acc_type == 0:
                is_high = a2 >= 2
                is_nuc = False
                post_drop = False
            elif acc_type == 1:
                is_high = a2 == 1
                is_nuc = a2 == 1
                post_drop = a2 >= 2
            else:
                is_high = 2 <= a2 <= acc_type
                is_nuc = a2 == acc_type
                post_drop = a2 > acc_type

            # Continuous pitch target in semitones relative to eff_base
            utt_u = p0 + (p1 - p0) * (float(idx_p) / float(max(1, n_raw - 1)))
            decl_st = 1.2 - 2.8 * utt_u
            if is_nuc:
                acc_st = 2.25
            elif is_high:
                acc_st = 1.65
            elif post_drop:
                acc_st = -2.05
            else:
                acc_st = -1.25
            base_st = acc_st + decl_st - 0.65 * min(3, ds_cnt)
            if q_flag and is_clause_final and a2 >= mora_cnt:
                end_st = base_st + 3.4
            else:
                end_st = base_st - (0.4 if is_nuc else 0.0)

            parts = split_openjtalk_phone(tok)
            if len(parts) == 1:
                ipa_main = parts[0][0]
                is_dev = parts[0][2]
                if tok == "N":
                    raw_ms = dur_tbl.get("ja:ɴ", 108.0)
                elif tok in _JA_VOWELS:
                    raw_ms = dur_tbl.get(f"ja:{ipa_main}", 46.0 if is_dev else 102.0)
                    if is_dev:
                        raw_ms = min(raw_ms, 52.0)
                    if prv_tok in _CONSONANT_DEFAULT_MS or prv_tok in _PALATAL_SPLIT or prv_tok in OPENJTALK_TO_IPA and prv_tok not in _JA_VOWELS:
                        raw_ms *= 0.88
                    if is_last_nonpause and is_clause_final:
                        raw_ms *= 1.32
                else:
                    raw_ms = dur_tbl.get(f"ja:{ipa_main}", _CONSONANT_DEFAULT_MS.get(ipa_main, 62.0))
                total_ms = max(22.0, (raw_ms + extra_cl_ms) / eff_speed)
                extra_cl_ms = 0.0
                sub_spans = [(ipa_main, total_ms, is_dev)]
            else:
                # Palatalized consonant C + j
                c_ipa, g_ipa = parts[0][0], parts[1][0]
                raw_ms = (
                    dur_tbl.get(f"ja:{c_ipa}", _CONSONANT_DEFAULT_MS.get(c_ipa, 62.0)) * 0.72
                    + dur_tbl.get(f"ja:{g_ipa}", 48.0) * 0.78
                    + extra_cl_ms
                )
                total_ms = max(40.0, raw_ms / eff_speed)
                extra_cl_ms = 0.0
                sub_spans = [
                    (c_ipa, total_ms * parts[0][1], False),
                    (g_ipa, total_ms * parts[1][1], False),
                ]

            for s_idx, (ipa_s, seg_ms, is_dev) in enumerate(sub_spans):
                nf = max(2, int(round(seg_ms / 5.0)))
                info = lookup_ipa_info(ipa_s)
                is_unvoiced = bool(info.voiceless_obstruent or is_dev)
                is_vow = info.manner in ("vowel", "diphthong")

                if is_unvoiced:
                    f0_seg = np.zeros(nf, dtype=np.float64)
                    voi_seg = np.zeros(nf, dtype=bool)
                else:
                    st_seg = np.linspace(base_st, end_st, nf, dtype=np.float64)
                    f0_seg = np.clip(eff_base * (2.0 ** (st_seg / 12.0)), 62.0, 460.0)
                    voi_seg = np.ones(nf, dtype=bool)

                tag_raw = 2 if is_nuc else (1 if is_high else 0)
                ptag = normalize_prosody_tag("ja", tag_raw, ipa_s)
                nxt_is_pause = (
                    (s_idx == len(sub_spans) - 1)
                    and (idx_p + 1 < n_raw)
                    and parsed[idx_p + 1]["phone"] in ("pau", "sil", "cl")
                )
                p_after = 120.0 if nxt_is_pause else 0.0
                same_prev = len(events) > 0 and not events[-1].is_pause and prev_pause_ms < 20.0 and events[-1].word_id == f"ja_p{pid}"
                same_next = not nxt_is_pause and (idx_p + 1 < n_raw) and int(parsed[idx_p + 1]["phrase_id"]) == pid

                events.append(
                    PhoneEvent(
                        ipa=ipa_s,
                        allophone=ipa_s,
                        lang="ja",
                        phone_key=f"ja:{ipa_s}",
                        prosody_tag=ptag,
                        start_fr=cur_fr,
                        end_fr=cur_fr + nf,
                        word_id=f"ja_p{pid}",
                        word_pos=1 if a2 == 1 and not same_prev else (3 if a2 >= mora_cnt else 2),
                        is_vowel=is_vow,
                        is_coda=(tok == "N"),
                        is_func_word=False,
                        is_phrase_final=(nxt_is_pause or (is_last_nonpause and is_clause_final and s_idx == len(sub_spans) - 1)),
                        is_pause=False,
                        pause_prev_ms=prev_pause_ms,
                        pause_after_ms=p_after,
                        same_word_prev=same_prev,
                        same_word_next=same_next,
                        gain_db=(0.6 if is_nuc else (-0.8 if is_dev else 0.0)),
                    )
                )
                f0_chunks.append(f0_seg)
                voi_chunks.append(voi_seg)
                cur_fr += nf
                prev_pause_ms = 0.0

        f0_all = np.concatenate(f0_chunks) if f0_chunks else np.zeros(0, dtype=np.float64)
        voi_all = np.concatenate(voi_chunks) if voi_chunks else np.zeros(0, dtype=bool)

        # Smooth contiguous voiced F0 contours smoothly via bidirectional 2nd-order qTA + subtle AR(1) flutter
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
                rng_u = np.random.default_rng(zlib.crc32(f"s14_ja|{int(seed)}|{total_morae_est}".encode("utf-8")) & 0xFFFFFFFF)
                rho = 0.76
                eps = rng_u.normal(0.0, 0.08 * math.sqrt(1.0 - rho * rho), size=len(f0_all))
                ar1 = lfilter((1.0,), (1.0, -rho), eps)
                f0_all[vm] = np.clip(f0_all[vm] * (2.0 ** (np.clip(ar1[vm], -0.35, 0.35) / 12.0)), 62.0, 460.0)

            from exp_20_pybot_larynx.multilingual.renderer import slew_limit_voiced_f0

            slew_limit_voiced_f0(f0_all, voi_all, max_step_st=0.65, n_iter=12)

        return events, f0_all, voi_all


__all__ = [
    "OPENJTALK_TO_IPA",
    "PROSODY_JA_TABLES_PATH",
    "JapaneseFrontend",
    "clear_ja_prosody_cache",
    "is_ja_frontend_ready",
    "load_ja_prosody_tables",
    "parse_openjtalk_fullcontext",
    "split_openjtalk_phone",
]
