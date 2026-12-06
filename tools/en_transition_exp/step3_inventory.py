"""Step 3a: Zero-leakage inventory audit of local real-human English corpora.

Counts available tokens, unique words, unique sentences, and speakers across:
  1. Pre-aligned LJSpeech (`en_stage10_train_tokens.pkl` + `en_stage10_heldout.pkl`)
  2. Pre-aligned SF Bilingual EN (`sf_bilingual_train_tokens.pkl` + `sf_bilingual_heldout.pkl`)
  3. 16 non-frozen CMU-ARCTIC speakers from local HF cache (`datasets--MikhailT--cmu-arctic`),
     strictly excluding frozen speakers (`bdl`, `rms`) and all frozen eval texts.
  4. Optional transcript check of full `ljspeech_raw/LJSpeech-1.1/metadata.csv` (not aligned yet)
     to know whether extra `ljspeech` single-speaker sentences exist locally.

Saves `exp_20_pybot_larynx/samples/en_transition_exp/step3_inventory.json`.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path
import pickle
import re
import sys
from typing import Any

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import EXP_DIR
from exp_20_pybot_larynx.crossling.en_articulation import VOWEL_IPAS
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2

OUT_DIR = EXP_DIR / "samples" / "en_transition_exp"
OUT_JSON = OUT_DIR / "step3_inventory.json"

STOP_IPAS = ("p", "t", "k", "b", "d", "ɡ")
APPROX_IPAS = frozenset({"l", "ɹ", "w", "j"})
LEGAL_ONSET_L = frozenset({"p", "b", "k", "ɡ"})
LEGAL_ONSET_OTHER_APPROX = frozenset({
    ("p", "ɹ"), ("b", "ɹ"), ("t", "ɹ"), ("d", "ɹ"), ("k", "ɹ"), ("ɡ", "ɹ"),
    ("t", "w"), ("d", "w"), ("k", "w"), ("ɡ", "w"),
    ("p", "j"), ("b", "j"), ("k", "j"),
})
LEGAL_ONSET_CTXS = frozenset({
    "onset_cluster_l_init",
    "onset_cluster_l_med",
    "onset_cluster_other_approx_init",
    "onset_cluster_other_approx_med",
})
FROZEN_SPEAKERS = frozenset({"bdl", "rms", "ascend_2", "ascend_17", "sparkle"})


def _norm_text(s: str) -> str:
    return "".join(re.findall(r"[^\W_]+", str(s).casefold()))


def load_frozen_exclusions() -> tuple[set[str], set[str]]:
    """Return `(frozen_speakers, frozen_norm_texts)` from all frozen eval sets."""
    frozen_texts: set[str] = set()
    xling_path = EXP_DIR / "eval_sets" / "xling_v1.json"
    if xling_path.is_file():
        x = json.loads(xling_path.read_text(encoding="utf-8"))
        for key in ("fixed_texts_en",):
            for row in x.get(key, []):
                if isinstance(row, dict) and row.get("text"):
                    frozen_texts.add(_norm_text(row["text"]))
                elif isinstance(row, str):
                    frozen_texts.add(_norm_text(row))
        for _spk, tgt in (x.get("targets") or {}).items():
            for bucket in ("enroll_en", "synth_texts_en", "heldout_real_en", "dev_texts_en"):
                for row in tgt.get(bucket, []):
                    if isinstance(row, dict) and row.get("text"):
                        frozen_texts.add(_norm_text(row["text"]))

    split_path = EXP_DIR / "samples" / "paired_timbre" / "data" / "split.json"
    if split_path.is_file():
        sp = json.loads(split_path.read_text(encoding="utf-8"))
        texts = sp.get("texts") or {}
        ids = sp.get("ids") or {}
        for grp in ("test", "test_enroll", "judge", "dev", "dev_enroll"):
            for uid in ids.get(grp, []):
                if uid in texts:
                    frozen_texts.add(_norm_text(texts[uid]))

    return set(FROZEN_SPEAKERS), frozen_texts


def classify_stop_context(
    ipa: str,
    next_ipa: str | None,
    same_word_next: bool,
    pause_after_ms: float,
    *,
    is_word_initial: bool = False,
) -> str | None:
    """Classify a stop token that currently gets `*_coda` under resolve_en_allophone.

    Enforces strict English phonotactic onset legality:
      - `stop + /l/` onset clusters only for {p, b, k, ɡ} (excludes *tl-/*dl- like `completely`/`badly`)
      - `stop + {ɹ, w, j}` onset clusters only for LEGAL_ONSET_OTHER_APPROX
      - word-internal obstruent/nasal codas (`accept`, `acts`, `admit`) stay in `true_coda_normal`.
    """
    if ipa not in STOP_IPAS:
        return None
    has_pause = float(pause_after_ms) >= 25.0 or next_ipa is None or next_ipa in ("SIL", "sil")
    if same_word_next and (next_ipa in VOWEL_IPAS):
        return None  # prevocalic onset stop (not lumped into *_coda)

    if same_word_next and not has_pause:
        if next_ipa == "l" and ipa in LEGAL_ONSET_L:
            return "onset_cluster_l_init" if is_word_initial else "onset_cluster_l_med"
        if (ipa, next_ipa) in LEGAL_ONSET_OTHER_APPROX:
            return "onset_cluster_other_approx_init" if is_word_initial else "onset_cluster_other_approx_med"
        return "true_coda_normal"

    if (not same_word_next) and (not has_pause):
        if next_ipa == "l":
            return "true_coda_pre_l"
        if next_ipa in ("ɹ", "w", "j"):
            return "true_coda_pre_approx"
    return "true_coda_normal"


class BucketCounter:
    def __init__(self) -> None:
        self.counts: dict[tuple[str, str], int] = defaultdict(int)
        self.words: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.speakers: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.texts: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.per_spk: dict[tuple[str, str, str], int] = defaultdict(int)

    def add(self, stop_ipa: str, ctx: str, word: str, speaker: str, norm_txt: str) -> None:
        k = (stop_ipa, ctx)
        self.counts[k] += 1
        self.words[k].add(word.lower())
        self.speakers[k].add(speaker)
        self.texts[k].add(norm_txt)
        self.per_spk[(stop_ipa, ctx, speaker)] += 1

    def to_summary(self) -> dict[str, Any]:
        by_ctx: dict[str, Any] = {}
        ctxs = sorted({c for _, c in self.counts})
        for ctx in ctxs:
            stops = {}
            tot_n = 0
            tot_words: set[str] = set()
            tot_spks: set[str] = set()
            tot_texts: set[str] = set()
            for st in STOP_IPAS:
                k = (st, ctx)
                n = self.counts.get(k, 0)
                if n == 0:
                    continue
                tot_n += n
                tot_words |= self.words[k]
                tot_spks |= self.speakers[k]
                tot_texts |= self.texts[k]
                spk_breakdown = {
                    spk: self.per_spk[(st, ctx, spk)]
                    for spk in sorted(self.speakers[k])
                }
                stops[st] = {
                    "n_tokens": n,
                    "n_words": len(self.words[k]),
                    "n_speakers": len(self.speakers[k]),
                    "n_unique_texts": len(self.texts[k]),
                    "sample_words": sorted(self.words[k])[:10],
                    "by_speaker": spk_breakdown,
                }
            by_ctx[ctx] = {
                "total_tokens": tot_n,
                "total_unique_words": len(tot_words),
                "total_speakers": len(tot_spks),
                "total_unique_texts": len(tot_texts),
                "by_stop": stops,
            }
        return by_ctx


def scan_prealigned_en10(bc: BucketCounter, frozen_texts: set[str]) -> dict[str, int]:
    kept_utts = 0
    skipped_frozen = 0
    for pkl_name in ("en_stage10_train_tokens.pkl", "en_stage10_heldout.pkl"):
        path = EXP_DIR / "crossling_data" / pkl_name
        if not path.is_file():
            continue
        with open(path, "rb") as f:
            d = pickle.load(f)
        for u in d["utterances"]:
            nt = _norm_text(u.get("text", ""))
            if nt in frozen_texts:
                skipped_frozen += 1
                continue
            kept_utts += 1
            phs = u.get("phones") or []
            spk = str(u.get("speaker", "ljspeech"))
            for i, ph in enumerate(phs):
                ipa = str(ph.get("ipa", ""))
                if ipa not in STOP_IPAS:
                    continue
                nxt = phs[i + 1] if i + 1 < len(phs) else None
                pa = float(ph.get("pause_after_ms", 0.0))
                same_w = bool(nxt is not None and pa < 20.0 and int(nxt.get("word_idx", -1)) == int(ph.get("word_idx", -2)))
                nipa = str(nxt.get("ipa")) if (nxt is not None and pa < 20.0) else None
                ctx = classify_stop_context(
                    ipa, nipa, same_w, pa,
                    is_word_initial=bool(ph.get("is_word_initial", False)),
                )
                if ctx is not None:
                    w = str(ph.get("word", ""))
                    if nxt is not None and ctx.startswith("true_coda_pre_"):
                        w = f"{w}#{nxt.get('word', '')}"
                    bc.add(ipa, ctx, w, spk, nt)
    return {"utterances": kept_utts, "skipped_frozen_texts": skipped_frozen}


def scan_prealigned_sf(bc: BucketCounter, frozen_texts: set[str]) -> dict[str, int]:
    kept_utts = 0
    skipped_frozen = 0
    for pkl_name in ("sf_bilingual_train_tokens.pkl", "sf_bilingual_heldout.pkl"):
        path = EXP_DIR / "crossling_data" / pkl_name
        if not path.is_file():
            continue
        with open(path, "rb") as f:
            d = pickle.load(f)
        for u in d["utterances"]:
            nt = _norm_text(u.get("text", ""))
            if nt in frozen_texts:
                skipped_frozen += 1
                continue
            phs = u.get("phones") or []
            has_en = any(p.get("lang") == "en" for p in phs)
            if not has_en:
                continue
            kept_utts += 1
            spk = "sf_female"
            for i, ph in enumerate(phs):
                if ph.get("lang") != "en":
                    continue
                ipa = str(ph.get("ipa", ""))
                if ipa not in STOP_IPAS:
                    continue
                nxt = phs[i + 1] if i + 1 < len(phs) else None
                pa = float(ph.get("pause_after_ms", 0.0))
                same_w = bool(ph.get("same_word_next", False))
                same_lang_next = bool(nxt is not None and nxt.get("lang") == "en" and pa < 20.0)
                nipa = str(nxt.get("ipa")) if same_lang_next else None
                ctx = classify_stop_context(
                    ipa, nipa, same_w and same_lang_next, 999.0 if not same_lang_next else pa,
                    is_word_initial=bool(ph.get("is_word_initial", False)),
                )
                if ctx is not None:
                    w = str(ph.get("word", ""))
                    if nxt is not None and ctx.startswith("true_coda_pre_"):
                        w = f"{w}#{nxt.get('word', '')}"
                    bc.add(ipa, ctx, w, spk, nt)
    return {"utterances_with_en": kept_utts, "skipped_frozen_texts": skipped_frozen}


def scan_arctic_parquets(bc: BucketCounter, frozen_spks: set[str], frozen_texts: set[str]) -> dict[str, Any]:
    snap_root = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--MikhailT--cmu-arctic" / "snapshots"
    if not snap_root.is_dir():
        return {"found": False}
    snaps = sorted(snap_root.iterdir())
    if not snaps:
        return {"found": False}

    # Build text->phones cache because CMU-ARCTIC speakers share parallel prompts
    plan_cache: dict[str, list[dict[str, Any]]] = {}
    parquets = sorted(snaps[0].rglob("*.parquet"))
    spk_stats: dict[str, Any] = {}
    for pf_path in parquets:
        spk = pf_path.name.split("-")[0].lower()
        if spk in frozen_spks:
            spk_stats[spk] = {"skipped": "frozen_speaker"}
            continue
        tbl = pq.read_table(pf_path, columns=["speaker", "file", "text"])
        texts = tbl.column("text").to_pylist()
        kept = 0
        skipped = 0
        for raw_txt in texts:
            nt = _norm_text(raw_txt)
            if nt in frozen_texts:
                skipped += 1
                continue
            kept += 1
            phs = plan_cache.get(nt)
            if phs is None:
                phs = plan_en_v2(str(raw_txt))["phones"]
                plan_cache[nt] = phs
            n_p = len(phs)
            for i, ph in enumerate(phs):
                ipa = str(ph["ipa"])
                if ipa not in STOP_IPAS:
                    continue
                nxt = phs[i + 1] if i + 1 < n_p else None
                pa = float(ph.get("pause_after_ms", 0.0))
                same_w = bool(nxt is not None and pa < 20.0 and nxt["word_idx"] == ph["word_idx"])
                nipa = str(nxt["ipa"]) if (nxt is not None and pa < 20.0) else None
                ctx = classify_stop_context(
                    ipa, nipa, same_w, pa,
                    is_word_initial=bool(ph.get("is_word_initial", False)),
                )
                if ctx is not None:
                    w = str(ph.get("word", ""))
                    if nxt is not None and ctx.startswith("true_coda_pre_"):
                        w = f"{w}#{nxt.get('word', '')}"
                    bc.add(ipa, ctx, w, f"arctic_{spk}", nt)
        spk_stats[spk] = {"kept_utts": kept, "skipped_frozen_texts": skipped}
    return {"found": True, "unique_arctic_prompts": len(plan_cache), "speakers": spk_stats}


def scan_ljspeech_raw_remaining(frozen_texts: set[str], already_ljspeech_texts: set[str]) -> dict[str, Any]:
    meta = EXP_DIR / "crossling_data" / "ljspeech_raw" / "LJSpeech-1.1" / "metadata.csv"
    if not meta.is_file():
        return {"found": False}
    extra_bc = BucketCounter()
    n_extra = 0
    with open(meta, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="|")
        for row in reader:
            if len(row) < 3:
                continue
            txt = row[2]
            nt = _norm_text(txt)
            if nt in frozen_texts or nt in already_ljspeech_texts:
                continue
            n_extra += 1
            # Quick lexical pre-filter before full plan_en_v2 only if we care about rare codas:
            # plan_en_v2 on 10k lines takes ~4s, let's count full or run cleanly
            phs = plan_en_v2(txt)["phones"]
            n_p = len(phs)
            for i, ph in enumerate(phs):
                ipa = str(ph["ipa"])
                if ipa not in STOP_IPAS:
                    continue
                nxt = phs[i + 1] if i + 1 < n_p else None
                pa = float(ph.get("pause_after_ms", 0.0))
                same_w = bool(nxt is not None and pa < 20.0 and nxt["word_idx"] == ph["word_idx"])
                nipa = str(nxt["ipa"]) if (nxt is not None and pa < 20.0) else None
                ctx = classify_stop_context(
                    ipa, nipa, same_w, pa,
                    is_word_initial=bool(ph.get("is_word_initial", False)),
                )
                if ctx in ("onset_cluster_l_init", "onset_cluster_l_med", "true_coda_pre_l"):
                    w = str(ph.get("word", ""))
                    if nxt is not None and ctx == "true_coda_pre_l":
                        w = f"{w}#{nxt.get('word', '')}"
                    extra_bc.add(ipa, ctx, w, "ljspeech_extra", nt)
    return {"found": True, "extra_utts": n_extra, "l_slices": extra_bc.to_summary()}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frozen_spks, frozen_texts = load_frozen_exclusions()

    bc = BucketCounter()
    s_en10 = scan_prealigned_en10(bc, frozen_texts)
    s_sf = scan_prealigned_sf(bc, frozen_texts)
    s_arc = scan_arctic_parquets(bc, frozen_spks, frozen_texts)

    summary = bc.to_summary()

    # Check matched legal stop+/l/ sufficiency specifically (init and combined onset vs coda_pre_l)
    l_match_report = {}
    for st in STOP_IPAS:
        on_init = summary.get("onset_cluster_l_init", {}).get("by_stop", {}).get(st, {})
        on_med = summary.get("onset_cluster_l_med", {}).get("by_stop", {}).get(st, {})
        cd = summary.get("true_coda_pre_l", {}).get("by_stop", {}).get(st, {})
        l_match_report[st] = {
            "legal_onset_l": st in LEGAL_ONSET_L,
            "onset_l_init": {
                "n_tokens": on_init.get("n_tokens", 0),
                "n_words": on_init.get("n_words", 0),
                "n_speakers": on_init.get("n_speakers", 0),
                "n_unique_texts": on_init.get("n_unique_texts", 0),
            },
            "onset_l_med": {
                "n_tokens": on_med.get("n_tokens", 0),
                "n_words": on_med.get("n_words", 0),
                "n_speakers": on_med.get("n_speakers", 0),
                "n_unique_texts": on_med.get("n_unique_texts", 0),
            },
            "coda_pre_l": {
                "n_tokens": cd.get("n_tokens", 0),
                "n_words": cd.get("n_words", 0),
                "n_speakers": cd.get("n_speakers", 0),
                "n_unique_texts": cd.get("n_unique_texts", 0),
            },
        }

    lj_texts = set()
    for ctx_k in summary.values():
        pass
    # Collect already-scanned ljspeech normalized texts from en10 pkl for clean check
    en10_train = EXP_DIR / "crossling_data" / "en_stage10_train_tokens.pkl"
    if en10_train.is_file():
        with open(en10_train, "rb") as f:
            d1 = pickle.load(f)
        lj_texts = {_norm_text(u.get("text", "")) for u in d1["utterances"]}
    s_lj_extra = scan_ljspeech_raw_remaining(frozen_texts, lj_texts)

    payload = {
        "frozen_speakers_excluded": sorted(frozen_spks),
        "frozen_texts_excluded": len(frozen_texts),
        "sources": {
            "prealigned_ljspeech": s_en10,
            "prealigned_sf_female": s_sf,
            "local_cmu_arctic": s_arc,
        },
        "context_summary": summary,
        "matched_stop_l_audit": l_match_report,
        "ljspeech_raw_unaligned_extra_stop_l": s_lj_extra,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== STEP 3A: REAL-HUMAN ENGLISH STOP CONTEXT INVENTORY ===")
    print(f"Pre-aligned LJSpeech utts={s_en10['utterances']}, SF_en utts={s_sf['utterances_with_en']}, ARCTIC unique prompts={s_arc.get('unique_arctic_prompts', 0)}")
    for ctx in (
        "onset_cluster_l_init",
        "onset_cluster_l_med",
        "true_coda_pre_l",
        "onset_cluster_other_approx_init",
        "onset_cluster_other_approx_med",
        "true_coda_pre_approx",
        "true_coda_normal",
    ):
        c = summary.get(ctx, {})
        print(
            f"\n[{ctx}] tokens={c.get('total_tokens', 0)}, unique_words={c.get('total_unique_words', 0)},"
            f" speakers={c.get('total_speakers', 0)}, unique_texts={c.get('total_unique_texts', 0)}"
        )
        for st, row in (c.get("by_stop") or {}).items():
            print(
                f"  stop /{st}/: tokens={row['n_tokens']}, words={row['n_words']}, spk={row['n_speakers']},"
                f" texts={row['n_unique_texts']}, ex={row['sample_words'][:6]}"
            )
    print("\n--- Extra unaligned ljspeech_raw (excluding prealigned + frozen) ---")
    for ctx in ("onset_cluster_l_init", "onset_cluster_l_med", "true_coda_pre_l"):
        c = (s_lj_extra.get("l_slices") or {}).get(ctx, {})
        print(f"  {ctx}: tokens={c.get('total_tokens', 0)}, words={c.get('total_unique_words', 0)}")
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
