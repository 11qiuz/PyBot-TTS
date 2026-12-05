#!/usr/bin/env python3
"""M9a Stage-2 Multi-Speaker Scaling Corpora Fetcher, Zero-Leakage Filter & `hq_packs/` Builder.

Pure NumPy/SciPy DSP & standard-library tooling (0.0 MB ML weights, `allow_pickle=False`).
Supports:
  - Downloading/validating external 100+ speaker corpora into `D:\\ZaWu\\PyBotTTS\\.cache\\scaling_corpora\\`:
      * `vctk` (EN, ~109 speakers)
      * `aishell3` (ZH, ~218 speakers)
      * `jvs` (JA native male+female, 100 speakers)
      * `zeroth_korean` (KO native male+female train split, hard-excluding 10 test speakers)
  - Hard zero-leakage filtering against locked eval speakers (`ascend_17`, `ascend_2`, `bdl`, `rms`,
    `sparkle`, `JVNV F1/F2/M1/M2`, Zeroth test 10 speakers `104/105/112/118/121/126/132/137/147/149`,
    `ssb0502`, `neuvillette`), heldout `JSUT BASIC5000_4901..5000`, `KSS` last 100 utts, and locked texts.
  - Building `exp_20_pybot_larynx/multilingual/hq_packs/scaled_timbre_field_hq.npz` (`allow_pickle=False`)
    and optional native male JA/KO shard summaries when Stage-2 corpora exist.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import io
import json
import os
from pathlib import Path
import re
import socket
import sys
import tarfile
import time
from typing import Any, Sequence
import urllib.error
import urllib.request
import zipfile
import zlib

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import EXP_DIR, SR  # noqa: E402
from exp_20_pybot_larynx.clone.paired_timbre_model import Enrollment  # noqa: E402
from exp_20_pybot_larynx.clone.profile import _dequantize_cep_int8, extract_clone_profile  # noqa: E402
from exp_20_pybot_larynx.clone.scaled_timbre_field import (  # noqa: E402
    ScaledTimbreConfig,
    ScaledTimbreField,
    ScaledTrainingUtterance,
)

SCALING_CACHE_ROOT = Path(r"D:\ZaWu\PyBotTTS\.cache\scaling_corpora")
DEFAULT_PROXY_URL = "http://127.0.0.1:7892"

MULTILINGUAL_DIR = EXP_DIR / "multilingual"
HQ_PACKS_DIR = MULTILINGUAL_DIR / "hq_packs"
HQ_FIELD_PATH = HQ_PACKS_DIR / "scaled_timbre_field_hq.npz"
HQ_MANIFEST_PATH = HQ_PACKS_DIR / "hq_pack_manifest.json"

XLING_V1_JSON = EXP_DIR / "eval_sets" / "xling_v1.json"
JA_V1_JSON = EXP_DIR / "eval_sets" / "ja_v1.json"
KO_V1_JSON = EXP_DIR / "eval_sets" / "ko_v1.json"
PAIRED_TIMBRE_SPLIT_JSON = EXP_DIR / "samples" / "paired_timbre" / "data" / "split.json"
BDL_RMS_SPLIT_JSON = EXP_DIR / "samples" / "bdl_rms_bilingual" / "split.json"
ZEROTH_TEST_PARQUET_DIR = Path(r"D:\ZaWu\PyBotTTS\.cache\ko_corpora\zeroth_test_parquet")
JSUT_PARQUET_DIR = Path(r"D:\ZaWu\PyBotTTS\.cache\ja_corpora\jsut_parquet")
KSS_PARQUET_DIR = Path(r"D:\ZaWu\PyBotTTS\.cache\ko_corpora\kss_parquet")
ASCEND_PARQUET_DIR = EXP_DIR / "crossling_data" / "ascend" / "parquet"
ARCTIC_HUB_DIR = Path(r"C:\Users\MECHREVO\.cache\huggingface\hub\datasets--MikhailT--cmu-arctic")

ZEROTH_TEST_SPEAKERS: frozenset[str] = frozenset(
    {"104", "105", "112", "118", "121", "126", "132", "137", "147", "149"}
)
BASE_LOCKED_SPEAKERS: frozenset[str] = frozenset(
    {
        "ascend_2",
        "ascend_17",
        "ascend_spk_2",
        "ascend_spk_17",
        "bdl",
        "rms",
        "sparkle",
        "f1",
        "f2",
        "m1",
        "m2",
        "jvnv_f1",
        "jvnv_f2",
        "jvnv_m1",
        "jvnv_m2",
        "ssb0502",
        "neuvillette",
        "zh_male_neuvillette",
        *ZEROTH_TEST_SPEAKERS,
        *(f"zeroth_{s}" for s in ZEROTH_TEST_SPEAKERS),
        *(f"jvnv_{s}" for s in ("f1", "f2", "m1", "m2")),
    }
)
AUDIO_EXTS: frozenset[str] = frozenset({".wav", ".flac", ".ogg"})


@dataclass(frozen=True)
class ScalingCorpusSpec:
    """Metadata and mirror URLs for one Stage-2 multi-speaker scaling corpus."""

    corpus_id: str
    lang: str
    description: str
    urls: tuple[str, ...]
    archive_name: str
    expected_min_speakers: int
    approx_size_gb: float
    proxy_recommended: bool = True
    train_subdirs: tuple[str, ...] = ()
    forbidden_subdirs: tuple[str, ...] = ()


SCALING_CORPUS_SPECS: dict[str, ScalingCorpusSpec] = {
    "vctk": ScalingCorpusSpec(
        corpus_id="vctk",
        lang="en",
        description="CSTR VCTK Corpus (109 English multi-accent speakers)",
        urls=(
            "https://datashare.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip",
            "https://huggingface.co/datasets/CSTR-Edinburgh/vctk/resolve/main/VCTK-Corpus-0.92.zip",
        ),
        archive_name="VCTK-Corpus-0.92.zip",
        expected_min_speakers=95,
        approx_size_gb=10.9,
        proxy_recommended=True,
    ),
    "aishell3": ScalingCorpusSpec(
        corpus_id="aishell3",
        lang="zh",
        description="AISHELL-3 Mandarin multi-speaker corpus (218 speakers)",
        urls=(
            "https://www.openslr.org/resources/93/data_aishell3.tgz",
            "https://openslr.elda.org/resources/93/data_aishell3.tgz",
        ),
        archive_name="data_aishell3.tgz",
        expected_min_speakers=180,
        approx_size_gb=17.3,
        proxy_recommended=True,
        train_subdirs=("train",),
    ),
    "jvs": ScalingCorpusSpec(
        corpus_id="jvs",
        lang="ja",
        description="JVS Japanese multi-speaker corpus (100 speakers jvs001..jvs100)",
        urls=(
            "https://huggingface.co/datasets/japanese-asr/jvs/resolve/main/jvs_ver1.zip",
        ),
        archive_name="jvs_ver1.zip",
        expected_min_speakers=90,
        approx_size_gb=3.5,
        proxy_recommended=True,
    ),
    "zeroth_korean": ScalingCorpusSpec(
        corpus_id="zeroth_korean",
        lang="ko",
        description="Zeroth-Korean train split (excluding all 10 locked test_data_01 speakers)",
        urls=(
            "https://www.openslr.org/resources/40/zeroth_korean.tar.gz",
            "https://openslr.elda.org/resources/40/zeroth_korean.tar.gz",
        ),
        archive_name="zeroth_korean.tar.gz",
        expected_min_speakers=90,
        approx_size_gb=9.2,
        proxy_recommended=True,
        train_subdirs=("train_data_01",),
        forbidden_subdirs=("test_data_01",),
    ),
}

EXTRA_ZHEN_CORPUS_SPECS: dict[str, ScalingCorpusSpec] = {
    "libritts_r": ScalingCorpusSpec(
        corpus_id="libritts_r",
        lang="en",
        description="LibriTTS / LibriTTS-R train-clean-100 (~247 clean American EN speakers)",
        urls=(
            "https://www.openslr.org/resources/141/train_clean_100.tar.gz",
            "https://openslr.elda.org/resources/141/train_clean_100.tar.gz",
        ),
        archive_name="train_clean_100.tar.gz",
        expected_min_speakers=220,
        approx_size_gb=7.5,
        proxy_recommended=True,
        train_subdirs=("LibriTTS_R", "LibriTTS", "train-clean-100", "train_clean_100"),
        forbidden_subdirs=("test-clean", "test-other", "dev-clean", "dev-other"),
    ),
}

ALL_SCALING_CORPUS_SPECS: dict[str, ScalingCorpusSpec] = {
    **SCALING_CORPUS_SPECS,
    **EXTRA_ZHEN_CORPUS_SPECS,
}


@dataclass(frozen=True)
class LockedExclusions:
    """All locked speakers, utterance IDs, and transcripts blocked from `hq_packs/`."""

    speakers: frozenset[str]
    ja_ids: frozenset[str]
    ko_ids: frozenset[str]
    texts_raw: frozenset[str]
    texts_en: frozenset[str]


@dataclass
class AdmittedSpeaker:
    """Zero-leakage validated speaker record ready for `hq_packs/` or shard building."""

    speaker_id: str
    canonical_id: str
    lang: str
    corpus: str
    gender_hint: str
    wav_paths: list[Path] = field(default_factory=list)
    parquet_refs: list[dict[str, Any]] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)


def _norm_any(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip()).casefold()


def _norm_en(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text or "").casefold()))


def _canonical_speaker_key(speaker_id: str, corpus: str = "") -> str:
    raw = str(speaker_id or "").strip().lower()
    if corpus == "ascend" and raw.isdigit():
        return f"ascend_{raw}"
    if corpus == "zeroth_korean" and raw.isdigit():
        return f"zeroth_{raw}"
    if corpus == "libritts_r":
        if raw.startswith("libritts_"):
            return raw
        return f"libritts_{raw}"
    if corpus == "jvs" and re.fullmatch(r"[fm][12]", raw):
        return f"jvnv_{raw}"
    return raw


def load_locked_exclusions() -> LockedExclusions:
    """Load all locked speakers, heldout IDs, and locked texts from frozen eval sets."""
    speakers: set[str] = set(BASE_LOCKED_SPEAKERS)
    ja_ids: set[str] = {f"BASIC5000_{i:04d}" for i in range(4901, 5001)}
    ko_ids: set[str] = set()
    texts_raw: set[str] = set()
    texts_en: set[str] = set()

    def _add_text(t: Any) -> None:
        s = _norm_any(str(t or ""))
        if s:
            texts_raw.add(s)
        se = _norm_en(str(t or ""))
        if se:
            texts_en.add(se)

    def _add_spk(spk: Any) -> None:
        s = str(spk or "").strip().lower()
        if not s:
            return
        speakers.add(s)
        if s.isdigit():
            speakers.add(f"zeroth_{s}")
        if s.startswith("ascend_"):
            num = s.split("_", 1)[1]
            if num.isdigit():
                speakers.add(f"ascend_spk_{num}")
        if s in ("f1", "f2", "m1", "m2"):
            speakers.add(f"jvnv_{s}")

    if XLING_V1_JSON.is_file():
        xd = json.loads(XLING_V1_JSON.read_text(encoding="utf-8"))
        for k in ("fixed_texts_zh", "fixed_texts_en"):
            for t in xd.get(k, []):
                _add_text(t)
        for item in xd.get("sf_seam", {}).get("texts", []):
            _add_text(item.get("text") if isinstance(item, dict) else item)
        for spk, sdoc in xd.get("targets", {}).items():
            _add_spk(spk)
            _add_spk(sdoc.get("speaker_id"))
            for grp in sdoc.values():
                if isinstance(grp, list):
                    for it in grp:
                        if isinstance(it, dict) and "text" in it:
                            _add_text(it["text"])

    if JA_V1_JSON.is_file():
        jd = json.loads(JA_V1_JSON.read_text(encoding="utf-8"))
        ja_ids.update(str(i) for i in jd.get("excluded_train_ids", []))
        for u in jd.get("jsut_heldout", []):
            if u.get("id"):
                ja_ids.add(str(u["id"]))
            _add_text(u.get("text"))
        for t in jd.get("xling_zh_to_ja", {}).get("texts_ja", []):
            _add_text(t)
        for t in jd.get("sf_ja_seam", {}).get("texts_zh_ja", []):
            _add_text(t)
        for k, mdoc in jd.get("multi_ja_targets", {}).items():
            _add_spk(k)
            _add_spk(mdoc.get("speaker_id"))
            for it in mdoc.get("test_sentences", []):
                if isinstance(it, dict):
                    _add_text(it.get("text"))
            for t in mdoc.get("texts_ja", []):
                _add_text(t)

    if KO_V1_JSON.is_file():
        kd = json.loads(KO_V1_JSON.read_text(encoding="utf-8"))
        ko_ids.update(str(i) for i in kd.get("excluded_train_ids", []))
        for u in kd.get("kss_heldout", []):
            if u.get("id"):
                ko_ids.add(str(u["id"]))
            _add_text(u.get("text"))
            _add_text(u.get("expanded_text"))
        for t in kd.get("xling_zh_to_ko", {}).get("texts_ko", []):
            _add_text(t)
        for t in kd.get("sf_ko_seam", {}).get("texts_zh_ko", []):
            _add_text(t)
        for k, mdoc in kd.get("multi_ko_targets", {}).items():
            _add_spk(k)
            _add_spk(mdoc.get("speaker_id"))
            for it in mdoc.get("test_sentences", []):
                if isinstance(it, dict):
                    _add_text(it.get("text"))
            for t in mdoc.get("texts_ko", []):
                _add_text(t)

    if PAIRED_TIMBRE_SPLIT_JSON.is_file():
        pt = json.loads(PAIRED_TIMBRE_SPLIT_JSON.read_text(encoding="utf-8"))
        for t in pt.get("texts", {}).values():
            _add_text(t)

    if BDL_RMS_SPLIT_JSON.is_file():
        br = json.loads(BDL_RMS_SPLIT_JSON.read_text(encoding="utf-8"))
        for k in ("enroll_texts", "test_texts"):
            for t in br.get(k, {}).values():
                _add_text(t)

    if ZEROTH_TEST_PARQUET_DIR.is_dir():
        import pyarrow.parquet as pq

        for pq_p in sorted(ZEROTH_TEST_PARQUET_DIR.glob("*.parquet")):
            tbl = pq.read_table(pq_p, columns=["speaker_id"])
            for spk in set(tbl["speaker_id"].to_pylist()):
                _add_spk(spk)

    return LockedExclusions(
        speakers=frozenset(speakers),
        ja_ids=frozenset(ja_ids),
        ko_ids=frozenset(ko_ids),
        texts_raw=frozenset(texts_raw),
        texts_en=frozenset(texts_en),
    )


def is_locked_speaker(speaker_id: str, excl: LockedExclusions, *, corpus: str = "") -> bool:
    """Return True if `speaker_id` matches any locked speaker identifier or alias."""
    raw = str(speaker_id or "").strip().lower()
    if not raw:
        return True
    canon = _canonical_speaker_key(raw, corpus=corpus)
    if canon in excl.speakers:
        return True
    if corpus == "libritts_r":
        # LibriTTS-R uses numeric speaker IDs (e.g. 104) unrelated to Zeroth-Korean test IDs.
        if not raw.isdigit() and raw in excl.speakers:
            return True
    elif raw in excl.speakers:
        return True
    if corpus == "ascend" and raw in ("2", "17", "spk_2", "spk_17"):
        return True
    if corpus == "zeroth_korean" and raw in ZEROTH_TEST_SPEAKERS:
        return True
    if re.match(r"^ssb0502(?:$|_)", raw):
        return True
    return False


def is_locked_utterance(
    utt_id: str,
    text: str,
    excl: LockedExclusions,
    *,
    lang: str = "",
) -> bool:
    """Return True if utterance ID or transcript overlaps any frozen eval/heldout item."""
    uid = str(utt_id or "").strip()
    if uid and (uid in excl.ja_ids or uid in excl.ko_ids):
        return True
    if lang == "ja" or uid.startswith("BASIC5000_"):
        m = re.search(r"BASIC5000_(\d{4})", uid)
        if m and 4901 <= int(m.group(1)) <= 5000:
            return True
    t_raw = _norm_any(text)
    if t_raw and t_raw in excl.texts_raw:
        return True
    t_en = _norm_en(text)
    if t_en and t_en in excl.texts_en:
        return True
    return False


def assert_zero_leakage_admitted(
    admitted: Sequence[AdmittedSpeaker],
    excl: LockedExclusions,
) -> None:
    """Hard-assert zero speaker, utterance-ID, or transcript overlap with locked sets."""
    for spk in admitted:
        if is_locked_speaker(spk.speaker_id, excl, corpus=spk.corpus) or is_locked_speaker(
            spk.canonical_id, excl, corpus=spk.corpus
        ):
            raise AssertionError(f"Zero-leakage violation: locked speaker {spk.speaker_id!r} ({spk.corpus})")
        if spk.corpus == "zeroth_korean":
            for wp in spk.wav_paths:
                if "test_data_01" in str(wp).lower():
                    raise AssertionError(f"Zero-leakage violation: Zeroth test path {wp}")
        for idx, txt in enumerate(spk.texts):
            uid = spk.wav_paths[idx].stem if idx < len(spk.wav_paths) else ""
            if is_locked_utterance(uid, txt, excl, lang=spk.lang):
                raise AssertionError(f"Zero-leakage violation: locked utterance {uid!r} / {txt!r} in {spk.speaker_id}")


def probe_proxy_port(proxy_url: str = DEFAULT_PROXY_URL, timeout_s: float = 1.5) -> bool:
    """Single non-blocking TCP check for local proxy reachability (`127.0.0.1:7892`)."""
    cleaned = str(proxy_url or "").replace("http://", "").replace("https://", "").split("/", 1)[0]
    if ":" not in cleaned:
        return False
    host, port_s = cleaned.rsplit(":", 1)
    try:
        with socket.create_connection((host, int(port_s)), timeout=float(timeout_s)):
            return True
    except OSError:
        return False


def _build_url_opener(proxy_url: str | None) -> urllib.request.OpenerDirector:
    if proxy_url:
        handler = urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url})
        return urllib.request.build_opener(handler)
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def download_and_extract_corpus(
    corpus_id: str,
    *,
    cache_root: Path = SCALING_CACHE_ROOT,
    proxy_url: str | None = DEFAULT_PROXY_URL,
    timeout_s: float = 12.0,
) -> dict[str, Any]:
    """Download and extract a Stage-2 corpus into `cache_root/<corpus_id>`, failing cleanly if offline."""
    if corpus_id not in ALL_SCALING_CORPUS_SPECS:
        raise KeyError(f"Unknown scaling corpus {corpus_id!r}; expected {sorted(ALL_SCALING_CORPUS_SPECS)}")
    spec = ALL_SCALING_CORPUS_SPECS[corpus_id]
    dest_dir = Path(cache_root) / corpus_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive_path = dest_dir / spec.archive_name

    # Fast check if already extracted
    existing_spk = discover_corpus_dir_speakers(corpus_id, dest_dir, load_locked_exclusions())
    if len(existing_spk) >= spec.expected_min_speakers:
        return {
            "corpus_id": corpus_id,
            "status": "already_ready",
            "dir": str(dest_dir),
            "speakers": len(existing_spk),
        }

    eff_proxy = proxy_url if (proxy_url and probe_proxy_port(proxy_url, timeout_s=1.2)) else None
    if proxy_url and eff_proxy is None:
        return {
            "corpus_id": corpus_id,
            "status": "network_blocked_no_proxy",
            "route": "proxy_unreachable",
            "proxy_url": proxy_url,
            "error": (
                f"Local proxy {proxy_url} is unreachable (likely sandboxed network isolation). "
                "Re-run outside sandbox with proxy enabled."
            ),
        }

    opener = _build_url_opener(eff_proxy)
    last_err = ""
    downloaded = archive_path.is_file() and archive_path.stat().st_size > 1024 * 1024
    if not downloaded:
        tmp_archive = archive_path.with_suffix(archive_path.suffix + ".part")
        for url in spec.urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "PyBotTTS-M9a/1.0"})
                with opener.open(req, timeout=float(timeout_s)) as resp, open(tmp_archive, "wb") as out_f:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out_f.write(chunk)
                os.replace(tmp_archive, archive_path)
                downloaded = True
                break
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = f"{url} -> {type(exc).__name__}: {exc}"
                if tmp_archive.exists():
                    tmp_archive.unlink(missing_ok=True)

    if not downloaded:
        return {
            "corpus_id": corpus_id,
            "status": "download_failed",
            "route": eff_proxy or "direct",
            "error": last_err,
        }

    if archive_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(dest_dir)
    else:
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(dest_dir, filter="data")

    found_spk = discover_corpus_dir_speakers(corpus_id, dest_dir, load_locked_exclusions())
    return {
        "corpus_id": corpus_id,
        "status": "extracted",
        "dir": str(dest_dir),
        "speakers": len(found_spk),
    }


def _load_corpus_transcript_map(corpus_id: str, corpus_dir: Path) -> dict[str, str]:
    """Load optional utterance-id -> transcript mappings for supported corpora."""
    tmap: dict[str, str] = {}
    if corpus_id == "aishell3":
        for cpath in Path(corpus_dir).rglob("content.txt"):
            for line in cpath.read_text(encoding="utf-8", errors="ignore").splitlines():
                line_s = line.strip()
                if not line_s:
                    continue
                parts = line_s.split(None, 1)
                if len(parts) != 2:
                    continue
                uid = Path(parts[0].strip()).stem
                toks = parts[1].strip().split()
                # AISHELL-3 `content.txt` alternates Hanzi and pinyin (`广 guang3 州 zhou1 ...`)
                if len(toks) >= 2 and all(re.search(r"[a-zA-Z]+\d$", t) for t in toks[1::2][:4]):
                    txt = "".join(toks[0::2])
                else:
                    txt = parts[1].strip()
                if uid and txt:
                    tmap[uid] = txt
    return tmap


def _resolve_scaling_utt_text(
    corpus_id: str,
    spk_raw: str,
    wav_path: Path,
    corpus_dir: Path,
    tmap: dict[str, str],
) -> str:
    """Resolve utterance transcript when present next to audio or in corpus index."""
    stem = wav_path.stem
    if stem in tmap:
        return tmap[stem]
    if corpus_id == "libritts_r":
        for suffix in (".normalized.txt", ".original.txt", ".txt"):
            tp = wav_path.with_name(f"{stem}{suffix}")
            if tp.is_file():
                return tp.read_text(encoding="utf-8", errors="ignore").strip()
    elif corpus_id == "vctk":
        base_stem = re.sub(r"_mic\d+$", "", stem)
        cands = [wav_path.with_suffix(".txt")]
        if len(wav_path.parents) > 2:
            cands.append(wav_path.parents[2] / "txt" / spk_raw / f"{base_stem}.txt")
        cands.extend(
            [
                Path(corpus_dir) / "txt" / spk_raw / f"{base_stem}.txt",
                Path(corpus_dir) / "VCTK-Corpus" / "txt" / spk_raw / f"{base_stem}.txt",
                Path(corpus_dir) / "VCTK-Corpus" / "VCTK-Corpus" / "txt" / spk_raw / f"{base_stem}.txt",
                Path(corpus_dir) / "VCTK-Corpus-0.92" / "txt" / spk_raw / f"{base_stem}.txt",
            ]
        )
        for cand in cands:
            if cand.is_file():
                return cand.read_text(encoding="utf-8", errors="ignore").strip()
    return ""


def _find_speaker_subdirs_with_audio(root: Path, *, corpus_id: str = "") -> dict[str, list[Path]]:
    """Group audio files by speaker folder (handles JVS/VCTK/AISHELL-3/LibriTTS-R layouts)."""
    by_spk: dict[str, list[Path]] = {}
    if not root.is_dir():
        return by_spk
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in AUDIO_EXTS:
            continue
        parts = p.relative_to(root).parts
        spk = parts[-2] if len(parts) >= 2 else root.name
        if corpus_id == "libritts_r":
            # Layout: <spk_id>/<chapter_id>/<spk_id>_<chapter>_<utt>.wav
            if len(parts) >= 3 and parts[-3].isdigit():
                spk = parts[-3]
            elif len(parts) >= 2 and parts[0].isdigit():
                spk = parts[0]
            elif "_" in p.stem and p.stem.split("_", 1)[0].isdigit():
                spk = p.stem.split("_", 1)[0]
        else:
            for part in reversed(parts[:-1]):
                if re.fullmatch(r"([FfMm][12]|jvnv_[FfMm][12]|p\d{3}|SSB\d{4}|jvs\d{3}|\d{3})", part):
                    spk = part
                    break
        by_spk.setdefault(spk, []).append(p)
    for lst in by_spk.values():
        lst.sort()
    return by_spk


def discover_corpus_dir_speakers(
    corpus_id: str,
    corpus_dir: Path,
    excl: LockedExclusions,
) -> list[AdmittedSpeaker]:
    """Scan an extracted Stage-2 corpus directory and filter out all locked speakers/splits."""
    raw_dir = Path(corpus_dir)
    if not raw_dir.exists():
        return []
    c_root = raw_dir.resolve()
    if not c_root.is_dir():
        return []
    spec = ALL_SCALING_CORPUS_SPECS[corpus_id]

    search_roots: list[Path] = []
    if spec.train_subdirs:
        for sub in spec.train_subdirs:
            cand = c_root / sub
            if cand.is_dir():
                search_roots.append(cand)
        # Also handle nested wrapper dir (e.g. `aishell3/data_aishell3/train` or `LibriTTS/train-clean-100`)
        if not search_roots:
            for sub in spec.train_subdirs:
                search_roots.extend(p for p in c_root.rglob(sub) if p.is_dir())
        if corpus_id == "libritts_r":
            tc_names = ("train-clean-100", "train_clean_100")
            narrowed = [p for p in search_roots if p.name in tc_names]
            if not narrowed:
                for sr in search_roots:
                    for tc_nm in tc_names:
                        sub_tc = sr / tc_nm
                        if sub_tc.is_dir():
                            narrowed.append(sub_tc)
                        else:
                            narrowed.extend(p for p in sr.rglob(tc_nm) if p.is_dir())
            if narrowed:
                search_roots = list(dict.fromkeys(narrowed))
    else:
        search_roots = [c_root]

    tmap = _load_corpus_transcript_map(corpus_id, c_root)
    admitted: list[AdmittedSpeaker] = []
    seen_spk: set[str] = set()
    for sr_dir in search_roots:
        grouped = _find_speaker_subdirs_with_audio(sr_dir, corpus_id=corpus_id)
        for spk_raw, wavs in sorted(grouped.items()):
            if is_locked_speaker(spk_raw, excl, corpus=corpus_id):
                continue
            safe_wavs: list[Path] = []
            safe_texts: list[str] = []
            for w in wavs:
                if any(fbd.lower() in str(w).lower() for fbd in spec.forbidden_subdirs):
                    continue
                if any(is_locked_speaker(part, excl, corpus=corpus_id) for part in w.relative_to(sr_dir).parts[:-1]):
                    continue
                txt = _resolve_scaling_utt_text(corpus_id, spk_raw, w, c_root, tmap)
                if is_locked_utterance(w.stem, txt, excl, lang=spec.lang):
                    continue
                safe_wavs.append(w)
                safe_texts.append(txt)
            if not safe_wavs:
                continue
            canon = _canonical_speaker_key(spk_raw, corpus=corpus_id)
            if canon in seen_spk:
                continue
            seen_spk.add(canon)
            gender = "unknown"
            admitted.append(
                AdmittedSpeaker(
                    speaker_id=spk_raw,
                    canonical_id=canon,
                    lang=spec.lang,
                    corpus=corpus_id,
                    gender_hint=gender,
                    wav_paths=safe_wavs,
                    texts=safe_texts,
                )
            )
    assert_zero_leakage_admitted(admitted, excl)
    return admitted


def discover_local_nonlocked_speakers(
    excl: LockedExclusions,
    *,
    max_per_speaker: int = 24,
) -> list[AdmittedSpeaker]:
    """Discover already-cached local non-locked speakers (`cmu-arctic`, `ascend`, `aishell3_local`)."""
    import pyarrow.parquet as pq

    admitted: list[AdmittedSpeaker] = []
    seen_canon: set[str] = set()

    # 1. CMU-ARCTIC non-locked speakers (excluding bdl, rms)
    snaps = sorted((ARCTIC_HUB_DIR / "snapshots").glob("*/data")) if ARCTIC_HUB_DIR.is_dir() else []
    if snaps:
        arctic_data = snaps[-1]
        for pq_p in sorted(arctic_data.glob("*.parquet")):
            spk = pq_p.stem.split("-", 1)[0].strip().lower()
            if is_locked_speaker(spk, excl, corpus="cmu_arctic") or spk in seen_canon:
                continue
            tbl = pq.read_table(pq_p, columns=["file", "text"])
            kept_refs: list[dict[str, Any]] = []
            kept_texts: list[str] = []
            for f_val, t_val in zip(tbl["file"].to_pylist(), tbl["text"].to_pylist()):
                uid = Path(str(f_val)).stem
                txt = str(t_val or "").strip()
                if not txt or is_locked_utterance(uid, txt, excl, lang="en"):
                    continue
                kept_refs.append({"parquet": str(pq_p), "col": "file", "key": str(f_val), "uid": uid})
                kept_texts.append(txt)
                if len(kept_refs) >= max_per_speaker:
                    break
            if kept_refs:
                seen_canon.add(spk)
                admitted.append(
                    AdmittedSpeaker(
                        speaker_id=spk,
                        canonical_id=spk,
                        lang="en",
                        corpus="cmu_arctic_local",
                        gender_hint="male" if spk in ("aew", "jmk", "ksp", "ahw", "awb", "aup", "gka", "rxr") else "female",
                        parquet_refs=kept_refs,
                        texts=kept_texts,
                    )
                )

    # 2. ASCEND non-locked bilingual speakers (`spk_2` & `spk_17` strictly excluded)
    if ASCEND_PARQUET_DIR.is_dir():
        asc_rows: dict[int, list[dict[str, Any]]] = {}
        for pq_p in sorted(ASCEND_PARQUET_DIR.glob("*.parquet")):
            tbl = pq.read_table(pq_p, columns=["id", "original_speaker_id", "language", "transcription"])
            for uid, spk_id, lang, txt in zip(
                tbl["id"].to_pylist(),
                tbl["original_speaker_id"].to_pylist(),
                tbl["language"].to_pylist(),
                tbl["transcription"].to_pylist(),
            ):
                sid = int(spk_id)
                if is_locked_speaker(str(sid), excl, corpus="ascend"):
                    continue
                t_clean = str(txt or "").strip()
                l_clean = str(lang or "zh").strip().lower()
                if not t_clean or is_locked_utterance(str(uid), t_clean, excl, lang=l_clean):
                    continue
                bucket = asc_rows.setdefault(sid, [])
                if len(bucket) < max_per_speaker:
                    bucket.append({"parquet": str(pq_p), "col": "id", "key": str(uid), "uid": str(uid), "text": t_clean})
        for sid, refs in sorted(asc_rows.items()):
            canon = f"ascend_{sid}"
            if canon in seen_canon:
                continue
            seen_canon.add(canon)
            admitted.append(
                AdmittedSpeaker(
                    speaker_id=str(sid),
                    canonical_id=canon,
                    lang="zh",
                    corpus="ascend_local",
                    gender_hint="unknown",
                    parquet_refs=refs,
                    texts=[r["text"] for r in refs],
                )
            )

    # 3. Local AISHELL-3 male speakers (`zh_male_broadcast`, `zh_male_ssb0073`, `zh_male_ssb0139`, `SSB0005`)
    bcast_man = EXP_DIR / "crossling_data" / "zh_male_broadcast" / "manifest_broadcast.json"
    if bcast_man.is_file():
        bdoc = json.loads(bcast_man.read_text(encoding="utf-8"))
        held30 = set(str(x) for x in bdoc.get("held30_ids", []))
        by_b_spk: dict[str, list[tuple[Path, str]]] = {}
        for u in bdoc.get("utterances", []):
            uid = str(u.get("id", ""))
            spk = str(u.get("speaker", "")).strip()
            txt = str(u.get("text", "")).strip()
            wp = Path(str(u.get("path", "")))
            if uid in held30 or not wp.is_file() or is_locked_speaker(spk, excl) or is_locked_utterance(uid, txt, excl, lang="zh"):
                continue
            lst = by_b_spk.setdefault(spk, [])
            if len(lst) < max_per_speaker:
                lst.append((wp, txt))
        for spk, pairs in sorted(by_b_spk.items()):
            canon = spk.lower()
            if canon in seen_canon:
                continue
            seen_canon.add(canon)
            admitted.append(
                AdmittedSpeaker(
                    speaker_id=spk,
                    canonical_id=canon,
                    lang="zh",
                    corpus="aishell3_local",
                    gender_hint="male",
                    wav_paths=[p for p, _ in pairs],
                    texts=[t for _, t in pairs],
                )
            )

    for folder, tag in (
        (EXP_DIR / "crossling_data" / "zh_male_ssb0073", "ssb0073"),
        (EXP_DIR / "crossling_data" / "zh_male_ssb0139", "ssb0139"),
    ):
        man_p = folder / f"manifest_{tag}.json"
        if not man_p.is_file():
            continue
        mdoc = json.loads(man_p.read_text(encoding="utf-8"))
        pairs_s: list[tuple[Path, str]] = []
        for u in mdoc.get("utterances", []):
            uid = str(u.get("id", ""))
            txt = str(u.get("text", "")).strip()
            wp = Path(str(u.get("path", "")))
            if not wp.is_file() or is_locked_utterance(uid, txt, excl, lang="zh"):
                continue
            pairs_s.append((wp, txt))
            if len(pairs_s) >= max_per_speaker:
                break
        if pairs_s and tag not in seen_canon and not is_locked_speaker(tag, excl):
            seen_canon.add(tag)
            admitted.append(
                AdmittedSpeaker(
                    speaker_id=tag.upper(),
                    canonical_id=tag,
                    lang="zh",
                    corpus="aishell3_local",
                    gender_hint="male",
                    wav_paths=[p for p, _ in pairs_s],
                    texts=[t for _, t in pairs_s],
                )
            )

    assert_zero_leakage_admitted(admitted, excl)
    return admitted


def check_local_status(
    *,
    cache_root: Path = SCALING_CACHE_ROOT,
    proxy_url: str = DEFAULT_PROXY_URL,
    probe_network: bool = False,
) -> dict[str, Any]:
    """Report availability of Stage-2 scaling corpora, local corpora, and zero-leakage counts."""
    excl = load_locked_exclusions()
    scaling_report: dict[str, Any] = {}
    all_scaling: list[AdmittedSpeaker] = []
    for cid, spec in ALL_SCALING_CORPUS_SPECS.items():
        cdir = Path(cache_root) / cid
        spks = discover_corpus_dir_speakers(cid, cdir, excl)
        all_scaling.extend(spks)
        scaling_report[cid] = {
            "lang": spec.lang,
            "dir": str(cdir),
            "present": len(spks) > 0,
            "admitted_speakers": len(spks),
            "expected_min_speakers": spec.expected_min_speakers,
            "approx_size_gb": spec.approx_size_gb,
        }

    local_spks = discover_local_nonlocked_speakers(excl)
    proxy_reachable = probe_proxy_port(proxy_url, timeout_s=1.2) if probe_network else None
    offline_cmd = (
        f"D:\\Anaconda\\python.exe -B exp_20_pybot_larynx/multilingual/fetch_multispk_scaling_corpora.py "
        f"--fetch --corpora vctk aishell3 jvs zeroth_korean --proxy {proxy_url} --build-hq-pack"
    )
    return {
        "schema": "m9a_scaling_corpora_status",
        "ml_weights_mb": 0.0,
        "allow_pickle": False,
        "locked_exclusions": {
            "n_speakers": len(excl.speakers),
            "n_ja_ids": len(excl.ja_ids),
            "n_ko_ids": len(excl.ko_ids),
            "n_texts_raw": len(excl.texts_raw),
        },
        "proxy_url": proxy_url,
        "proxy_reachable": proxy_reachable,
        "scaling_corpora": scaling_report,
        "local_nonlocked_speakers": len(local_spks),
        "total_admitted_speakers": len(all_scaling) + len(local_spks),
        "hq_field_exists": HQ_FIELD_PATH.is_file(),
        "recommended_outside_sandbox_command": offline_cmd,
    }


def _decode_audio_24k(path: Path | None = None, audio_bytes: bytes | None = None) -> np.ndarray:
    if audio_bytes is not None:
        x, sr = sf.read(io.BytesIO(audio_bytes), dtype="float64")
    elif path is not None:
        x, sr = sf.read(str(path), dtype="float64")
    else:
        raise ValueError("Need path or audio_bytes")
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    if int(sr) != SR:
        frac = Fraction(SR, int(sr)).limit_denominator(100)
        x = resample_poly(x, frac.numerator, frac.denominator)
    pk = float(np.max(np.abs(x))) if x.size else 0.0
    if pk > 0.98:
        x = x * (0.95 / pk)
    return np.asarray(x, dtype=np.float64)


def _load_speaker_waves(spk: AdmittedSpeaker, max_clips: int = 12) -> list[np.ndarray]:
    if spk.wav_paths:
        return [_decode_audio_24k(path=p) for p in spk.wav_paths[:max_clips]]
    if spk.parquet_refs:
        import pyarrow.parquet as pq

        by_pq: dict[str, dict[str, dict[str, Any]]] = {}
        for ref in spk.parquet_refs[:max_clips]:
            by_pq.setdefault(ref["parquet"], {})[ref["key"]] = ref
        waves: list[np.ndarray] = []
        for pq_str, want in by_pq.items():
            col = next(iter(want.values()))["col"]
            tbl = pq.read_table(pq_str, columns=[col, "audio"])
            for k_val, aud in zip(tbl[col].to_pylist(), tbl["audio"].to_pylist()):
                if str(k_val) in want:
                    waves.append(_decode_audio_24k(audio_bytes=aud["bytes"]))
        return waves
    return []


def _donor_training_worker(job: tuple[AdmittedSpeaker, int]) -> tuple[str, np.ndarray, list[ScaledTrainingUtterance]] | None:
    """Build enrollment descriptor pool & aligned training utterances for one non-locked speaker."""
    spk, max_train_utts = job
    from exp_20_pybot_larynx.clone.paired_timbre_carrier import align_reference, make_carrier, mel_shape, p3c_baseline

    waves = _load_speaker_waves(spk, max_clips=max(8, 6 + max_train_utts))
    if len(waves) < 4:
        return None
    enr_waves = waves[: min(6, len(waves) - 2)]
    prof = extract_clone_profile(enr_waves, name=spk.canonical_id, profile_id=spk.canonical_id, orig_sr_hint=SR)
    if prof.voiced_pool is None:
        return None
    pool = prof.voiced_pool
    enr_mel = _dequantize_cep_int8(pool["mel48_mid"], pool["mel48_half"], pool["mel48_q"]).astype(np.float64)

    utts: list[ScaledTrainingUtterance] = []
    train_pairs = list(zip(waves[len(enr_waves) :], spk.texts[len(enr_waves) :]))
    for idx_u, (real_w, raw_txt) in enumerate(train_pairs[:max_train_utts]):
        txt = str(raw_txt or "").strip()
        if not txt:
            continue
        seed = int(zlib.crc32(f"m9:{spk.canonical_id}:{idx_u}".encode("utf-8")) % 1_000_000)
        try:
            carrier = make_carrier(txt, seed=seed, pitch_hz=float(prof.f0_median_hz or 160.0))
            baseline = p3c_baseline(carrier, prof)
            env, valid = align_reference(carrier, real_w)
        except Exception:
            continue
        if int(np.count_nonzero(valid)) < 8:
            continue
        utts.append(
            ScaledTrainingUtterance(
                speaker=spk.canonical_id,
                baseline=mel_shape(baseline).astype(np.float64),
                target=mel_shape(env).astype(np.float64),
                mask=np.asarray(valid, dtype=bool),
                f0_hz=np.asarray(baseline.f0_hz, dtype=np.float64),
            )
        )
    if not utts:
        return None
    return spk.canonical_id, enr_mel, utts


def build_hq_timbre_field_from_training_pairs(
    enrollments: dict[str, Enrollment],
    utterances: Sequence[ScaledTrainingUtterance],
    *,
    out_path: Path = HQ_FIELD_PATH,
    manifest_path: Path | None = HQ_MANIFEST_PATH,
    excl: LockedExclusions | None = None,
    cfg: ScaledTimbreConfig | None = None,
    meta_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit & atomically persist `ScaledTimbreField` (`allow_pickle=False`) into `hq_packs/`."""
    eff_excl = excl or load_locked_exclusions()
    for spk_id in enrollments:
        if is_locked_speaker(spk_id, eff_excl):
            raise AssertionError(f"Zero-leakage violation: locked speaker {spk_id!r} in HQ enrollments")
    for u in utterances:
        if is_locked_speaker(u.speaker, eff_excl):
            raise AssertionError(f"Zero-leakage violation: locked speaker {u.speaker!r} in HQ utterances")

    eff_cfg = cfg or ScaledTimbreConfig(
        n_states=64 if len(enrollments) >= 48 else (32 if len(enrollments) >= 12 else 16),
        ridge=0.28,
        rff_dim=48,
        k_donors=min(8, max(2, len(enrollments) - 1)),
        donor_contrast_weight=0.75,
        gain_lo=0.15,
        gain_mid=0.75,
    )
    field_model = ScaledTimbreField.fit(utterances, enrollments, cfg=eff_cfg)
    out_p = Path(out_path)
    field_model.save_npz(out_p)
    reloaded = ScaledTimbreField.load_npz(out_p)

    sha = hashlib.sha256(out_p.read_bytes()).hexdigest()
    manifest = {
        "schema": "m9a_hq_pack_v1",
        "ml_weights_mb": 0.0,
        "allow_pickle": False,
        "zero_leakage_verified": True,
        "hq_field_path": str(out_p),
        "hq_field_sha256": sha,
        "hq_field_bytes": int(out_p.stat().st_size),
        "n_donors": len(reloaded.donor_ids),
        "n_utterances": len(utterances),
        "n_states": int(reloaded.cfg.n_states),
        "rff_dim": int(reloaded.cfg.rff_dim),
        "donor_ids": list(reloaded.donor_ids),
        **(meta_extra or {}),
    }
    if manifest_path is not None:
        mp = Path(manifest_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        tmp_m = mp.with_suffix(".json.tmp")
        tmp_m.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_m, mp)
    return manifest


def build_hq_pack(
    *,
    cache_root: Path = SCALING_CACHE_ROOT,
    out_path: Path = HQ_FIELD_PATH,
    manifest_path: Path = HQ_MANIFEST_PATH,
    include_local: bool = True,
    max_speakers: int = 160,
    max_train_utts_per_spk: int = 6,
    workers: int = 4,
    build_male_shards: bool = False,
) -> dict[str, Any]:
    """Build Stage-2 `hq_packs/scaled_timbre_field_hq.npz` from all admitted non-locked speakers."""
    t0 = time.perf_counter()
    excl = load_locked_exclusions()

    admitted: list[AdmittedSpeaker] = []
    for cid in ALL_SCALING_CORPUS_SPECS:
        admitted.extend(discover_corpus_dir_speakers(cid, Path(cache_root) / cid, excl))
    if include_local:
        existing_ids = {s.canonical_id for s in admitted}
        for loc in discover_local_nonlocked_speakers(excl):
            if loc.canonical_id not in existing_ids:
                admitted.append(loc)
                existing_ids.add(loc.canonical_id)

    assert_zero_leakage_admitted(admitted, excl)
    trainable = [s for s in admitted if any(str(t).strip() for t in s.texts)][:max_speakers]

    enrollments: dict[str, Enrollment] = {}
    utterances: list[ScaledTrainingUtterance] = []
    jobs = [(s, max_train_utts_per_spk) for s in trainable]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            results = list(ex.map(_donor_training_worker, jobs))
    else:
        results = [_donor_training_worker(j) for j in jobs]

    for res in results:
        if res is None:
            continue
        cid_s, enr_mel, spk_utts = res
        enrollments[cid_s] = enr_mel
        utterances.extend(spk_utts)

    if len(enrollments) < 2 or not utterances:
        raise RuntimeError(
            f"Insufficient trainable non-locked speakers/utterances for HQ pack build: "
            f"donors={len(enrollments)}, utts={len(utterances)}"
        )

    shard_paths: dict[str, str] = {}
    if build_male_shards:
        for cid, lang_tag, shard_name in (
            ("jvs", "ja", "male_ja_jvs_shard.npz"),
            ("zeroth_korean", "ko", "male_ko_zeroth_shard.npz"),
        ):
            c_spks = [s for s in admitted if s.corpus == cid]
            if c_spks:
                shard_p = Path(out_path).parent / shard_name
                shard_p.parent.mkdir(parents=True, exist_ok=True)
                tmp_s = shard_p.with_suffix(".tmp.npz")
                np.savez_compressed(
                    tmp_s,
                    schema=np.array([1], dtype=np.int32),
                    lang=np.array([lang_tag], dtype=str),
                    speaker_ids=np.array([s.canonical_id for s in c_spks], dtype=str),
                    n_speakers=np.array([len(c_spks)], dtype=np.int32),
                )
                os.replace(tmp_s, shard_p)
                shard_paths[lang_tag] = str(shard_p)

    return build_hq_timbre_field_from_training_pairs(
        enrollments,
        utterances,
        out_path=out_path,
        manifest_path=manifest_path,
        excl=excl,
        meta_extra={
            "corpora_counts": {
                c: sum(1 for s in admitted if s.corpus == c)
                for c in sorted({s.corpus for s in admitted})
            },
            "male_shards": shard_paths,
            "build_time_s": round(time.perf_counter() - t0, 2),
        },
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-root", type=Path, default=SCALING_CACHE_ROOT)
    ap.add_argument("--proxy", type=str, default=DEFAULT_PROXY_URL)
    ap.add_argument("--no-proxy", action="store_true")
    ap.add_argument("--check-local", action="store_true", help="Inspect local caches and locked exclusions")
    ap.add_argument("--probe-network", action="store_true", help="Single TCP probe on proxy port")
    ap.add_argument("--dry-run", action="store_true", help="Discover speakers and run zero-leakage assertions only")
    ap.add_argument("--fetch", action="store_true", help="Download & extract specified Stage-2 corpora")
    ap.add_argument(
        "--corpora",
        type=str,
        nargs="+",
        default=["vctk", "aishell3", "jvs", "zeroth_korean"],
        choices=list(ALL_SCALING_CORPUS_SPECS.keys()),
    )
    ap.add_argument("--build-hq-pack", action="store_true", help="Build hq_packs/scaled_timbre_field_hq.npz")
    ap.add_argument("--build-male-shards", action="store_true")
    ap.add_argument("--no-local", action="store_true")
    ap.add_argument("--max-speakers", type=int, default=160)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    proxy_arg = None if args.no_proxy else args.proxy

    if args.check_local or (not args.fetch and not args.dry_run and not args.build_hq_pack):
        status = check_local_status(
            cache_root=args.cache_root,
            proxy_url=args.proxy,
            probe_network=args.probe_network,
        )
        print(json.dumps(status, ensure_ascii=False, indent=2))
        if not (args.fetch or args.dry_run or args.build_hq_pack):
            return

    if args.fetch:
        fetch_results = [
            download_and_extract_corpus(cid, cache_root=args.cache_root, proxy_url=proxy_arg)
            for cid in args.corpora
        ]
        print(json.dumps({"fetch_results": fetch_results}, ensure_ascii=False, indent=2))

    if args.dry_run:
        excl = load_locked_exclusions()
        scaling: list[AdmittedSpeaker] = []
        for cid in args.corpora:
            scaling.extend(discover_corpus_dir_speakers(cid, args.cache_root / cid, excl))
        local_s = [] if args.no_local else discover_local_nonlocked_speakers(excl)
        combined = scaling + local_s
        assert_zero_leakage_admitted(combined, excl)
        by_corpus: dict[str, int] = {}
        by_lang: dict[str, int] = {}
        for s in combined:
            by_corpus[s.corpus] = by_corpus.get(s.corpus, 0) + 1
            by_lang[s.lang] = by_lang.get(s.lang, 0) + 1
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "zero_leakage_verified": True,
                    "admitted_speakers": len(combined),
                    "by_corpus": by_corpus,
                    "by_lang": by_lang,
                },
                ensure_ascii=False,
                indent=2,
            )
        )

    if args.build_hq_pack:
        manifest = build_hq_pack(
            cache_root=args.cache_root,
            include_local=not args.no_local,
            max_speakers=args.max_speakers,
            workers=args.workers,
            build_male_shards=args.build_male_shards,
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
