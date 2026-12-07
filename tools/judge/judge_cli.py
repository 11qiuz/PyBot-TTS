"""Offline evaluation judge CLI: ECAPA-TDNN speaker similarity + faster-whisper CER/WER.

Intended to run inside the isolated `pybot-eval` environment only.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import unicodedata
from typing import Any

CACHE_ROOT = Path(r"D:\ZaWu\PyBotTTS\.cache")
os.environ.setdefault("HF_HOME", str(CACHE_ROOT / "hf"))
os.environ.setdefault("TORCH_HOME", str(CACHE_ROOT / "torch"))

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch

TARGET_SR = 16000
ECAPA_SAVEDIR = CACHE_ROOT / "speechbrain" / "ecapa"
WHISPER_DIR = CACHE_ROOT / "whisper"

_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_SPACE_RE = re.compile(r"\s+", flags=re.UNICODE)

# Deterministic Traditional -> Simplified character table for dual-reporting CER without
# changing the locked raw `asr_error` baseline.
TRAD_TO_SIMP_MAP: dict[int, str] = str.maketrans({
    "為": "为", "與": "与", "個": "个", "裡": "里", "這": "这", "對": "对", "說": "说",
    "請": "请", "寫": "写", "語": "语", "腳": "脚", "號": "号", "謝": "谢", "改": "改",
    "週": "周", "樓": "楼", "開": "开", "還": "还", "錯": "错", "發": "发", "郵": "邮",
    "點": "点", "決": "决", "腦": "脑", "剛": "刚", "突": "突", "現": "现", "誤": "误",
    "級": "级", "優": "优", "質": "质", "買": "买", "兩": "两", "麵": "面", "關": "关",
    "啟": "启", "講": "讲", "聲": "声", "學": "学", "徵": "征", "來": "来", "機": "机",
    "聽": "听", "應": "应", "鬆": "松", "網": "网", "絡": "络", "環": "环", "穩": "稳",
    "運": "运", "試": "试", "數": "数", "調": "调", "紹": "绍", "頻": "频", "茲": "兹",
    "據": "据", "統": "统", "動": "动", "執": "执", "務": "务", "準": "准", "備": "备",
    "頁": "页", "燈": "灯", "確": "确", "認": "认", "過": "过", "會": "会", "議": "议",
    "討": "讨", "論": "论", "設": "设", "計": "计", "鐘": "钟", "測": "测", "結": "结",
    "導": "导", "後": "后", "續": "续", "團": "团", "隊": "队", "載": "载", "進": "进",
    "錄": "录", "話": "话", "乾": "干", "淨": "净", "實": "实", "參": "参", "達": "达",
    "預": "预", "體": "体", "驗": "验", "畫": "画", "當": "当", "彎": "弯", "劃": "划",
    "碼": "码", "線": "线", "電": "电", "萬": "万", "億": "亿", "廣": "广", "東": "东",
    "嗎": "吗", "麼": "么", "們": "们", "沒": "没", "別": "别", "給": "给", "時": "时",
    "間": "间", "問": "问", "題": "题", "業": "业", "專": "专", "課": "课", "歡": "欢",
    "經": "经", "覺": "觉", "氣": "气", "風": "风", "雲": "云", "書": "书", "長": "长",
    "門": "门", "問": "问", "華": "华", "國": "国", "愛": "爱", "車": "车", "飛": "飞",
    "見": "见", "視": "视", "頭": "头", "讓": "让", "從": "从", "處": "处", "種": "种",
    "條": "条", "邊": "边", "總": "总", "樣": "样", "雖": "虽", "難": "难", "離": "离",
    "點": "点", "雙": "双", "單": "单", "讀": "读", "譯": "译", "變": "变", "響": "响",
})


def to_simplified_zh(text: str) -> str:
    """Normalize common Traditional Chinese characters into Simplified equivalents."""
    return str(text or "").translate(TRAD_TO_SIMP_MAP)


def load_audio_16k_mono(path: Path | str) -> np.ndarray:
    """Load audio as float32 mono at 16 kHz."""
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1)
    if int(sr) != TARGET_SR and len(arr) > 0:
        g = math.gcd(int(sr), TARGET_SR)
        arr = resample_poly(arr.astype(np.float64), TARGET_SR // g, int(sr) // g).astype(np.float32)
    return arr


def _edit_distance(seq_a: list[str], seq_b: list[str]) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def normalize_for_cer(text: str) -> list[str]:
    s = unicodedata.normalize("NFKC", str(text or "")).lower()
    s = _PUNCT_RE.sub("", s)
    s = _SPACE_RE.sub("", s)
    return list(s)


def normalize_for_wer(text: str) -> list[str]:
    s = unicodedata.normalize("NFKC", str(text or "")).lower()
    s = _PUNCT_RE.sub(" ", s)
    s = _SPACE_RE.sub(" ", s).strip()
    return s.split(" ") if s else []


def compute_asr_error(ref_text: str, hyp_text: str, lang: str) -> tuple[str, float]:
    """Return `(metric_name, error_rate)` (`CER` for zh/ja/ko/mixed, `WER` for en)."""
    if lang in ("zh", "ja", "ko", "mixed"):
        ref_seq = normalize_for_cer(ref_text)
        hyp_seq = normalize_for_cer(hyp_text)
        metric = "CER"
    else:
        ref_seq = normalize_for_wer(ref_text)
        hyp_seq = normalize_for_wer(hyp_text)
        metric = "WER"
    if not ref_seq:
        return metric, 0.0 if not hyp_seq else 1.0
    return metric, float(_edit_distance(ref_seq, hyp_seq) / float(len(ref_seq)))


def compute_asr_error_simp(ref_text: str, hyp_text: str, lang: str) -> tuple[str, float]:
    """Same as ``compute_asr_error`` with Trad->Simp normalization for ``zh`` and ``mixed``."""
    if lang in ("zh", "mixed"):
        return compute_asr_error(to_simplified_zh(ref_text), to_simplified_zh(hyp_text), lang)
    return compute_asr_error(ref_text, hyp_text, lang)


def _bootstrap_ci(values: list[float], *, n_boot: int = 2000, seed: int = 2026) -> tuple[float, float] | None:
    arr = np.asarray([v for v in values if math.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return None
    if len(arr) == 1:
        val = float(arr[0])
        return (val, val)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


def _l2_norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-12 else v


class JudgeModels:
    def __init__(self, *, load_asr: bool = True) -> None:
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        self.ecapa = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(ECAPA_SAVEDIR),
            local_strategy=LocalStrategy.COPY,
            run_opts={"device": "cpu"},
        )
        self.ecapa.eval()
        self.whisper = None
        if load_asr:
            from faster_whisper import WhisperModel

            self.whisper = WhisperModel(
                "large-v3-turbo",
                device="cpu",
                compute_type="int8",
                cpu_threads=4,
                num_workers=6,
                download_root=str(WHISPER_DIR),
            )

    def embed(self, wav_16k: np.ndarray) -> np.ndarray:
        if len(wav_16k) < 400:
            wav_16k = np.pad(wav_16k, (0, 400 - len(wav_16k)))
        sig = torch.from_numpy(wav_16k).unsqueeze(0)
        with torch.no_grad():
            emb = self.ecapa.encode_batch(sig).squeeze().cpu().numpy().astype(np.float64)
        return _l2_norm(emb)

    def transcribe(self, wav_16k: np.ndarray, lang: str) -> str:
        if self.whisper is None:
            return ""
        kw: dict[str, Any] = {"beam_size": 5, "vad_filter": False}
        if lang in ("zh", "en", "ja", "ko"):
            kw["language"] = lang
        if lang == "zh":
            kw["initial_prompt"] = "以下是普通话的句子。"
        segments, _ = self.whisper.transcribe(wav_16k, **kw)
        return "".join(seg.text for seg in segments).strip()


def run_judge(manifest_path: Path, out_path: Path, *, no_asr: bool = False) -> dict[str, Any]:
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent
    items: list[dict[str, Any]] = list(doc.get("items") or [])
    references_raw: dict[str, list[str]] = dict(doc.get("references") or {})

    def resolve_path(p: str) -> Path:
        cand = Path(p)
        if cand.is_absolute():
            return cand.resolve()
        if cand.exists():
            return cand.resolve()
        return (base_dir / cand).resolve()

    models = JudgeModels(load_asr=not no_asr)
    wav_cache: dict[Path, np.ndarray] = {}
    emb_cache: dict[Path, np.ndarray] = {}
    asr_cache: dict[tuple[Path, str], str] = {}

    def get_wav(path: Path) -> np.ndarray:
        if path not in wav_cache:
            wav_cache[path] = load_audio_16k_mono(path)
        return wav_cache[path]

    def get_emb(path: Path) -> np.ndarray:
        if path not in emb_cache:
            emb_cache[path] = models.embed(get_wav(path))
        return emb_cache[path]

    ref_paths_by_spk: dict[str, list[Path]] = {}
    for spk, plist in references_raw.items():
        ref_paths_by_spk[spk] = [resolve_path(p) for p in plist]
        for rp in ref_paths_by_spk[spk]:
            get_emb(rp)

    if not no_asr:
        asr_jobs: list[tuple[Path, str]] = []
        seen_jobs: set[tuple[Path, str]] = set()
        for item in items:
            ref_text = str(item.get("text", ""))
            if not ref_text.strip():
                continue
            wav_p = resolve_path(item["wav"])
            lang = str(item.get("lang", "en"))
            ckey = (wav_p, lang)
            if ckey not in seen_jobs:
                seen_jobs.add(ckey)
                asr_jobs.append(ckey)
        for wav_p, _ in asr_jobs:
            get_wav(wav_p)

        def _run_asr(job: tuple[Path, str]) -> tuple[tuple[Path, str], str]:
            wp, lg = job
            return job, models.transcribe(wav_cache[wp], lg)

        with ThreadPoolExecutor(max_workers=6) as pool:
            for ckey, txt in pool.map(_run_asr, asr_jobs):
                asr_cache[ckey] = txt

    scored_items: list[dict[str, Any]] = []
    for item in items:
        wav_p = resolve_path(item["wav"])
        item_emb = get_emb(wav_p)

        spk = str(item.get("speaker", ""))
        refs = [rp for rp in ref_paths_by_spk.get(spk, []) if rp != wav_p]
        if refs:
            centroid = _l2_norm(np.mean(np.stack([emb_cache[rp] for rp in refs], axis=0), axis=0))
            spk_sim = float(np.dot(item_emb, centroid))
        else:
            spk_sim = float("nan")

        lang = str(item.get("lang", "en"))
        ref_text = str(item.get("text", ""))
        if no_asr or not ref_text.strip():
            asr_text = ""
            asr_metric = "CER" if lang in ("zh", "ja", "ko", "mixed") else "WER"
            asr_err = float("nan")
            asr_err_simp = float("nan")
        else:
            asr_text = asr_cache[(wav_p, lang)]
            asr_metric, asr_err = compute_asr_error(ref_text, asr_text, lang)
            _, asr_err_simp = compute_asr_error_simp(ref_text, asr_text, lang)

        out_row = dict(item)
        out_row["spk_sim"] = None if not math.isfinite(spk_sim) else round(spk_sim, 6)
        out_row["asr_text"] = asr_text
        out_row["asr_metric"] = asr_metric
        out_row["asr_error"] = None if not math.isfinite(asr_err) else round(asr_err, 6)
        out_row["asr_error_simp"] = None if not math.isfinite(asr_err_simp) else round(asr_err_simp, 6)
        scored_items.append(out_row)

    # Group summaries per (pipeline, speaker, lang, kind)
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in scored_items:
        key = (
            str(row.get("pipeline", "")),
            str(row.get("speaker", "")),
            str(row.get("lang", "")),
            str(row.get("kind", "")),
        )
        grouped[key].append(row)

    aggregates: list[dict[str, Any]] = []
    # Also index by (speaker, lang, kind) and (speaker, lang, pipeline) for gap_closure
    by_spk_lang_kind: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    by_spk_lang_pipe: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in scored_items:
        by_spk_lang_kind[(str(row.get("speaker", "")), str(row.get("lang", "")), str(row.get("kind", "")))].append(row)
        by_spk_lang_pipe[(str(row.get("speaker", "")), str(row.get("lang", "")), str(row.get("pipeline", "")))].append(row)

    base_map: dict[str, str] = dict(doc.get("base_pipeline_map") or {})

    for (pipe, spk, lang, kind), rows in sorted(grouped.items()):
        sims = [float(r["spk_sim"]) for r in rows if r["spk_sim"] is not None]
        errs = [float(r["asr_error"]) for r in rows if r["asr_error"] is not None]
        errs_simp = [float(r["asr_error_simp"]) for r in rows if r.get("asr_error_simp") is not None]
        sim_ci = _bootstrap_ci(sims)
        err_ci = _bootstrap_ci(errs)

        # Gap closure: find c0 (same speaker+lang, kind=='c0') and base pipeline.
        c0_rows = by_spk_lang_kind.get((spk, lang, "c0"), [])
        base_pipe = base_map.get(pipe)
        if not base_pipe:
            base_pipe = "s13_native" if pipe.startswith("s13") else ("webui_base" if pipe.startswith("webui") else "base")
        base_rows = by_spk_lang_pipe.get((spk, lang, base_pipe), [])
        if not base_rows:
            base_rows = by_spk_lang_kind.get((spk, lang, "base"), [])

        gap_closure = None
        gap_ci = None
        if kind == "synth" and sims and c0_rows and base_rows:
            sim_c0 = float(np.mean([float(r["spk_sim"]) for r in c0_rows if r["spk_sim"] is not None])) if any(r["spk_sim"] is not None for r in c0_rows) else float("nan")
            sim_base = float(np.mean([float(r["spk_sim"]) for r in base_rows if r["spk_sim"] is not None])) if any(r["spk_sim"] is not None for r in base_rows) else float("nan")
            denom = sim_c0 - sim_base
            if math.isfinite(denom) and abs(denom) > 1e-6:
                gap_closure = float((float(np.mean(sims)) - sim_base) / denom)
                # Bootstrap gap_closure pairing by text when possible
                base_by_text = {str(r.get("text", "")): float(r["spk_sim"]) for r in base_rows if r["spk_sim"] is not None}
                paired_gc = []
                for r in rows:
                    t = str(r.get("text", ""))
                    if r["spk_sim"] is not None and t in base_by_text:
                        paired_gc.append((float(r["spk_sim"]) - base_by_text[t]) / denom)
                if paired_gc:
                    gap_ci = _bootstrap_ci(paired_gc)

        aggregates.append(
            {
                "pipeline": pipe,
                "speaker": spk,
                "lang": lang,
                "kind": kind,
                "n": len(rows),
                "spk_sim_mean": round(float(np.mean(sims)), 6) if sims else None,
                "spk_sim_median": round(float(np.median(sims)), 6) if sims else None,
                "spk_sim_ci95": [round(x, 6) for x in sim_ci] if sim_ci else None,
                "asr_metric": rows[0]["asr_metric"] if rows else None,
                "asr_error_mean": round(float(np.mean(errs)), 6) if errs else None,
                "asr_error_simp_mean": round(float(np.mean(errs_simp)), 6) if errs_simp else None,
                "asr_error_ci95": [round(x, 6) for x in err_ci] if err_ci else None,
                "gap_closure": round(gap_closure, 6) if gap_closure is not None else None,
                "gap_closure_ci95": [round(x, 6) for x in gap_ci] if gap_ci else None,
            }
        )

    result = {
        "schema": 1,
        "manifest": str(manifest_path),
        "models": {
            "ecapa": "speechbrain/spkrec-ecapa-voxceleb",
            "asr": None if no_asr else "faster-whisper/large-v3-turbo-int8",
        },
        "aggregates": aggregates,
        "items": scored_items,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline PyBot-TTS evaluation judge")
    parser.add_argument("--manifest", type=Path, required=True, help="Input manifest JSON")
    parser.add_argument("--out", type=Path, required=True, help="Output judge JSON")
    parser.add_argument("--no-asr", action="store_true", help="Skip Whisper ASR transcription")
    args = parser.parse_args(argv)
    res = run_judge(args.manifest, args.out, no_asr=bool(args.no_asr))
    print(f"[judge_cli] Scored {len(res['items'])} items across {len(res['aggregates'])} groups -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
