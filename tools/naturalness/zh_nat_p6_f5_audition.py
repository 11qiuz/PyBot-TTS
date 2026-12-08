"""Standalone audition HTML for raw 335M `F5TTS_v1_Base` teacher clips vs 0.0 MB PyBotTTS distillation."""

from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime, timezone
import html as html_lib
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import SR
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine

from .en_nat_p4_welt_demo import _concat_with_pauses, _synth_paras
from .en_nat_step2_clone_ab import _band_stats_wav
from .m14_probe import equalized_wavs
from .zh_nat_p6_bank import DEFAULT_F5_DIR, DEFAULT_UPLOAD_DIR, OUT_ROOT, _audio_data_uri, _bank_patches, _read_24k_pcm


def _select_matched_f5_pairs(f5_dir: Path, n_pairs: int = 8) -> list[dict[str, Any]]:
    manifest = json.loads((f5_dir / "manifest.json").read_text(encoding="utf-8"))
    by_text_m: dict[str, dict[str, Any]] = {}
    by_text_f: dict[str, dict[str, Any]] = {}
    for rec in manifest["records"]:
        if not rec.get("sanity_ok"):
            continue
        dur = float(rec.get("duration_s") or 0.0)
        if not (2.4 <= dur <= 5.5):
            continue
        if rec["subset"] == "f5_zh_male_500":
            by_text_m[str(rec["text"])] = rec
        elif rec["subset"] == "f5_zh_female_500":
            by_text_f[str(rec["text"])] = rec

    shared = [txt for txt in by_text_m if txt in by_text_f]
    if len(shared) < n_pairs:
        raise RuntimeError(f"Expected >= {n_pairs} matched F5 teacher texts, got {len(shared)}")

    def _priority(txt: str) -> tuple[int, int, str]:
        has_s = int(any(ch in txt for ch in "丝思四三散色算送随"))
        has_sh = int(any(ch in txt for ch in "是十时实声山水身神事世"))
        # Prefer balanced length (14-24 chars) containing s/sh contrasts
        return (-(has_s + has_sh), abs(len(txt) - 17), txt)

    ranked = sorted(shared, key=_priority)[:n_pairs]
    return [
        {
            "text": txt,
            "male_wav": f5_dir / by_text_m[txt]["wav"],
            "female_wav": f5_dir / by_text_f[txt]["wav"],
            "male_id": by_text_m[txt]["id"],
            "female_id": by_text_f[txt]["id"],
        }
        for txt in ranked
    ]


def build_f5_teacher_audition_html(
    *,
    f5_dir: Path = DEFAULT_F5_DIR,
    upload_dir: Path = DEFAULT_UPLOAD_DIR,
    out_root: Path = OUT_ROOT,
    n_pairs: int = 8,
    log=print,
) -> Path:
    """Build standalone HTML comparing real refs, raw 335M F5-TTS clips, and 0.0 MB PyBotTTS."""
    out_root.mkdir(parents=True, exist_ok=True)
    wav_dir = out_root / "f5_audition_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    pairs = _select_matched_f5_pairs(f5_dir, n_pairs=n_pairs)
    texts = [p["text"] for p in pairs]

    fem_ref_w, _ = _read_24k_pcm(upload_dir / "ref_zh_female.wav")
    male_ref_w, _ = _read_24k_pcm(upload_dir / "ref_zh_male.wav")
    fem_f5_clips = [_read_24k_pcm(p["female_wav"])[0] for p in pairs]
    male_f5_clips = [_read_24k_pcm(p["male_wav"])[0] for p in pairs]

    eng = LarynxStudioEngine()
    eng.ensure_ready()

    def _run_bare(bank_name: str, canon_base: str, policy: str) -> np.ndarray:
        pl = {
            "engine_mode": "multilingual_s13",
            "quality_tier": "realtime",
            "base_voice_policy": policy,
            "deep_habit": False,
            "clone_f0": False,
            "clone_rate": False,
        }
        with ExitStack() as stack:
            for cm in _bank_patches(out_root, bank_name, canon_base):
                stack.enter_context(cm)
            return _synth_paras(eng, texts, pl)

    log(f"[F5-Audition] Preparing {len(pairs)} matched sentences across F5 raw + 0.0 MB PyBotTTS...", flush=True)
    raw_waves: dict[str, np.ndarray] = {
        "fem_ref": fem_ref_w,
        "fem_f5_concat": _concat_with_pauses(fem_f5_clips, pause_s=0.45),
        "fem_pybot_0mb": _run_bare("f5_zh_female_500", "sf", "female_sf"),
        "male_ref": male_ref_w,
        "male_f5_concat": _concat_with_pauses(male_f5_clips, pause_s=0.45),
        "male_pybot_0mb": _run_bare("f5_zh_male_500", "male", "male_s16"),
    }
    if (out_root / "studio_zh_male_500").is_dir():
        raw_waves["male_studio_0mb"] = _run_bare("studio_zh_male_500", "male", "male_s16")
    for idx, (clip_f, clip_m) in enumerate(zip(fem_f5_clips, male_f5_clips)):
        raw_waves[f"fem_f5_s{idx}"] = clip_f
        raw_waves[f"male_f5_s{idx}"] = clip_m

    equalized_wavs(wav_dir, raw_waves, target_db=-20.0)
    uris: dict[str, str] = {}
    stats: dict[str, dict[str, Any]] = {}
    for k in raw_waves:
        p = wav_dir / f"{k}.wav"
        arr, _ = sf.read(p, dtype="float64")
        if not check_wav_sanity(arr, SR)["ok"]:
            raise RuntimeError(f"Sanity failed for {p}")
        bs = _band_stats_wav(arr)
        stats[k] = {
            "duration_s": round(len(arr) / float(SR), 2),
            "c1_7_std": bs["c1_7"]["temporal_std_db"],
            "c1_7_flux": bs["c1_7"]["frame_flux_db"],
        }
        uris[k] = _audio_data_uri(p)

    def _card(title: str, sub: str, key: str, badge: str) -> str:
        if key not in uris:
            return ""
        st = stats[key]
        info = f"{sub} | {st['duration_s']}s | c1..7 std/flux={st['c1_7_std']}/{st['c1_7_flux']}"
        return (
            f"<div class='card'><div class='row'><span class='badge'>{html_lib.escape(badge)}</span>"
            f"<b>{html_lib.escape(title)}</b><span class='meta'>{html_lib.escape(info)}</span></div>"
            f"<audio controls preload='metadata' src='{uris[key]}'></audio></div>"
        )

    per_sent_rows = []
    for idx, p in enumerate(pairs):
        per_sent_rows.append(
            "<tr>"
            f"<td>{idx + 1}</td>"
            f"<td>{html_lib.escape(p['text'])}</td>"
            f"<td><audio controls preload='metadata' src='{uris[f'fem_f5_s{idx}']}'></audio></td>"
            f"<td><audio controls preload='metadata' src='{uris[f'male_f5_s{idx}']}'></audio></td>"
            "</tr>"
        )

    texts_html = "".join(f"<li>{html_lib.escape(t)}</li>" for t in texts)
    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>335M F5-TTS 原声教师对比 0.0 MB PyBotTTS 蒸馏效果试听</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f141a; color: #e6edf3; max-width: 1020px; margin: 28px auto; padding: 0 18px; line-height: 1.55; }}
  h1, h2 {{ color: #79c0ff; }}
  .panel {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px; margin-bottom: 18px; }}
  .card {{ background: #0d1117; border: 1px solid #2b313a; border-radius: 8px; padding: 12px; margin: 10px 0; }}
  .row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 8px; }}
  .badge {{ background: #1f6feb; color: #fff; padding: 2px 8px; border-radius: 999px; font-size: 12px; }}
  .meta {{ color: #8b949e; font-size: 13px; }}
  audio {{ width: 100%; height: 36px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #2b313a; padding: 8px; text-align: left; vertical-align: middle; }}
  th {{ color: #79c0ff; }}
</style>
</head>
<body>
<h1>335M F5-TTS（`F5TTS_v1_Base`）原生合成 vs 0.0 MB PyBotTTS 同句试听</h1>
<p class="meta">生成时间：{datetime.now(timezone.utc).isoformat()} | 所有音频已做 -20 dBFS 等响度均衡 | 同文本 {len(pairs)} 句直接对照</p>

<div class="panel">
  <h2>一、女声（BZNSYP 播音参考 · 标准普通话）</h2>
  {_card("F5 参考真人干声（BZNSYP 000003）", "Colab prompt", "fem_ref", "REF")}
  {_card("F5-TTS 原生输出（335M 神经模型直接读 8 句）", "未蒸馏原始 FLAC", "fem_f5_concat", "F5-RAW")}
  {_card("PyBotTTS 蒸馏版（f5_zh_female_500 · 0.0 MB 裸库）", "纯参数声码器", "fem_pybot_0mb", "0MB-F5")}
</div>

<div class="panel">
  <h2>二、男声（SSB0139 参考 vs 无口音纯真声基座）</h2>
  {_card("F5 参考真人干声（SSB01390003）", "带平翘舌口音的原声", "male_ref", "REF")}
  {_card("F5-TTS 原生输出（335M 神经模型直接读 8 句）", "真实度极高，但也忠实复制了口音", "male_f5_concat", "F5-RAW")}
  {_card("PyBotTTS 蒸馏版（f5_zh_male_500 · 0.0 MB 裸库）", "继承了 F5 教师音频的口音", "male_pybot_0mb", "0MB-F5")}
  {_card("PyBotTTS 无口音纯真声版（studio_zh_male_500 · 0.0 MB 裸库）", "本地棚录零口音男声", "male_studio_0mb", "0MB-STUDIO")}
</div>

<div class="panel">
  <h2>三、单句 F5-TTS 原始输出逐句试听（335M 原汁原味）</h2>
  <table>
    <thead><tr><th>#</th><th>文本</th><th>F5 女声原生</th><th>F5 男声原生</th></tr></thead>
    <tbody>{''.join(per_sent_rows)}</tbody>
  </table>
</div>

<div class="panel">
  <h2>四、同句对比文本</h2>
  <ol>{texts_html}</ol>
</div>
</body>
</html>
"""
    out_html = out_root / "f5_teacher_audition.html"
    out_html.write_text(html_text, encoding="utf-8")
    log(f"[F5-Audition] Wrote {out_html} ({out_html.stat().st_size / (1024.0 * 1024.0):.2f} MB)", flush=True)
    return out_html


if __name__ == "__main__":
    build_f5_teacher_audition_html()
