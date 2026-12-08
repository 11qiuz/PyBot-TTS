"""Generate standalone Chinese *《看不见的女朋友》* audition HTML (`welt` + `sparkle`) on production PyBotTTS."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import html as html_lib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine

from .en_nat_p4_welt_demo import (
    LEGACY_ZH_DEMO,
    STORY_PAIRS,
    _build_welt_ref_preview,
    _concat_with_pauses,
    _synth_paras,
)
from .en_nat_step2_clone_ab import _band_stats_wav
from .m14_probe import equalized_wavs
from .m15_lj_data import write_json

SPARKLE_DIR = EXP_DIR / "samples_stage13_multilingual" / "sparkle_demo"
SPARKLE_MANIFEST = SPARKLE_DIR / "sparkle_manifest.json"
LEGACY_SPARKLE_OPTA = EXP_DIR / "samples_stage13_multilingual" / "hsr_clone_demo" / "sparkle_optA_invisible_gf.wav"
OUT_DIR = EXP_DIR / "samples" / "en_nat_p5_female" / "invisible_gf_zh_demo"
OUT_HTML = EXP_DIR / "samples" / "en_nat_p5_female" / "invisible_gf_zh_demo.html"


def _read_24k_mono(path: Path) -> np.ndarray:
    w, sr_in = sf.read(path, dtype="float64")
    if w.ndim > 1:
        w = np.mean(w, axis=1)
    if int(sr_in) != SR:
        g = math.gcd(SR, int(sr_in))
        w = resample_poly(w, SR // g, int(sr_in) // g)
    return np.asarray(w, dtype=np.float64)


def _build_sparkle_ref_preview(out_path: Path, *, max_utts: int = 5) -> float:
    manifest = json.loads(SPARKLE_MANIFEST.read_text(encoding="utf-8"))
    cache: dict[Path, np.ndarray] = {}
    clips: list[np.ndarray] = []
    for row in manifest["utterances"][:max_utts]:
        wp = SPARKLE_DIR / str(row["wav_path"])
        if not wp.is_file():
            continue
        if wp not in cache:
            cache[wp] = _read_24k_mono(wp)
        w = cache[wp]
        s0 = max(0, int(round(float(row["start_s"]) * SR)))
        s1 = min(len(w), int(round(float(row["end_s"]) * SR)))
        if s1 > s0:
            clips.append(w[s0:s1])
    ref_wav = _concat_with_pauses(clips, pause_s=0.30)
    sf.write(str(out_path), ref_wav.astype(np.float32), SR, subtype="PCM_16")
    return round(len(ref_wav) / float(SR), 2)


def _audio_uri(path: Path) -> str:
    return "data:audio/wav;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _record_stats(fp: Path, stats: dict[str, dict[str, Any]], label: str) -> None:
    arr, _ = sf.read(fp, dtype="float64")
    if not check_wav_sanity(arr, SR)["ok"]:
        raise RuntimeError(f"Output WAV failed sanity: {fp}")
    st = _band_stats_wav(arr)
    stats[label] = {
        "duration_s": round(len(arr) / float(SR), 2),
        "q8_24": st["q8_24"],
        "c1_7_std": st["c1_7"]["temporal_std_db"],
        "c1_7_flux": st["c1_7"]["frame_flux_db"],
        "c8_23_std": st["c8_23"]["temporal_std_db"],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eng = LarynxStudioEngine()
    eng.ensure_ready()
    for pid in ("hsr_welt_zh", "hsr_sparkle_zh"):
        if pid not in eng._clone_profiles:
            raise RuntimeError(f"{pid} clone profile not found in LarynxStudioEngine")

    zh_paras = [zh for zh, _ in STORY_PAIRS]
    en_paras = [en for _, en in STORY_PAIRS]
    zh_ex = zh_paras[:6]
    en_ex = en_paras[:6]

    welt_ref_p = OUT_DIR / "welt_ref_preview.wav"
    sparkle_ref_p = OUT_DIR / "sparkle_ref_preview.wav"
    welt_ref_dur = _build_welt_ref_preview(welt_ref_p)
    sparkle_ref_dur = _build_sparkle_ref_preview(sparkle_ref_p)

    char_specs = (
        ("welt", "瓦尔特·杨（Welt, hsr_welt_zh）", "male_s16"),
        ("sparkle", "花火（Sparkle, hsr_sparkle_zh）", "female_sf"),
    )
    stats: dict[str, dict[str, Any]] = {}
    uris: dict[str, str] = {
        "welt_ref": _audio_uri(welt_ref_p),
        "sparkle_ref": _audio_uri(sparkle_ref_p),
    }

    for key, title, base_policy in char_specs:
        pid = f"hsr_{key}_zh"
        s13_pl = {
            "engine_mode": "multilingual_s13",
            "quality_tier": "hq",
            "base_voice_policy": base_policy,
            "deep_habit": False,
            "clone_profile_id": pid,
            "clone_f0": True,
            "clone_rate": False,
        }
        studio_pl = {
            "engine_mode": "studio",
            "clone_profile_id": pid,
            "clone_f0": True,
            "clone_rate": False,
        }
        print(f"[ZH-Demo] Synthesizing {key} (6-para Studio vs S13-HQ + full 24-para ZH)...", flush=True)
        w_st = _synth_paras(eng, zh_ex, studio_pl)
        w_s13_ex = _synth_paras(eng, zh_ex, s13_pl)
        equalized_wavs(OUT_DIR, {f"{key}_ex_studio": w_st, f"{key}_ex_s13": w_s13_ex}, target_db=-20.0)

        w_full = _synth_paras(eng, zh_paras, s13_pl)
        full_p = OUT_DIR / f"{key}_invisible_gf_zh_full.wav"
        sf.write(str(full_p), w_full.astype(np.float32), SR, subtype="PCM_16")

        uris[f"{key}_ex_studio"] = _audio_uri(OUT_DIR / f"{key}_ex_studio.wav")
        uris[f"{key}_ex_s13"] = _audio_uri(OUT_DIR / f"{key}_ex_s13.wav")
        uris[f"{key}_full"] = _audio_uri(full_p)

        _record_stats(OUT_DIR / f"{key}_ex_studio.wav", stats, f"{key} · Old_PyBot_Studio (中文前6段)")
        _record_stats(OUT_DIR / f"{key}_ex_s13.wav", stats, f"{key} · 现役 S13 HQ (中文前6段)")
        _record_stats(full_p, stats, f"{key} · 现役 S13 HQ (中文全文 24 段)")

    print("[ZH-Demo] Synthesizing Sparkle EN excerpt via newly integrated sf_en_p4...", flush=True)
    w_sp_en = _synth_paras(
        eng,
        en_ex,
        {
            "engine_mode": "multilingual_s13",
            "quality_tier": "hq",
            "base_voice_policy": "female_sf",
            "deep_habit": False,
            "clone_profile_id": "hsr_sparkle_zh",
            "clone_f0": True,
            "clone_rate": False,
        },
    )
    sp_en_p = OUT_DIR / "sparkle_en_p4_ex6.wav"
    sf.write(str(sp_en_p), w_sp_en.astype(np.float32), SR, subtype="PCM_16")
    uris["sparkle_en_p4"] = _audio_uri(sp_en_p)
    _record_stats(sp_en_p, stats, "sparkle · 现役 sf_en_p4 (英文前6段)")

    rows_html = "".join(
        f"<tr><td><code>{html_lib.escape(k)}</code></td><td>{v['duration_s']} s</td><td>{v['q8_24']}</td>"
        f"<td>{v['c1_7_std']} / {v['c1_7_flux']}</td><td>{v['c8_23_std']}</td></tr>"
        for k, v in stats.items()
    )
    story_html = "\n".join(
        f"<p><span class='pno'>{i:02d}</span>{html_lib.escape(zh)}</p>"
        for i, zh in enumerate(zh_paras, 1)
    )

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PyBotTTS · 中文版《看不见的女朋友》现役生产引擎试听（瓦尔特 &amp; 花火）</title>
<style>
:root {{ color-scheme:light; --paper:#f6f7f9; --ink:#111827; --muted:#4b5563; --line:#e5e7eb; --accent:#1d4ed8; --card:#ffffff; --refbg:#eff6ff; --goodbg:#ecfdf5; --goodbd:#6ee7b7; --spbg:#fdf2f8; --spbd:#f9a8d4; }}
* {{ box-sizing:border-box }}
body {{ margin:0; color:var(--ink); background:var(--paper); font:15px/1.65 "Source Sans 3","Microsoft YaHei",system-ui,sans-serif }}
main {{ max-width:980px; margin:auto; padding:clamp(18px,4vw,38px) 16px }}
h1 {{ font-size:clamp(1.35rem,3.4vw,1.95rem); margin:0 0 .4rem; color:#1e3a8a }}
h2 {{ font-size:1.12rem; margin:1.2rem 0 .6rem; color:#1e3a8a }}
.sub {{ color:var(--muted); font-size:.92rem; margin:0 }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px; margin:1rem 0; box-shadow:0 2px 10px rgba(0,0,0,.03) }}
.player {{ display:grid; grid-template-columns:19em minmax(0,1fr); align-items:center; gap:10px; padding:8px 12px; border-radius:8px; background:#f9fafb; border:1px solid var(--line) }}
.player.ref {{ background:var(--refbg); border-color:#bfdbfe }}
.player.new {{ background:var(--goodbg); border-color:var(--goodbd) }}
.player.en {{ background:var(--spbg); border-color:var(--spbd) }}
.player span {{ font-weight:700; font-size:.9rem }}
audio {{ width:100%; height:36px }}
table {{ width:100%; border-collapse:collapse; font-size:.86rem }}
th,td {{ padding:.48rem .58rem; border-bottom:1px solid var(--line); text-align:left }}
th {{ background:#eff6ff; color:#1e3a8a }}
.story p {{ margin:.55rem 0; color:#1f2937 }}
.pno {{ display:inline-block; width:2.1em; color:var(--accent); font-weight:700; font-size:.82rem }}
@media (max-width:680px) {{ .player {{ grid-template-columns:1fr }} }}
</style>
</head>
<body>
<main>
<header>
  <h1>PyBotTTS · 中文版《看不见的女朋友》试听（瓦尔特 &amp; 花火）</h1>
  <p class="sub">使用现役生产 <b>0.0 MB 神经网络权重</b>引擎（<code>multilingual_s13 HQ</code>）重新合成本地试听：中文路径保持原 Stage 15/16 不变；英文通道已合入 <code>male_en_p4</code> 与刚刚过关的 <code>sf_en_p4</code>。前 6 段均做 <code>-20 dBFS</code> 等响度对齐。</p>
</header>

<section class="card">
  <h2 style="margin-top:0">一、瓦尔特·杨（<code>hsr_welt_zh</code> · <code>male_s16</code>）中文版</h2>
  <div style="display:grid;gap:8px">
    <label class="player ref"><span>Welt 中文原声参考（{welt_ref_dur} s）</span><audio controls preload="metadata" src="{uris['welt_ref']}"></audio></label>
    <label class="player"><span>Old_PyBot_Studio（中文前 6 段）</span><audio controls preload="metadata" src="{uris['welt_ex_studio']}"></audio></label>
    <label class="player new"><span>现役 S13 Male_S16 HQ（中文前 6 段）</span><audio controls preload="metadata" src="{uris['welt_ex_s13']}"></audio></label>
    <label class="player new"><span>现役 S13 Male_S16 HQ · 中文 24 段全文</span><audio controls preload="metadata" src="{uris['welt_full']}"></audio></label>
  </div>
</section>

<section class="card">
  <h2 style="margin-top:0">二、花火（<code>hsr_sparkle_zh</code> · <code>female_sf</code>）中文版 + 附赠英文 <code>sf_en_p4</code></h2>
  <div style="display:grid;gap:8px">
    <label class="player ref"><span>花火中文原声参考（{sparkle_ref_dur} s）</span><audio controls preload="metadata" src="{uris['sparkle_ref']}"></audio></label>
    <label class="player"><span>Old_PyBot_Studio（中文前 6 段）</span><audio controls preload="metadata" src="{uris['sparkle_ex_studio']}"></audio></label>
    <label class="player new"><span>现役 S13 Female_SF HQ（中文前 6 段）</span><audio controls preload="metadata" src="{uris['sparkle_ex_s13']}"></audio></label>
    <label class="player new"><span>现役 S13 Female_SF HQ · 中文 24 段全文</span><audio controls preload="metadata" src="{uris['sparkle_full']}"></audio></label>
    <label class="player en"><span>附赠：花火英文前 6 段（现役 sf_en_p4）</span><audio controls preload="metadata" src="{uris['sparkle_en_p4']}"></audio></label>
  </div>
</section>

<section class="card">
  <h2 style="margin-top:0">三、音频客观统计</h2>
  <table>
    <thead><tr><th>版本</th><th>时长</th><th>q8_24</th><th>c1..7 std / flux (dB)</th><th>c8..23 std (dB)</th></tr></thead>
    <tbody>{rows_html}</tbody>
  </table>
</section>

<section class="card story">
  <h2 style="margin-top:0">四、中文全文（24 段）</h2>
  {story_html}
</section>
</main>
</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")
    summary = {
        "schema": "invisible-gf-zh-demo-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "html_path": str(OUT_HTML),
        "legacy_demos": {
            "welt": str(LEGACY_ZH_DEMO) if LEGACY_ZH_DEMO.is_file() else None,
            "sparkle": str(LEGACY_SPARKLE_OPTA) if LEGACY_SPARKLE_OPTA.is_file() else None,
        },
        "stats": stats,
    }
    write_json(OUT_DIR / "summary.json", summary)
    print(f"[ZH-Demo-Done] html={OUT_HTML} ({OUT_HTML.stat().st_size / 1e6:.2f} MB) stats={stats}", flush=True)


if __name__ == "__main__":
    main()
