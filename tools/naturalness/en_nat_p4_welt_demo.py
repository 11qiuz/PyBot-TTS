"""Generate Welt (`hsr_welt_zh`) English *The Invisible Girlfriend* audition HTML with 3-arm A/B/C comparison."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import html as html_lib
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.multilingual import renderer as _mr
from exp_v5_eval.metrics import check_wav_sanity
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm
from pybot_webui.engine import LarynxStudioEngine

from .en_nat_step1 import STUDIO_SEED
from .en_nat_step2_clone_ab import _band_stats_wav
from .m14_probe import equalized_wavs
from .m15_lj_data import write_json

OUT_DIR = EXP_DIR / "samples" / "en_nat_p4" / "welt_demo"
OUT_HTML = EXP_DIR / "samples" / "en_nat_p4" / "welt_invisible_gf_en.html"
WELT_MANIFEST = EXP_DIR / "crossling_data" / "zh_welt_studio" / "manifest_welt_studio.json"
LEGACY_ZH_DEMO = EXP_DIR / "samples_stage13_multilingual" / "hsr_clone_demo" / "welt_v8_invisible_gf.wav"

STORY_PAIRS: tuple[tuple[str, str], ...] = (
    ("有一年圣诞节，室友和女朋友约会去了，我一个人在房间里。", "One Christmas, my roommate went out on a date with his girlfriend, leaving me alone in our apartment."),
    ("我把浴室的灯打开，把热水打开，浴室里就雾气腾腾透出光亮，像一个神迹显现。", "I turned on the bathroom light and ran the hot shower until warm mist and light drifted out, like a small miracle."),
    ("我在隔着一个客厅的房间里上网，发帖子，发微博，假装自己正在等一个女人洗完澡，出来陪我做爱，但其实水是我开的，浴室里没人。", "Across the living room in my bedroom, I browsed online and posted updates, pretending I was waiting for a woman to finish her shower and come out to me, even though I had turned on the water myself and the bathroom was empty."),
    ("我的室友回来了，带着一个女孩，他很吃惊的看着浴室。", "Then my roommate came back with a girl, and he stared in surprise toward the steamed-up bathroom."),
    ("你带了人回来吗？", "Did you bring someone home?"),
    ("我应该诚实，但真相太可悲了，我说是的，我带了人回来。", "I should have told the truth, but the truth felt too pathetic, so I said yes, I did."),
    ("他拍拍我，说好小子，真看不出来呀，那就不打扰你了。神色隐秘的一笑，和他的女友回房去了。", "He patted my shoulder, chuckled knowingly, said I had kept it quiet, and went back into his room with his girlfriend so he wouldn't bother us."),
    ("有些时候他们老见不到我的女朋友，就很奇怪，为什么见不到你的女朋友呢？", "Later on, since they never actually saw my girlfriend, they began to wonder why she was never around."),
    ("而且有些心直口快的女孩说，你都从不给你的女朋友买东西，还说，不吵架，就是快散了。", "Some outspoken girls even teased that I never bought her gifts, warning that couples who never argue are close to breaking up."),
    ("所以我被她们拉着买了一些女人的小玩意，有些东西真的不错。", "So they dragged me along to buy little women's trinkets, and honestly, a few of those things were pretty nice."),
    ("我想，在我送给她的时候，她会很高兴吧。", "I caught myself thinking she would probably be happy when I gave them to her."),
    ("后来他们还是没有见过我的女朋友，一直都没有，我怎么办？", "Still, time passed and none of them had ever seen her, not once. What was I supposed to do?"),
    ("告诉他们浴室里没有人，水是我开的？", "Tell them nobody had been in that bathroom, and I had only left the hot water running?"),
    ("我说不出口，没有办法，我买了一些卫生巾，不常见的型号，还有唇膏，一些粉底。", "I couldn't bring myself to say it. With no other way out, I bought sanitary pads in an uncommon size, along with lipstick and a bottle of foundation."),
    ("有人走进我的房间，说这些东西是谁的？", "When someone walked into my room and asked whose things these were,"),
    ("是我女朋友的，因为她有时候在我这里过夜，所以我为她准备了一些常用品，比如卫生巾，都是她特别用的那种。", "I told them they belonged to my girlfriend, because she stays over sometimes, so I kept her essentials around, even the exact brand of pads she prefers."),
    ("女人听完泪眼婆娑，揪她男友的袖子，你看看人家。", "The girl teared up on the spot, tugged at her boyfriend's sleeve, and told him to look at how thoughtful I was."),
    ("连男人都露出了不好意思的神色。", "Even the guys looked a little embarrassed."),
    ("谁会不信我呢？", "Who wouldn't believe me after that?"),
    ("谁会不信我有个女友呢？", "Who could doubt that I had a girlfriend?"),
    ("只是她性格怪癖，不爱见人而已。", "She was just eccentric and hated meeting people, that's all."),
    ("我隔三差五给卫生巾滴上可乐，扔进厕所的垃圾桶里，我上班前在粉底上揩一下，抹在脸上。", "Every few days I dropped a little cola on a pad and tossed it in the bathroom bin, and before work I dabbed my finger into the foundation so it wore down."),
    ("要是有一部相机留下每天我卧室内的照片，那些东西都在一天天减少，看起来就好像有个隐形女友一样。", "If a camera had photographed my bedroom every single day, those things steadily disappearing would look just as though an invisible girlfriend lived there."),
    ("人人都相信我有个女朋友。没人会发觉浴室里其实没有人，水是我开的。", "Everyone believed I had a girlfriend. Nobody would ever suspect there was nobody in the bathroom, and that I had simply turned on the water myself."),
)


def _concat_with_pauses(waves: list[np.ndarray], pause_s: float = 0.42) -> np.ndarray:
    gap = np.zeros(int(round(pause_s * SR)), dtype=np.float64)
    parts: list[np.ndarray] = []
    for i, w in enumerate(waves):
        if i > 0:
            parts.append(gap)
        parts.append(np.asarray(w, dtype=np.float64))
    out = np.concatenate(parts) if parts else np.zeros(SR, dtype=np.float64)
    return _rms_norm(out, target_dbfs=-20.0)


def _build_welt_ref_preview(out_path: Path) -> float:
    wman = json.loads(WELT_MANIFEST.read_text(encoding="utf-8"))
    clips: list[np.ndarray] = []
    for row in wman["enroll"][:4]:
        p = Path(row["path"])
        if p.is_file():
            w, sr_in = sf.read(p, dtype="float64")
            if w.ndim > 1:
                w = np.mean(w, axis=1)
            if int(sr_in) != SR:
                from scipy.signal import resample_poly
                import math
                g = math.gcd(SR, int(sr_in))
                w = resample_poly(w, SR // g, int(sr_in) // g)
            clips.append(w)
    ref_wav = _concat_with_pauses(clips, pause_s=0.35)
    sf.write(str(out_path), ref_wav.astype(np.float32), SR, subtype="PCM_16")
    return round(len(ref_wav) / float(SR), 2)


def _synth_paras(eng: LarynxStudioEngine, paras: list[str], payload_base: dict[str, Any]) -> np.ndarray:
    waves: list[np.ndarray] = []
    for i, txt in enumerate(paras):
        rec = eng.synthesize_segment(txt, {**payload_base, "seed": STUDIO_SEED + i})
        if not check_wav_sanity(rec.samples, SR)["ok"]:
            raise RuntimeError(f"Sanity check failed at paragraph {i + 1}")
        waves.append(rec.samples)
    return _concat_with_pauses(waves, pause_s=0.45)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eng = LarynxStudioEngine()
    eng.ensure_ready()
    if "hsr_welt_zh" not in eng._clone_profiles:
        raise RuntimeError("hsr_welt_zh clone profile not found in LarynxStudioEngine")

    ref_p = OUT_DIR / "welt_ref_preview.wav"
    ref_dur = _build_welt_ref_preview(ref_p)

    en_paras = [en for _, en in STORY_PAIRS]
    ex_paras = en_paras[:6]
    base_s13 = {
        "engine_mode": "multilingual_s13",
        "quality_tier": "hq",
        "base_voice_policy": "male_s16",
        "deep_habit": False,
        "clone_profile_id": "hsr_welt_zh",
        "clone_f0": True,
        "clone_rate": False,
    }
    studio_pl = {
        "engine_mode": "studio",
        "clone_profile_id": "hsr_welt_zh",
        "clone_f0": True,
        "clone_rate": False,
    }

    print("[Welt-EN-Demo] Synthesizing 6-paragraph A/B/C excerpt...", flush=True)
    w_studio = _synth_paras(eng, ex_paras, studio_pl)
    with patch.object(_mr, "MALE_EN_P4_KB_PATH", Path("__disabled_male_en_p4__")):
        w_s16 = _synth_paras(eng, ex_paras, base_s13)
    w_p4_ex = _synth_paras(eng, ex_paras, base_s13)

    equalized_wavs(
        OUT_DIR,
        {"ex_old_studio": w_studio, "ex_stage16_male": w_s16, "ex_new_male_en_p4": w_p4_ex},
        target_db=-20.0,
    )

    print("[Welt-EN-Demo] Synthesizing full 24-paragraph story via production male_en_p4...", flush=True)
    w_full = _synth_paras(eng, en_paras, base_s13)
    full_p = OUT_DIR / "welt_invisible_gf_en_full.wav"
    sf.write(str(full_p), w_full.astype(np.float32), SR, subtype="PCM_16")

    stats = {}
    for arm, fp in (
        ("Old_PyBot_Studio (前6段)", OUT_DIR / "ex_old_studio.wav"),
        ("Stage16_Male_HQ 旧底库 (前6段)", OUT_DIR / "ex_stage16_male.wav"),
        ("New_Male_EN_P4 现役生产 (前6段)", OUT_DIR / "ex_new_male_en_p4.wav"),
        ("New_Male_EN_P4 全文 24 段", full_p),
    ):
        arr, _ = sf.read(fp, dtype="float64")
        if not check_wav_sanity(arr, SR)["ok"]:
            raise RuntimeError(f"Output WAV failed sanity: {fp}")
        st = _band_stats_wav(arr)
        stats[arm] = {
            "duration_s": round(len(arr) / float(SR), 2),
            "q8_24": st["q8_24"],
            "c1_7_std": st["c1_7"]["temporal_std_db"],
            "c1_7_flux": st["c1_7"]["frame_flux_db"],
            "c8_23_std": st["c8_23"]["temporal_std_db"],
        }

    def _uri(p: Path) -> str:
        return "data:audio/wav;base64," + base64.b64encode(p.read_bytes()).decode("ascii")

    uris = {
        "ref": _uri(ref_p),
        "studio": _uri(OUT_DIR / "ex_old_studio.wav"),
        "s16": _uri(OUT_DIR / "ex_stage16_male.wav"),
        "p4": _uri(OUT_DIR / "ex_new_male_en_p4.wav"),
        "full": _uri(full_p),
    }

    rows_html = "".join(
        f"<tr><td><code>{html_lib.escape(k)}</code></td><td>{v['duration_s']} s</td><td>{v['q8_24']}</td>"
        f"<td>{v['c1_7_std']} / {v['c1_7_flux']}</td><td>{v['c8_23_std']}</td></tr>"
        for k, v in stats.items()
    )
    story_html = "\n".join(
        f"<p><span class='pno'>{i:02d}</span>{html_lib.escape(en)}<br><span class='zh'>{html_lib.escape(zh)}</span></p>"
        for i, (zh, en) in enumerate(STORY_PAIRS, 1)
    )

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PyBotTTS · 瓦尔特·杨（Welt）跨语种英文版《看不见的女朋友》试听</title>
<style>
:root {{ color-scheme:light; --paper:#f6f7f9; --ink:#111827; --muted:#4b5563; --line:#e5e7eb; --accent:#1d4ed8; --card:#ffffff; --refbg:#eff6ff; --goodbg:#ecfdf5; --goodbd:#6ee7b7; }}
* {{ box-sizing:border-box }}
body {{ margin:0; color:var(--ink); background:var(--paper); font:15px/1.65 "Source Sans 3","Microsoft YaHei",system-ui,sans-serif }}
main {{ max-width:980px; margin:auto; padding:clamp(18px,4vw,38px) 16px }}
h1 {{ font-size:clamp(1.35rem,3.4vw,1.95rem); margin:0 0 .4rem; color:#1e3a8a }}
h2 {{ font-size:1.12rem; margin:1.2rem 0 .6rem; color:#1e3a8a }}
.sub {{ color:var(--muted); font-size:.92rem; margin:0 }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px; margin:1rem 0; box-shadow:0 2px 10px rgba(0,0,0,.03) }}
.player {{ display:grid; grid-template-columns:17em minmax(0,1fr); align-items:center; gap:10px; padding:8px 12px; border-radius:8px; background:#f9fafb; border:1px solid var(--line) }}
.player.ref {{ background:var(--refbg); border-color:#bfdbfe }}
.player.new {{ background:var(--goodbg); border-color:var(--goodbd) }}
.player span {{ font-weight:700; font-size:.9rem }}
audio {{ width:100%; height:36px }}
table {{ width:100%; border-collapse:collapse; font-size:.86rem }}
th,td {{ padding:.48rem .58rem; border-bottom:1px solid var(--line); text-align:left }}
th {{ background:#eff6ff; color:#1e3a8a }}
.story p {{ margin:.55rem 0; color:#1f2937 }}
.pno {{ display:inline-block; width:2.1em; color:var(--accent); font-weight:700; font-size:.82rem }}
.zh {{ color:#6b7280; font-size:.88rem }}
@media (max-width:680px) {{ .player {{ grid-template-columns:1fr }} }}
</style>
</head>
<body>
<main>
<header>
  <h1>PyBotTTS · 瓦尔特（<code>hsr_welt_zh</code>）英文版《看不见的女朋友》实听对比</h1>
  <p class="sub">使用刚刚合入生产的纯英男声底座 <b><code>male_en_p4</code></b>（严格 <b>0.0 MB</b> 神经网络权重），跨语种克隆中文注册档案 <code>hsr_welt_zh</code>。注：<code>male_en_p4</code> 专注纯英文通道；中文版历史试听见 <code>welt_v8_invisible_gf.wav</code>。</p>
</header>

<section class="card">
  <h2 style="margin-top:0">一、前 6 段 A/B/C 同响度对比（-20 dBFS）与 24 段全文</h2>
  <div style="display:grid;gap:8px">
    <label class="player ref"><span>Welt 中文原声参考（{ref_dur} s）</span><audio controls preload="metadata" src="{uris['ref']}"></audio></label>
    <label class="player"><span>Old_PyBot_Studio（前 6 段）</span><audio controls preload="metadata" src="{uris['studio']}"></audio></label>
    <label class="player"><span>旧 Stage16_Male_HQ（前 6 段）</span><audio controls preload="metadata" src="{uris['s16']}"></audio></label>
    <label class="player new"><span>新版生产 Male_EN_P4（前 6 段）</span><audio controls preload="metadata" src="{uris['p4']}"></audio></label>
    <label class="player new"><span>新版生产 Male_EN_P4 · 24 段全文</span><audio controls preload="metadata" src="{uris['full']}"></audio></label>
  </div>
</section>

<section class="card">
  <h2 style="margin-top:0">二、音频客观统计</h2>
  <table>
    <thead><tr><th>版本</th><th>时长</th><th>q8_24</th><th>c1..7 std / flux (dB)</th><th>c8..23 std (dB)</th></tr></thead>
    <tbody>{rows_html}</tbody>
  </table>
</section>

<section class="card story">
  <h2 style="margin-top:0">三、全文英中对照文本（24 段）</h2>
  {story_html}
</section>
</main>
</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")
    summary = {
        "schema": "welt-invisible-gf-en-demo-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "clone_profile": "hsr_welt_zh",
        "html_path": str(OUT_HTML),
        "legacy_zh_demo": str(LEGACY_ZH_DEMO) if LEGACY_ZH_DEMO.is_file() else None,
        "stats": stats,
    }
    write_json(OUT_DIR / "summary.json", summary)
    print(f"[Welt-EN-Demo-Done] html={OUT_HTML} ({OUT_HTML.stat().st_size / 1e6:.2f} MB) stats={stats}", flush=True)


if __name__ == "__main__":
    main()
