#!/usr/bin/env python3
"""Generate standalone no-spoiler blind A/B page `docs/voice-cue-17-m8-scaling.html` (-20 dBFS).

Compares M7 `realtime` (`quality_tier="realtime"`, `habit_strength=0.35`, `base_policy="auto"`)
vs M8 `hq` (`quality_tier="hq"`, `habit_strength=0.35`, `base_policy="auto"`) across 6 expressive /
cross-lingual / ARCTIC samples:
  1. `sparkle zh->en`
  2. `sparkle zh->ja`
  3. `ascend_17 zh->zh`
  4. `ascend_2 zh->en`
  5. `bdl en->en`
  6. `rms en->zh`

Reads cached M7/M8 WAVs when present, synthesizing missing pairs cleanly on demand, and writes
the blind answer key outside HTML to `exp_20_pybot_larynx/samples/m8_scaling/blind_key.json`.
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import SR  # noqa: E402
from exp_20_pybot_larynx.clone.build_voice_cue_16_m7 import (  # noqa: E402
    _c0_uri,
    _find_cached,
    _read_24k,
    _resolve,
    _wav_to_data_uri,
)
from exp_20_pybot_larynx.clone.profile import extract_clone_profile  # noqa: E402
from exp_20_pybot_larynx.clone.xling_profile import DEFAULT_XLING_CLONE_CONFIG  # noqa: E402
from exp_20_pybot_larynx.multilingual.renderer import (  # noqa: E402
    DEFAULT_SEAM_PARAMS,
    register_default_frontends,
    synthesize_multilingual_native,
)

XLING_EVAL_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "xling_v1.json"
JA_EVAL_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "ja_v1.json"

P0_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "p0_baseline"
M7_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m7_imitation"
M8_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m8_scaling"
OUT_HTML = REPO_ROOT / "docs" / "voice-cue-17-m8-scaling.html"


def _render_or_load(
    out_path: Path,
    *,
    cached_candidates: list[Path] | None = None,
    text: str,
    enroll_wavs: list[Path],
    enroll_lang: str,
    quality_tier: str,
    habit_strength: float,
    seed: int = 2026,
    force_synth: bool = False,
) -> Path:
    if not force_synth:
        if out_path.is_file():
            return out_path
        if cached_candidates:
            hit = _find_cached(cached_candidates)
            if hit is not None:
                return hit

    register_default_frontends()
    waves = [_read_24k(p) for p in enroll_wavs]
    tgt_prof = extract_clone_profile(waves, name=out_path.stem, profile_id=out_path.stem, orig_sr_hint=SR)
    wav, _, _ = synthesize_multilingual_native(
        text,
        seam_params=DEFAULT_SEAM_PARAMS,
        target_profile=tgt_prof,
        clone_strength=0.90,
        xling_clone=True,
        target_enroll_lang=enroll_lang,
        xling_cfg=DEFAULT_XLING_CLONE_CONFIG,
        base_policy="auto",
        habit_strength=float(habit_strength),
        quality_tier=quality_tier,
        seed=seed,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), np.asarray(wav, dtype=np.float32), SR, subtype="PCM_16")
    return out_path


def _sample_specs(xling_eval: dict[str, Any], ja_eval: dict[str, Any]) -> list[dict[str, Any]]:
    sp = xling_eval["targets"]["sparkle"]
    sp_en_item = next((x for x in sp["synth_texts_en"] if x["id"] == "fixed_en_00"), sp["synth_texts_en"][0])
    sp_ja = ja_eval["xling_zh_to_ja"]
    sp_ja_txt = str(sp_ja["texts_ja"][0])

    a17 = xling_eval["targets"]["ascend_17"]
    a17_item = a17["synth_texts_zh"][0]

    a2 = xling_eval["targets"]["ascend_2"]
    a2_item = next(
        (x for x in a2["synth_texts_en"] if x["id"] == "train_02204"),
        next((x for x in a2["synth_texts_en"] if len(str(x["text"])) >= 20), a2["synth_texts_en"][0]),
    )

    bdl = xling_eval["targets"]["bdl"]
    bdl_item = bdl["synth_texts_en"][0]

    rms = xling_eval["targets"]["rms"]
    rms_item = next((x for x in rms["synth_texts_zh"] if x["id"] == "fixed_zh_00"), rms["synth_texts_zh"][0])

    return [
        {
            "group_id": 1,
            "pair": "sparkle zh->en",
            "title": "第 1 组：表现力女声 跨语种 中 -> 英（sparkle, zh -> en）",
            "prompt": str(sp_en_item["text"]),
            "synth_text": str(sp_en_item["text"]),
            "enroll": [_resolve(x["wav"]) for x in sp["refs_zh"]],
            "enroll_lang": "zh",
            "ref_label": "真实参考音频（sparkle 中文）",
            "c0_candidates": [],
            "stem": f"sparkle_en_{sp_en_item['id']}",
            "m7_candidates": [M7_DIR / "p3" / "wavs" / "xling" / "sparkle" / f"en_{sp_en_item['id']}.wav"],
            "m8_candidates": [M8_DIR / "p3" / "wavs" / "xling" / "sparkle" / f"en_{sp_en_item['id']}.wav"],
        },
        {
            "group_id": 2,
            "pair": "sparkle zh->ja",
            "title": "第 2 组：表现力女声 跨语种 中 -> 日（sparkle, zh -> ja）",
            "prompt": sp_ja_txt,
            "synth_text": f"[ja]{sp_ja_txt}[/ja]",
            "enroll": [_resolve(x["wav"]) for x in sp_ja["enroll_wavs"]],
            "enroll_lang": "zh",
            "ref_label": "真实参考音频（sparkle 中文）",
            "c0_candidates": [],
            "stem": "sparkle_ja_00",
            "m7_candidates": [M7_DIR / "p3" / "wavs" / "ja" / "sparkle" / "ja_00.wav"],
            "m8_candidates": [M8_DIR / "p3" / "wavs" / "ja" / "sparkle" / "ja_00.wav"],
        },
        {
            "group_id": 3,
            "pair": "ascend_17 zh->zh",
            "title": "第 3 组：女声 同语种 中 -> 中（ascend_17, zh -> zh）",
            "prompt": str(a17_item["text"]),
            "synth_text": str(a17_item["text"]),
            "enroll": [_resolve(x["wav"]) for x in a17["enroll_zh"]],
            "enroll_lang": "zh",
            "ref_label": "真实参考音频（ascend_17 中文）",
            "c0_candidates": [P0_DIR / "wavs" / "c0" / "ascend_17" / f"zh_{a17_item['id']}.wav"],
            "stem": f"ascend_17_zh_{a17_item['id']}",
            "m7_candidates": [M7_DIR / "p3" / "wavs" / "xling" / "ascend_17" / f"zh_{a17_item['id']}.wav"],
            "m8_candidates": [M8_DIR / "p3" / "wavs" / "xling" / "ascend_17" / f"zh_{a17_item['id']}.wav"],
        },
        {
            "group_id": 4,
            "pair": "ascend_2 zh->en",
            "title": "第 4 组：男声 跨语种 中 -> 英（ascend_2, zh -> en）",
            "prompt": str(a2_item["text"]),
            "synth_text": str(a2_item["text"]),
            "enroll": [_resolve(x["wav"]) for x in a2["enroll_zh"]],
            "enroll_lang": "zh",
            "ref_label": "真实参考音频（ascend_2 中文）",
            "c0_candidates": [P0_DIR / "wavs" / "c0" / "ascend_2" / "zh_train_00030.wav"],
            "stem": f"ascend_2_en_{a2_item['id']}",
            "m7_candidates": [M7_DIR / "p3" / "wavs" / "xling" / "ascend_2" / f"en_{a2_item['id']}.wav"],
            "m8_candidates": [M8_DIR / "p3" / "wavs" / "xling" / "ascend_2" / f"en_{a2_item['id']}.wav"],
        },
        {
            "group_id": 5,
            "pair": "bdl en->en",
            "title": "第 5 组：ARCTIC 男声 同语种 英 -> 英（bdl, en -> en）",
            "prompt": str(bdl_item["text"]),
            "synth_text": str(bdl_item["text"]),
            "enroll": [_resolve(x["wav"]) for x in bdl["enroll_en"]],
            "enroll_lang": "en",
            "ref_label": "真实参考音频（bdl 英语）",
            "c0_candidates": [P0_DIR / "wavs" / "c0" / "bdl" / f"en_{bdl_item['id']}.wav"],
            "stem": f"bdl_en_{bdl_item['id']}",
            "m7_candidates": [M7_DIR / "p3" / "wavs" / "xling" / "bdl" / f"en_{bdl_item['id']}.wav"],
            "m8_candidates": [M8_DIR / "p3" / "wavs" / "xling" / "bdl" / f"en_{bdl_item['id']}.wav"],
        },
        {
            "group_id": 6,
            "pair": "rms en->zh",
            "title": "第 6 组：ARCTIC 男声 跨语种 英 -> 中（rms, en -> zh）",
            "prompt": str(rms_item["text"]),
            "synth_text": str(rms_item["text"]),
            "enroll": [_resolve(x["wav"]) for x in rms["enroll_en"]],
            "enroll_lang": "en",
            "ref_label": "真实参考音频（rms 英语）",
            "c0_candidates": [P0_DIR / "wavs" / "c0" / "rms" / "en_rms_0013.wav"],
            "stem": f"rms_zh_{rms_item['id']}",
            "m7_candidates": [M7_DIR / "p3" / "wavs" / "xling" / "rms" / f"zh_{rms_item['id']}.wav"],
            "m8_candidates": [M8_DIR / "p3" / "wavs" / "xling" / "rms" / f"zh_{rms_item['id']}.wav"],
        },
    ]


def build_html(
    *,
    out_html: Path = OUT_HTML,
    m7_dir: Path = M7_DIR,
    m8_dir: Path = M8_DIR,
    habit_strength: float = 0.35,
    force_synth: bool = False,
    seed: int = 20261206,
) -> Path:
    """Assemble blind A/B comparison page `docs/voice-cue-17-m8-scaling.html` & `blind_key.json`."""
    xling_eval = json.loads(XLING_EVAL_JSON.read_text(encoding="utf-8"))
    ja_eval = json.loads(JA_EVAL_JSON.read_text(encoding="utf-8"))
    wav_root = m8_dir / "voice_cue_wavs"

    rng = random.Random(seed)
    cards_html: list[str] = []
    blind_key: dict[str, Any] = {"seed": seed, "habit_strength": habit_strength, "groups": []}

    for g in _sample_specs(xling_eval, ja_eval):
        m7_wav = _render_or_load(
            wav_root / "m7_realtime" / f"{g['stem']}.wav",
            cached_candidates=[p for p in g["m7_candidates"]] + [m7_dir / "voice_cue_wavs" / "m7_hs35" / f"{g['stem']}.wav"],
            text=g["synth_text"],
            enroll_wavs=g["enroll"],
            enroll_lang=g["enroll_lang"],
            quality_tier="realtime",
            habit_strength=habit_strength,
            seed=2026,
            force_synth=force_synth,
        )
        m8_wav = _render_or_load(
            wav_root / "m8_hq" / f"{g['stem']}.wav",
            cached_candidates=list(g["m8_candidates"]),
            text=g["synth_text"],
            enroll_wavs=g["enroll"],
            enroll_lang=g["enroll_lang"],
            quality_tier="hq",
            habit_strength=habit_strength,
            seed=2026,
            force_synth=force_synth,
        )

        cands = [
            ("m7_realtime", f"M7 realtime (habit={habit_strength:.2f})", m7_wav),
            ("m8_hq", f"M8 hq (Beam+ScaledField+Refine, habit={habit_strength:.2f})", m8_wav),
        ]
        swap = rng.choice([False, True])
        (tag_a, label_a, path_a), (tag_b, label_b, path_b) = (cands[1], cands[0]) if swap else (cands[0], cands[1])
        gid = g["group_id"]

        cards_html.append(
            f"""
        <section class="card" data-group="{gid}">
          <h2>{html.escape(g["title"])}</h2>
          <p class="prompt">合成文本：{html.escape(g["prompt"])}</p>
          <div class="ref-grid">
            <div class="ref-box">
              <div class="tag">{html.escape(g["ref_label"])}</div>
              <audio controls preload="none" src="{_wav_to_data_uri(g["enroll"][0])}"></audio>
            </div>
            <div class="ref-box c0">
              <div class="tag">声码器上限参考 C0（TrueHarmEnv 再合成）</div>
              <audio controls preload="none" src="{_c0_uri(g["c0_candidates"], g["enroll"][0])}"></audio>
            </div>
          </div>
          <div class="ab-grid">
            <div class="slot">
              <div class="tag">盲测样本 A</div>
              <audio controls preload="none" src="{_wav_to_data_uri(path_a)}"></audio>
            </div>
            <div class="slot">
              <div class="tag">盲测样本 B</div>
              <audio controls preload="none" src="{_wav_to_data_uri(path_b)}"></audio>
            </div>
          </div>
          <div class="vote-row">
            <label><input type="radio" name="g{gid}" value="A"> 选 A</label>
            <label><input type="radio" name="g{gid}" value="B"> 选 B</label>
            <label><input type="radio" name="g{gid}" value="TIE"> 平局 / 难分</label>
            <label><input type="radio" name="g{gid}" value="NONE"> 都不行</label>
          </div>
        </section>
        """
        )
        blind_key["groups"].append(
            {
                "group": gid,
                "pair": g["pair"],
                "prompt": g["prompt"],
                "A": {"system": tag_a, "label": label_a, "wav": str(path_a)},
                "B": {"system": tag_b, "label": label_b, "wav": str(path_b)},
            }
        )

    n_groups = len(blind_key["groups"])
    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>PyBot-TTS M8 音色缩放高音质盲测 (voice-cue-17-m8-scaling)</title>
  <style>
    :root {{ color-scheme: dark; }}
    body {{
      font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
      max-width: 920px; margin: 28px auto; padding: 0 18px 48px;
      background: #0f1218; color: #e6ebf5; line-height: 1.55;
    }}
    h1 {{ font-size: 1.45rem; margin-bottom: 6px; }}
    .sub {{ color: #9aa7bd; font-size: 0.92rem; margin-bottom: 22px; }}
    .card {{
      background: #171c26; border: 1px solid #273042; border-radius: 10px;
      padding: 16px 18px; margin-bottom: 16px;
    }}
    .card h2 {{ font-size: 1.06rem; margin: 0 0 8px; color: #b7cff8; }}
    .prompt {{ background: #10141c; border-radius: 6px; padding: 8px 12px; margin: 0 0 12px; }}
    .ref-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 12px; }}
    .ref-box {{ padding: 8px 10px; background: #121822; border-left: 3px solid #4c7dff; border-radius: 4px; }}
    .ref-box.c0 {{ border-left-color: #36c28e; }}
    .ab-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
    .slot {{ background: #121720; padding: 10px; border-radius: 8px; border: 1px solid #242d3d; }}
    .tag {{ font-size: 0.84rem; color: #9eb0cc; margin-bottom: 6px; }}
    audio {{ width: 100%; }}
    .vote-row {{ display: flex; flex-wrap: wrap; gap: 18px; margin-top: 12px; font-size: 0.92rem; }}
    .actions {{ margin-top: 18px; display: flex; gap: 12px; align-items: center; }}
    button {{
      background: #2f6bff; color: #fff; border: 0; border-radius: 8px;
      padding: 9px 16px; font-size: 0.92rem; cursor: pointer;
    }}
    button.sec {{ background: #263145; }}
    pre {{ background: #0b0e14; border: 1px solid #252e3e; border-radius: 8px; padding: 12px; overflow: auto; display: none; }}
  </style>
</head>
<body>
  <h1>PyBot-TTS M8 音色缩放高音质盲测（M8 hq vs M7 realtime）</h1>
  <div class="sub">所有音频已做 -20 dBFS 响度对齐并随机打乱 A/B 顺序（本页面不含答案）。覆盖表现力女声、跨语种与 ARCTIC 说话人共 {n_groups} 组对照。</div>
  {"".join(cards_html)}
  <div class="actions">
    <button onclick="collectVotes()">汇总盲测选择</button>
    <button class="sec" onclick="copyVotes()">复制到剪贴板</button>
    <span id="copy-msg" style="color:#8be28b;font-size:0.88rem;"></span>
  </div>
  <pre id="vote-out"></pre>
  <script>
    function buildReport() {{
      const lines = [];
      for (let i = 1; i <= {n_groups}; i++) {{
        const sel = document.querySelector(`input[name="g${{i}}"]:checked`);
        lines.push(`第${{i}}组: ${{sel ? sel.value : "未选"}}`);
      }}
      return lines.join("\\n");
    }}
    function collectVotes() {{
      const out = document.getElementById("vote-out");
      out.textContent = buildReport();
      out.style.display = "block";
    }}
    function copyVotes() {{
      const txt = buildReport();
      collectVotes();
      if (navigator.clipboard) {{
        navigator.clipboard.writeText(txt).then(() => {{
          document.getElementById("copy-msg").textContent = "已复制";
        }});
      }}
    }}
  </script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")

    key_path = m8_dir / "blind_key.json"
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps(blind_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[build_voice_cue_17_m8] Wrote {out_html} ({out_html.stat().st_size:,} B) & {key_path}")
    return out_html


def main() -> None:
    ap = argparse.ArgumentParser(description="Build blind A/B listening page comparing M7 realtime vs M8 hq")
    ap.add_argument("--out-html", type=Path, default=OUT_HTML)
    ap.add_argument("--m7-dir", type=Path, default=M7_DIR)
    ap.add_argument("--m8-dir", type=Path, default=M8_DIR)
    ap.add_argument("--habit-strength", type=float, default=0.35)
    ap.add_argument("--force-synth", action="store_true", help="Re-synthesize WAVs even if already cached")
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()
    build_html(
        out_html=args.out_html,
        m7_dir=args.m7_dir,
        m8_dir=args.m8_dir,
        habit_strength=args.habit_strength,
        force_synth=args.force_synth,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
