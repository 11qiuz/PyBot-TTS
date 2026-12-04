#!/usr/bin/env python3
"""Generate standalone no-spoiler final blind A/B page `docs/voice-cue-18-m9-final.html` (-20 dBFS).

Showcases end-to-end M4/P3c baseline (`samples/p3_ceiling/` + `samples/p4b_ko/` +
`samples/paired_timbre/test/`) vs M8/M9 `hq` (`samples/m8_scaling_locked/` + `paired_timbre`)
across 7 representative multilingual & ARCTIC paired-timbre pairs:
  1. `paired_timbre bdl` (`en -> en`)
  2. `paired_timbre rms` (`en -> en`)
  3. `ascend_2` (`zh -> en`)
  4. `bdl` (`en -> zh`)
  5. `JVNV M2` (`ja -> ja`)
  6. `Zeroth 118` (`ko -> ko`)
  7. `sf_kss_50` (`ko -> ko`, native SF Stage 15 base)

Reads cached M4/P3c and M8/M9 `hq` WAVs when present (synthesizing missing pairs on demand
into `exp_20_pybot_larynx/samples/m9_final/voice_cue_wavs/`) and writes the blind answer key
strictly outside HTML to `exp_20_pybot_larynx/samples/m9_final/blind_key.json`.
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
KO_EVAL_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "ko_v1.json"
PT_MANIFEST_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "paired_timbre" / "test" / "manifest.json"
PT_M8_MANIFEST_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m8_scaling_locked" / "paired_timbre" / "manifest.json"

P0_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "p0_baseline"
P3_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "p3_ceiling"
P4B_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "p4b_ko"
PT_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "paired_timbre"
M8_LOCKED_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m8_scaling_locked"
M9_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m9_final"
OUT_HTML = REPO_ROOT / "docs" / "voice-cue-18-m9-final.html"


def _render_or_load(
    out_path: Path,
    *,
    cached_candidates: list[Path] | None = None,
    text: str,
    enroll_wavs: list[Path],
    enroll_lang: str,
    base_policy: str,
    habit_strength: float,
    quality_tier: str,
    xling_clone: bool = True,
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
    tgt_prof = None
    if enroll_wavs:
        waves = [_read_24k(p) for p in enroll_wavs]
        tgt_prof = extract_clone_profile(waves, name=out_path.stem, profile_id=out_path.stem, orig_sr_hint=SR)
    wav, _, _ = synthesize_multilingual_native(
        text,
        seam_params=DEFAULT_SEAM_PARAMS,
        target_profile=tgt_prof,
        clone_strength=0.90 if tgt_prof is not None else 0.0,
        xling_clone=bool(xling_clone and tgt_prof is not None),
        target_enroll_lang=enroll_lang if tgt_prof is not None else None,
        xling_cfg=DEFAULT_XLING_CLONE_CONFIG,
        base_policy=base_policy,
        habit_strength=float(habit_strength),
        quality_tier=quality_tier,
        seed=seed,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), np.asarray(wav, dtype=np.float32), SR, subtype="PCM_16")
    return out_path


def _sample_specs(
    xling_eval: dict[str, Any],
    ja_eval: dict[str, Any],
    ko_eval: dict[str, Any],
) -> list[dict[str, Any]]:
    pt_uid = "a0044"
    pt_txt = "Her own betrayal of herself was like tonic to Philip."
    if PT_M8_MANIFEST_JSON.is_file():
        m8_pt = json.loads(PT_M8_MANIFEST_JSON.read_text(encoding="utf-8"))
        m_item = next((x for x in m8_pt.get("items", []) if x.get("uid") == pt_uid), None)
        if m_item is not None and m_item.get("text"):
            pt_txt = str(m_item["text"])

    pt_bdl_enr = sorted((PT_DIR / "data" / "wav" / "bdl").glob("*.wav"))[:12]
    pt_rms_enr = sorted((PT_DIR / "data" / "wav" / "rms").glob("*.wav"))[:12]
    pt_bdl_ref = PT_DIR / "data" / "wav" / "bdl" / "a0116.wav"
    pt_rms_ref = PT_DIR / "data" / "wav" / "rms" / "a0116.wav"

    a2 = xling_eval["targets"]["ascend_2"]
    a2_item = next(
        (x for x in a2["synth_texts_en"] if x["id"] == "train_02204"),
        next((x for x in a2["synth_texts_en"] if len(str(x["text"])) >= 20), a2["synth_texts_en"][0]),
    )
    a2_id = str(a2_item["id"])

    bdl = xling_eval["targets"]["bdl"]
    bdl_item = next((x for x in bdl["synth_texts_zh"] if x["id"] == "fixed_zh_00"), bdl["synth_texts_zh"][0])

    m2 = ja_eval["multi_ja_targets"]["M2"]
    m2_item = m2["test_sentences"][0]
    m2_id = str(m2_item["id"])
    m2_txt = str(m2_item["text"])

    z118 = ko_eval["multi_ko_targets"]["118"]
    z118_item = z118["test_sentences"][0]
    z118_id = str(z118_item["id"])
    z118_txt = str(z118_item["text"])

    kss_item = ko_eval["kss_heldout"][2]
    kss_id = str(kss_item["id"])
    kss_txt = str(kss_item["text"])
    kss_synth = str(kss_item.get("expanded_text") or kss_txt)
    kss_ref = _resolve(str(kss_item["ref_wav"]))

    return [
        {
            "group_id": 1,
            "pair": "paired_timbre bdl (en->en)",
            "title": "第 1 组：ARCTIC 少样本同语种克隆（bdl, en -> en）",
            "prompt": pt_txt,
            "synth_text": pt_txt,
            "ref_wav": pt_bdl_ref if pt_bdl_ref.is_file() else _resolve(bdl["enroll_en"][0]["wav"]),
            "enroll": pt_bdl_enr or [_resolve(x["wav"]) for x in bdl["enroll_en"]],
            "enroll_lang": "en",
            "ref_label": "真实参考音频（bdl 英语）",
            "c0_candidates": [PT_DIR / "test" / "wavs" / "c0" / "bdl" / f"{pt_uid}.wav"],
            "stem": f"paired_timbre_bdl_{pt_uid}",
            "m4_candidates": [PT_DIR / "test" / "wavs" / "p3c_12" / "bdl" / f"{pt_uid}.wav"],
            "m8_candidates": [M8_LOCKED_DIR / "paired_timbre" / "wavs" / "m8_hq" / "bdl" / f"{pt_uid}.wav"],
            "xling_clone": True,
        },
        {
            "group_id": 2,
            "pair": "paired_timbre rms (en->en)",
            "title": "第 2 组：ARCTIC 少样本同语种克隆（rms, en -> en）",
            "prompt": pt_txt,
            "synth_text": pt_txt,
            "ref_wav": pt_rms_ref if pt_rms_ref.is_file() else _resolve(xling_eval["targets"]["rms"]["enroll_en"][0]["wav"]),
            "enroll": pt_rms_enr or [_resolve(x["wav"]) for x in xling_eval["targets"]["rms"]["enroll_en"]],
            "enroll_lang": "en",
            "ref_label": "真实参考音频（rms 英语）",
            "c0_candidates": [PT_DIR / "test" / "wavs" / "c0" / "rms" / f"{pt_uid}.wav"],
            "stem": f"paired_timbre_rms_{pt_uid}",
            "m4_candidates": [PT_DIR / "test" / "wavs" / "p3c_12" / "rms" / f"{pt_uid}.wav"],
            "m8_candidates": [M8_LOCKED_DIR / "paired_timbre" / "wavs" / "m8_hq" / "rms" / f"{pt_uid}.wav"],
            "xling_clone": True,
        },
        {
            "group_id": 3,
            "pair": "ascend_2 zh->en",
            "title": "第 3 组：男声跨语种 中 -> 英（ascend_2, zh -> en）",
            "prompt": str(a2_item["text"]),
            "synth_text": str(a2_item["text"]),
            "ref_wav": _resolve(a2["enroll_zh"][0]["wav"]),
            "enroll": [_resolve(x["wav"]) for x in a2["enroll_zh"]],
            "enroll_lang": "zh",
            "ref_label": "真实参考音频（ascend_2 中文）",
            "c0_candidates": [P0_DIR / "wavs" / "c0" / "ascend_2" / "zh_train_00030.wav"],
            "stem": f"ascend_2_en_{a2_id}",
            "m4_candidates": [P3_DIR / "wavs" / "xling" / "ascend_2" / f"en_{a2_id}.wav"],
            "m8_candidates": [M8_LOCKED_DIR / "p3" / "wavs" / "xling" / "ascend_2" / f"en_{a2_id}.wav"],
            "xling_clone": True,
        },
        {
            "group_id": 4,
            "pair": "bdl en->zh",
            "title": "第 4 组：ARCTIC 男声跨语种 英 -> 中（bdl, en -> zh）",
            "prompt": str(bdl_item["text"]),
            "synth_text": str(bdl_item["text"]),
            "ref_wav": _resolve(bdl["enroll_en"][0]["wav"]),
            "enroll": [_resolve(x["wav"]) for x in bdl["enroll_en"]],
            "enroll_lang": "en",
            "ref_label": "真实参考音频（bdl 英语）",
            "c0_candidates": [P0_DIR / "wavs" / "c0" / "bdl" / "en_bdl_0012.wav"],
            "stem": f"bdl_zh_{bdl_item['id']}",
            "m4_candidates": [P3_DIR / "wavs" / "xling" / "bdl" / f"zh_{bdl_item['id']}.wav"],
            "m8_candidates": [M8_LOCKED_DIR / "p3" / "wavs" / "xling" / "bdl" / f"zh_{bdl_item['id']}.wav"],
            "xling_clone": True,
        },
        {
            "group_id": 5,
            "pair": "JVNV M2 ja->ja",
            "title": "第 5 组：日语男声同语种克隆（JVNV M2, ja -> ja）",
            "prompt": m2_txt,
            "synth_text": f"[ja]{m2_txt}[/ja]",
            "ref_wav": _resolve(m2["enroll_wavs"][0]["wav"]),
            "enroll": [_resolve(x["wav"]) for x in m2["enroll_wavs"]],
            "enroll_lang": "ja",
            "ref_label": "真实参考音频（JVNV M2 日语）",
            "c0_candidates": [],
            "stem": f"jvnv_M2_ja_{m2_id}",
            "m4_candidates": [P3_DIR / "wavs" / "ja" / "M2" / f"{m2_id}.wav"],
            "m8_candidates": [M8_LOCKED_DIR / "p3" / "wavs" / "ja" / "M2" / f"{m2_id}.wav"],
            "xling_clone": True,
        },
        {
            "group_id": 6,
            "pair": "Zeroth 118 ko->ko",
            "title": "第 6 组：韩语男声同语种克隆（Zeroth 118, ko -> ko）",
            "prompt": z118_txt,
            "synth_text": f"[ko]{z118_txt}[/ko]",
            "ref_wav": _resolve(z118["enroll_wavs"][0]["wav"]),
            "enroll": [_resolve(x["wav"]) for x in z118["enroll_wavs"]],
            "enroll_lang": "ko",
            "ref_label": "真实参考音频（Zeroth 118 韩语）",
            "c0_candidates": [],
            "stem": f"zeroth_118_ko_{z118_id}",
            "m4_candidates": [P4B_DIR / "multi_ko_clone" / "118" / f"{z118_id}.wav"],
            "m8_candidates": [M8_LOCKED_DIR / "ko" / "multi_ko_clone" / "118" / f"{z118_id}.wav"],
            "xling_clone": True,
        },
        {
            "group_id": 7,
            "pair": "sf_kss_50 native ko",
            "title": "第 7 组：原生韩语底座发音清晰度（SF Stage 15, ko）",
            "prompt": kss_txt,
            "synth_text": f"[ko]{kss_synth}[/ko]",
            "ref_wav": kss_ref,
            "enroll": [],
            "enroll_lang": "ko",
            "ref_label": "留出真人文本参照（KSS 韩语，底座音色为 SF）",
            "c0_candidates": [],
            "stem": f"sf_kss_{kss_id}",
            "m4_candidates": [P4B_DIR / "sf_kss_50" / f"{kss_id}.wav"],
            "m8_candidates": [M8_LOCKED_DIR / "ko" / "sf_kss_50" / f"{kss_id}.wav"],
            "xling_clone": False,
        },
    ]


def build_html(
    *,
    out_html: Path = OUT_HTML,
    m9_dir: Path = M9_DIR,
    force_synth: bool = False,
    seed: int = 20261204,
) -> Path:
    """Assemble blind A/B comparison page `docs/voice-cue-18-m9-final.html` & `blind_key.json`."""
    xling_eval = json.loads(XLING_EVAL_JSON.read_text(encoding="utf-8"))
    ja_eval = json.loads(JA_EVAL_JSON.read_text(encoding="utf-8"))
    ko_eval = json.loads(KO_EVAL_JSON.read_text(encoding="utf-8"))
    wav_root = m9_dir / "voice_cue_wavs"

    rng = random.Random(seed)
    cards_html: list[str] = []
    blind_key: dict[str, Any] = {
        "seed": seed,
        "comparison": "M4/P3c baseline vs M8/M9 hq",
        "groups": [],
    }

    for g in _sample_specs(xling_eval, ja_eval, ko_eval):
        m4_wav = _render_or_load(
            wav_root / "m4_p3c" / f"{g['stem']}.wav",
            cached_candidates=list(g["m4_candidates"]),
            text=g["synth_text"],
            enroll_wavs=g["enroll"],
            enroll_lang=g["enroll_lang"],
            base_policy="sf",
            habit_strength=0.0,
            quality_tier="realtime",
            xling_clone=bool(g["xling_clone"]),
            seed=2026,
            force_synth=force_synth,
        )
        m8_wav = _render_or_load(
            wav_root / "m8_m9_hq" / f"{g['stem']}.wav",
            cached_candidates=list(g["m8_candidates"]),
            text=g["synth_text"],
            enroll_wavs=g["enroll"],
            enroll_lang=g["enroll_lang"],
            base_policy="auto",
            habit_strength=0.35,
            quality_tier="hq",
            xling_clone=bool(g["xling_clone"]),
            seed=2026,
            force_synth=force_synth,
        )

        cands = [
            ("m4_p3c_base", "M4/P3c baseline (sf base, habit=0.0, realtime)", m4_wav),
            ("m8_m9_hq", "M8/M9 hq (auto male/female base, habit=0.35, ScaledTimbreField+Refine)", m8_wav),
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
              <audio controls preload="none" src="{_wav_to_data_uri(g["ref_wav"])}"></audio>
            </div>
            <div class="ref-box c0">
              <div class="tag">声码器上限参考 C0（TrueHarmEnv 再合成）</div>
              <audio controls preload="none" src="{_c0_uri(g["c0_candidates"], g["ref_wav"])}"></audio>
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
  <title>PyBot-TTS 端到端演进终版盲测 (voice-cue-18)</title>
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
  <h1>PyBot-TTS 端到端演进终版盲测（旧版基线 vs 新版高音质管线）</h1>
  <div class="sub">所有音频已做 -20 dBFS 响度对齐并随机打乱 A/B 顺序（本页面不含任何答案标签）。覆盖 ARCTIC 少样本同语种、跨语种中/英/日/韩与原生韩语底座共 {n_groups} 组对照。</div>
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

    key_path = m9_dir / "blind_key.json"
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps(blind_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[build_voice_cue_18_m9] Wrote {out_html} ({out_html.stat().st_size:,} B) & {key_path}")
    return out_html


def main() -> None:
    ap = argparse.ArgumentParser(description="Build final blind A/B listening page comparing M4/P3c baseline vs M8/M9 hq")
    ap.add_argument("--out-html", type=Path, default=OUT_HTML)
    ap.add_argument("--m9-dir", type=Path, default=M9_DIR)
    ap.add_argument("--force-synth", action="store_true", help="Re-synthesize WAVs even if already cached")
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()
    build_html(
        out_html=args.out_html,
        m9_dir=args.m9_dir,
        force_synth=args.force_synth,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
