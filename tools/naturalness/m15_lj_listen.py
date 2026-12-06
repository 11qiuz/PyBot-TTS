"""Package the two preselected M15 heldout sentences as an offline audio comparison."""

import argparse
import base64
from html import escape
from io import BytesIO
from pathlib import Path

import soundfile as sf

from .m15_lj_data import OUT, read_json


def player(label, path):
    wave, sr = sf.read(path, dtype="int16")
    buffer = BytesIO()
    sf.write(buffer, wave, sr, format="FLAC", subtype="PCM_16")
    audio = base64.b64encode(buffer.getvalue()).decode("ascii")
    return (f'<div class="track"><span>{escape(label)}</span><audio preload="none" controls '
            f'aria-label="{escape(label, quote=True)}" src="data:audio/flac;base64,{audio}"></audio></div>')


def build(root, destination):
    study = read_json(root / "split.json")
    cases = {r["id"]: r for r in study["heldout"]}
    sections = []
    for uid in study["listen_ids"]:
        folder = root / "heldout/wavs" / uid
        clean = escape(cases[uid]["text"])
        main = [("英语原声底座", "baseline"), ("独立选择", "independent"), ("联合选择", "joint")]
        layers = [("真人原录", "human"), ("同次 C0 重合成", "c0"), ("条件均值", "mean")]
        extras = "".join(player(label, folder / f"{key}.wav") for label, key in layers)
        extras += player("同句实测元音轨迹", root / "oracle_wavs" / f"{uid}.wav")
        tracks = "".join(player(label, folder / f"{key}.wav") for label, key in main)
        sections.append(f'<section><h2 lang="en">{clean}</h2>{tracks}<details><summary>重合成与均值对照</summary>{extras}</details></section>')

    html = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PyBotTTS M15 英语试听</title>
<style>
  :root { color-scheme: light; background: #f2f5f3; color: #182d28; font: 16px/1.55 system-ui, sans-serif; }
  body { max-width: 760px; margin: 0 auto; padding: 28px 18px; }
  h1 { font-size: clamp(1.65rem, 5vw, 2.3rem); margin: 0 0 12px; }
  h2 { font-size: 1.16rem; margin: 0 0 14px; }
  section { margin: 22px 0; padding: 20px; border: 1px solid #becfc6; border-radius: 12px; background: #fff; }
  .track { padding: 6px 0; display: grid; grid-template-columns: minmax(8rem, .6fr) 1.4fr; align-items: center; gap: .7rem; }
  audio { width: 100%; }
  details { margin-top: 1rem; }
  summary { cursor: pointer; }
  @media (max-width: 520px) { .track { grid-template-columns: 1fr; gap: .2rem; } }
</style></head><body>
<h1>PyBotTTS M15 英语试听</h1>
<p>两句都在拟合前选定。前三段只输入文本，使用同一位读者的原声底座。</p>
__SECTIONS__
<script>
document.querySelectorAll('audio').forEach(player => player.addEventListener('play', () => {
  document.querySelectorAll('audio').forEach(other => { if (other !== player && !other.paused) other.pause(); });
}));
</script></body></html>
"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(html.replace("__SECTIONS__", "\n".join(sections)), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=OUT, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build(args.root, args.output)
