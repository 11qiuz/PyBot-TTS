"""Evaluate M16 audio and export the two withheld examples."""

import argparse
from html import escape
from pathlib import Path

from .m14_ruler import decode
from .m14_ruler_dnsmos import load_model, predict
from .m15_lj import file_sha
from .m15_lj_data import read_json, write_json
from .m15_lj_judge import CACHE, add_eval_site, speaker
from .m15_lj_listen import player
from .m16_study import OUT, SYSTEMS


MODES = ("human", "c0", *SYSTEMS)


def quality(out, modes=MODES):
    add_eval_site()
    weights = CACHE / "m14-dnsmos-model-v8.onnx"
    model = load_model(weights)
    cases = read_json(out / "result.json")["rows"]
    rows = [{"id": r["id"], "p808": {k: predict(model, decode(out / "wavs" / r["id"] / f"{k}.wav"))
                                    for k in modes}} for r in cases]
    write_json(out / "quality.json", {"model_sha256": file_sha(weights), "rows": rows})
    print(f"Scored recording quality on {len(cases)} heldout texts", flush=True)


def similarity(out, modes=SYSTEMS):
    add_eval_site()
    speaker(out, waves_dir=out / "wavs", modes=modes)


def listening(out, path):
    split = read_json(out / "split.json")
    items = {x["id"]: x for x in split["heldout"]}
    labels = {"baseline": "英语原声底座", "mean": "只修正元音平均谱形", "direct": "直接预测五段谱形",
              "aligned": "对齐谱峰后预测五段谱形", "human": "真人原录", "c0": "C0 同次重合成"}
    sections = []
    for uid in split["listen_ids"]:
        tracks = {k: player(label, out / "wavs" / uid / f"{k}.wav") for k, label in labels.items()}
        main = "".join(tracks[k] for k in ("baseline", "direct", "aligned"))
        controls = "".join(tracks[k] for k in ("mean", "human", "c0"))
        text = escape(items[uid]["text"])
        sections.append(f'<section><h2 lang="en">{text}</h2>{main}<details><summary>参照音频</summary>{controls}</details></section>')
    page = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PyBotTTS M16 英语对照</title><style>
  :root { background: #f2f5f3; color: #182d28; font: 16px/1.55 system-ui, sans-serif; }
  body { max-width: 760px; margin: 0 auto; padding: 26px 18px; }
  h1 { font-size: clamp(1.65rem, 5vw, 2.3rem); }
  h2 { font-size: 1.16rem; margin: 0 0 14px; }
  section { margin: 20px 0; padding: 18px; border: 1px solid #becfc6; border-radius: 12px; background: #fff; }
  .track { display: grid; grid-template-columns: minmax(9rem, .7fr) 1.3fr; align-items: center; gap: .7rem; margin: 6px 0; }
  audio { width: 100%; }
  summary { cursor: pointer; margin-top: .8rem; }
  @media(max-width: 520px) { .track { grid-template-columns: 1fr; gap: .2rem; } }
</style></head><body><h1>PyBotTTS M16 英语对照</h1>
<p>两句来自冻结留出集。文本版使用相同的音素时长、音高和帧功率。</p>__CONTENT__
<script>const audio = document.querySelectorAll('audio');
audio.forEach(a => a.addEventListener('play', () => audio.forEach(b => { if(a !== b) b.pause(); })));
</script></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page.replace("__CONTENT__", "\n".join(sections)), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=OUT, type=Path)
    parser.add_argument("--listen", type=Path)
    parser.add_argument("--score", choices=("quality", "speaker"), default="quality")
    args = parser.parse_args()
    if args.listen is None:
        {"quality": quality, "speaker": similarity}[args.score](args.out)
    else:
        listening(args.out, args.listen)
