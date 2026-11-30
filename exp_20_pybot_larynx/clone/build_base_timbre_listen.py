"""Build the self-contained six-trial Mandarin/English timbre listening page."""

from __future__ import annotations

import argparse
import json
import random
import wave
from html import escape
from pathlib import Path

import numpy as np

from exp_20_pybot_larynx.clone.build_bdl_rms_enrollment_listen import (
    RATE,
    REPO,
    SAMPLES,
    active_rms,
    digest,
    read_pcm,
    uri,
)

ZH = SAMPLES / "zh_control_calibration" / "listening"
EN_BASELINE = SAMPLES / "arctic_output_calibration"
EN_CANDIDATE = SAMPLES / "arctic_label_bank"
PAGE = REPO / "docs" / "base-timbre-listen.html"


def load_wav(path):
    with wave.open(str(path)) as reader:
        rate = reader.getframerate()
        count = reader.getnframes()
        if rate not in (16000, RATE) or count < rate // 3:
            raise ValueError(f"Unexpected sample rate or duration in {path}")
    return read_pcm(path, expected=digest(path.read_bytes()) if rate == RATE else None)


def matched_urls(paths):
    waves = [load_wav(path) for path in paths]
    if paths[1] == paths[2] or np.array_equal(waves[1], waves[2]):
        raise ValueError("A and B must be different recordings")
    norm = [w / active_rms(w) for w in waves]
    level = min(10 ** (-21 / 20), 0.90 / max(np.abs(w).max() for w in norm))
    return [uri(np.round(w * level * 32767).astype("<i2")) for w in norm]


def cards(en_dir, candidate_template, candidate_name, seed):
    zh = json.loads((ZH / "manifest.json").read_text("utf8"))
    assert [r["uid"] for r in zh] == ["001395", "004343"]
    trials = []
    for row, reference in zip(zh, reversed(zh)):
        assert row["uid"] != reference["uid"] and row["text"] != reference["text"]
        trials.append(
            (
                "中文 · BZNSYP",
                row["text"],
                reference["text"],
                ZH / reference["files"]["recording"],
                ZH / row["files"]["baseline"],
                ZH / row["files"]["source_eq"],
                "逐帧声源校正与频谱均衡",
            )
        )
    corpus = json.loads(
        (SAMPLES / "bdl_rms_bilingual" / "manifest.json").read_text("utf8")
    )
    by_id = {(row["speaker"], row["sentence"]): row for row in corpus["items"]}
    previous = json.loads(
        (SAMPLES / "bdl_rms_route_audit/listening_01/key.json").read_text("utf8")
    )
    assert previous["anchor"] == "b0326"
    for item in previous["trials"]:
        sp, sid = item["speaker"], item["sentence"]
        row, ref = by_id[sp, sid], by_id[sp, previous["anchor"]]
        assert sid in ("a0258", "b0016") and row["text"] != ref["text"]
        trials.append(
            (
                f"英文 · {sp.upper()}",
                row["text"],
                ref["text"],
                REPO / ref["path"],
                EN_BASELINE / f"{sp}_{sid}_studio.wav",
                en_dir / candidate_template.format(sp=sp, sid=sid),
                candidate_name,
            )
        )
    # Balance the full set and randomize without making neighboring trials predictable.
    candidate_first = [True] * 3 + [False] * 3
    random.Random(seed).shuffle(candidate_first)
    html = []
    for n, (trial, first) in enumerate(zip(trials, candidate_first, strict=True), 1):
        speaker, text, ref_text, ref, base, new, name = trial
        reference, baseline, new_url = matched_urls((ref, base, new))
        a, b = (new_url, baseline) if first else (baseline, new_url)
        a_name, b_name = (name, "原版底座") if first else ("原版底座", name)

        def player(label, url):
            return f'<audio controls preload="metadata" aria-label="第{n}题 {label}" src="{url}"></audio>'

        choices = ("更像 A", "更像 B", "两版都像", "两版都不像", "难分辨")
        buttons = "".join(
            f'<label><input type="radio" name="pick{n}" value="{v}"> {v}</label>'
            for v in choices
        )
        html.append(f"""
<section aria-labelledby="t{n}" data-trial="{n}" data-speaker="{speaker}">
  <h2 id="t{n}"><span>第 {n} 题</span> {speaker}</h2>
  <div class="ref"><b>真人参考 · 另一句</b><p lang="{"en" if n > 2 else "zh-CN"}">{escape(ref_text)}</p>{player("真人参考", reference)}</div>
  <p class="line" lang="{"en" if n > 2 else "zh-CN"}">{escape(text)}</p>
  <div class="ab"><div><b>A</b>{player("A", a)}</div><div><b>B</b>{player("B", b)}</div></div>
  <fieldset><legend>哪一个更像参考里的说话人？</legend>{buttons}</fieldset>
  <details><summary>揭晓本题</summary><p>A　{escape(a_name)}<br>B　{escape(b_name)}</p></details>
</section>""")
    return "".join(html)


def run(en_dir, candidate_template, candidate_name, seed, output):
    content = cards(en_dir, candidate_template, candidate_name, seed)
    template = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>中英文音色盲听 · PyBotTTS</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f5ef;color:#1b2825;font-family:"Segoe UI","Microsoft YaHei",sans-serif}main{max-width:790px;margin:auto;padding:38px 18px 58px}h1{font-size:clamp(26px,4vw,36px);margin:0 0 10px}header p{color:#42534e;line-height:1.7;margin:0 0 22px}section{background:white;border:1px solid #d8dfd7;border-radius:14px;padding:23px;margin:16px 0}h2{font-size:19px;margin:0 0 14px}h2 span{color:#45665b;font-size:15px;margin-right:8px}.ref{background:#eff4ef;padding:12px 16px;border-radius:8px}.ref p{margin:4px 0 6px;font-size:15px;color:#3c5049}.line{font-size:18px;margin:17px 0 8px}.ab{display:grid;grid-template-columns:1fr 1fr;gap:16px}.ab b{display:block;margin:0 0 4px}.ab div{min-width:0}audio{width:100%;height:37px;display:block}fieldset{border:none;padding:0;margin:17px 0 8px}legend{font-size:14px;font-weight:600;margin:0 0 7px}fieldset label{white-space:nowrap;display:inline-block;padding:4px 9px 4px 0;font-size:14px}input{accent-color:#235c48}summary{cursor:pointer;width:fit-content;color:#265f4a;font-size:14px;padding:4px 0}details p{line-height:1.7;margin:4px 0}button{padding:9px 16px;background:#234f41;color:#fff;border:none;border-radius:7px;font:inherit;cursor:pointer}output{display:block;white-space:pre-wrap;line-height:1.65;margin-top:10px}@media(max-width:540px){section{padding:16px}.ab{grid-template-columns:1fr;gap:8px}main{padding-top:24px}}
</style><main><header><h1>中英文音色盲听</h1><p>先听真人说另一句话，再听 A 和 B 读同一句。按音色选出更像本人的版本。六题均可回放，音频已嵌入页面。</p></header>__CARDS__
<button type="button" id="feedback">整理我的听评</button><output id="response" aria-live="polite"></output></main>
<script>
document.addEventListener("play",e=>{if(e.target.tagName==="AUDIO"){for(const a of document.querySelectorAll("audio"))if(a!==e.target)a.pause()}},true);
document.getElementById("feedback").addEventListener("click",()=>{
 const lines=Array.from(document.querySelectorAll("section"),s=>{const q=s.querySelector("input:checked");return "第 "+s.dataset.trial+" 题　"+s.dataset.speaker+"　"+(q?q.value:"未选择")});
 document.getElementById("response").textContent=lines.join("\\n")
});
</script></html>"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("__CARDS__", content), encoding="utf8")
    print(f"Wrote {output} ({output.stat().st_size} bytes).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--en-dir", type=Path, default=EN_CANDIDATE)
    parser.add_argument(
        "--en-template",
        dest="candidate_template",
        default="{sp}_{sid}_output_energy_shape.wav",
    )
    parser.add_argument(
        "--en-name", dest="candidate_name", default="音素标注建档与频谱校正"
    )
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--output", type=Path, default=PAGE)
    run(**vars(parser.parse_args()))
