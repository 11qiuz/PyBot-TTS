"""Build the offline, level-matched C0 envelope listening trials."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from html import escape
import json
from pathlib import Path

from exp_20_pybot_larynx.clone.build_english_buzz_page import data_uri, excerpt, player

LABELS = {
    "c0": "完整的真人参数重合成",
    "mix25": "换入 25% 的 V8 包络",
    "mix50": "换入 50% 的 V8 包络",
    "mix75": "换入 75% 的 V8 包络",
    "mix100": "换入全部匹配的 V8 包络",
    "full_one": "每处元音用一个完整谱形",
    "full_three": "每处元音用三个完整谱形",
    "cep_three": "每处元音用三个时点，每点保留 24 个倒谱系数",
    "cep64_three": "每处元音用三个时点，每点保留 64 个倒谱系数",
    "lsf_frames": "每 5 毫秒用 24 个线谱频率表示",
    "lsf_three": "每处元音用三个时点，每点保留 24 个线谱频率",
    "v8": "当前 V8 文字合成",
    "state": "根据实际发出的元音做额外包络修正",
    "half": "三点元音包络的文字预测版",
    "oracle": "把同句真人的三点包络放进 V8",
}


@dataclass(frozen=True)
class Trial:
    title: str
    uid: str
    a: str
    b: str


FIRST_TRIALS = (
    Trial("RMS · 包络替换", "rms_0007", "c0", "mix50"),
    Trial("BDL · 包络替换", "bdl_0007", "mix75", "mix25"),
    Trial("RMS · 三点元音包络", "rms_0007", "cep64_three", "c0"),
    Trial("RMS · 压缩时间和频谱", "rms_0007", "c0", "lsf_three"),
)
MORE_TRIALS = (
    Trial("RMS · 替换幅度对照一", "rms_0007", "mix25", "c0"),
    Trial("RMS · 替换幅度对照二", "rms_0007", "mix25", "mix50"),
    Trial("RMS · 替换幅度对照三", "rms_0007", "mix75", "mix50"),
    Trial("RMS · 替换幅度对照四", "rms_0007", "mix75", "mix100"),
    Trial("BDL · 幅度更大的替换", "bdl_0007", "mix100", "mix75"),
    Trial("BDL · 压缩元音包络", "bdl_0007", "c0", "lsf_three"),
    Trial("RMS · 只压缩时间点", "rms_0007", "full_three", "c0"),
    Trial("BDL · 一个和三个时点", "bdl_0007", "full_three", "full_one"),
    Trial("RMS · 逐帧和三个时点", "rms_0007", "lsf_three", "lsf_frames"),
    Trial("BDL · 两种频谱表示", "bdl_0007", "cep_three", "lsf_three"),
    Trial("CLB · 压缩元音包络", "clb_0019", "lsf_three", "c0"),
    Trial("LJSpeech · 压缩元音包络", "LJ050-0014", "c0", "lsf_three"),
)


def wav_uri(folder, uid, name):
    return data_uri((folder / f"{uid}_{name}.wav").read_bytes())


def choices(prompt, key, options=(("A", "A"), ("B", "B"), ("same", "差不多"))):
    buttons = "".join(
        f'<label><input type="radio" name="{key}" value="{value}"> {text}</label>' for value, text in options
    )
    return f'<fieldset><legend>{prompt}</legend><div class="options">{buttons}</div></fieldset>'


def trial_markup(
    trial,
    row,
    folder,
    voice_uri,
    ordinal,
    *,
    acceptance=False,
    labels=LABELS,
    reading=False,
    identity_only=False,
    lang="en",
    reference_label=None,
):
    focus = row.get("focus")
    parts = []
    for label, kind in (("A", trial.a), ("B", trial.b)):
        full = wav_uri(folder, trial.uid, kind)
        local = f'data-local="{excerpt(folder, trial.uid, kind, focus["times"])}"' if focus else ""
        parts.append(player(label, full, local))
    title = escape(trial.title)
    modes = ""
    if focus:
        label = escape(focus["label"] if "label" in focus else f"/{focus['ipa']}/ 附近")
        modes = f"""
    <div class="modes" role="group" aria-label="试听范围">
      <button type="button" data-mode="full" aria-pressed="true">整句</button>
      <button type="button" data-mode="local" aria-pressed="false">{label}，重复三遍</button>
    </div>"""
    acceptance_markup = ""
    if acceptance:
        options = (
            ("both", "两段都能接受"),
            ("a_only", "只有 A 能接受"),
            ("b_only", "只有 B 能接受"),
            ("neither", "两段都有问题"),
            ("unsure", "拿不准"),
        )
        acceptance_markup = "\n  " + choices("两段整体听起来能接受吗？", f"accept-{ordinal}", options)
    if identity_only:
        label = reference_label or "听同一句真人原声"
        voice_ref = f'<details class="voice" open><summary>{escape(label)}</summary>'
        vote = choices("哪段听起来更像同一个人？", f"voice-{ordinal}")
    else:
        voice_ref = '<details class="voice"><summary>听音色参考（同一个人说另一句话）</summary>'
        vote = choices("哪段更像参考里的声音？", f"voice-{ordinal}")
        vote += "\n    " + choices("哪段电流感更明显？", f"buzz-{ordinal}")
        if reading:
            vote += "\n    " + choices("哪段读法更自然？", f"reading-{ordinal}")
    return f"""
<article class="trial" data-title="{title}" data-index="{ordinal}">
  <h3>{title}</h3>
  <p class="transcript" lang="{escape(lang)}">{escape(row["text"])}</p>
  {voice_ref}
    {player("参考", voice_uri)}
  </details>
  <div class="pair">{modes}
    {"".join(parts)}
    <button class="sequence" type="button">依次听 A、B</button>
  </div>
  <div class="votes">
    {vote}
  </div>{acceptance_markup}
  <details class="answer"><summary>揭晓版本</summary>
    <p>A 是{escape(labels[trial.a])}。B 是{escape(labels[trial.b])}。</p>
  </details>
</article>"""


def build(folder, dest, *, prior_dir=None):
    report = json.loads((folder / "c0_vowel_controls.json").read_text("utf-8"))
    rows = {row["id"]: row for row in report["rows"]}
    core = []
    other = []
    for index, trial in enumerate((*FIRST_TRIALS, *MORE_TRIALS), 1):
        row = rows[trial.uid]
        html = trial_markup(trial, row, folder, wav_uri(folder, trial.uid, "voice"), index)
        (core if index <= len(FIRST_TRIALS) else other).append(html)

    if prior_dir:
        prior = json.loads((prior_dir / "vowel_state.json").read_text("utf-8"))["rows"]
        row = next(row for row in prior if row["speaker"] == "rms").copy()
        uid = row["id"]
        row["focus"] = json.loads((prior_dir / f"{uid}_focus.json").read_text("utf-8"))
        trial = Trial("RMS · 上轮文字合成对照", uid, "state", "v8")
        other.append(
            trial_markup(trial, row, prior_dir, wav_uri(folder, "rms_0007", "voice"), len(core + other) + 1)
        )

    dest.write_text(render_page(core, other), encoding="utf-8")


def render_page(
    core,
    other,
    *,
    title="英语包络盲听",
    intro="先听前四组。每组 A、B 的文字和整句音量相同。试着分辨音色和电流感，听着差不多也可以记录。",
    core_label="四组首选试听",
    more_label="展开更多对照",
    acceptance=False,
):
    acceptance_script = ""
    if acceptance:
        acceptance_script = (
            """    const grade = trial.querySelector('input[name="accept-' + trial.dataset.index + '"]:checked');\n"""
            """    if (grade) parts.push("整体 " + grade.closest("label").textContent.trim());\n"""
        )
    return (
        TEMPLATE.replace("<!--title-->", escape(title))
        .replace("<!--intro-->", escape(intro))
        .replace("<!--core-label-->", escape(core_label))
        .replace("<!--more-label-->", escape(more_label))
        .replace("<!--acceptance-script-->", acceptance_script)
        .replace("<!--core-->", "\n".join(core))
        .replace("<!--extra-->", "\n".join(other))
    )


TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PyBotTTS · <!--title--></title>
<style>
:root {color-scheme:light; --paper:#f5f7ef; --ink:#162a2b; --muted:#486063; --line:#cbd9d2; --accent:#045d50; --card:white}
* {box-sizing:border-box}
body {margin:0; color:var(--ink); background:var(--paper); font:16px/1.65 "Source Sans 3","Microsoft YaHei",system-ui,sans-serif}
main {max-width:780px; margin:auto; padding:clamp(20px,5vw,48px) 18px}
header {margin-bottom:1.35rem}
h1,h2,h3,p {margin:0}
h1 {font-size:clamp(1.85rem,5vw,3.1rem); letter-spacing:-.035em; line-height:1.2; margin-bottom:.6rem}
header p, .transcript, .answer p, #copy-status {color:var(--muted)}
h2 {font-size:1.34rem}
h3 {font-size:1.18rem}
.trial,.record {background:var(--card); border:1px solid var(--line); border-radius:12px; padding:clamp(14px,3vw,23px); margin:.85rem 0}
.transcript {font:italic 1.15rem/1.48 Georgia,serif; margin:.25rem 0 .65rem}
summary {color:var(--accent); cursor:pointer}
.voice,.pair {margin:.65rem 0}
.pair {border-top:1px solid var(--line); padding:.55rem 0 .2rem}
.player {display:grid; grid-template-columns:2.3em minmax(0,1fr); align-items:center; gap:5px; margin:.3rem 0}
.player span {font-weight:700}
audio {width:100%; min-width:0; height:36px}
.modes,.options {display:flex; flex-wrap:wrap; gap:.35rem .55rem}
button,.options label {font:inherit; color:var(--accent); padding:.24rem .68rem; border:1px solid #a6bdb1; border-radius:9px; background:white; cursor:pointer}
button[aria-pressed="true"] {background:var(--accent); color:white; border-color:var(--accent)}
button:focus-visible,summary:focus-visible,input:focus-visible,textarea:focus-visible {outline:3px solid #cd8d33; outline-offset:2px}
fieldset {padding:0; margin:0; border:0; min-width:0}
legend {font-weight:650; margin-bottom:.22rem}
.votes {display:grid; gap:.7rem; grid-template-columns:repeat(auto-fit,minmax(min(100%,230px),1fr)); margin:.9rem 0}
.options label {padding:.12rem .48rem; color:var(--ink)}
input {margin-left:0; accent-color:var(--accent)}
.answer p {margin-top:.35rem}
.record textarea {display:block; width:100%; margin:.6rem 0; padding:.45rem; border:1px solid var(--line); border-radius:8px; font:inherit; min-height:5.5em}
.more {margin:1.25rem 0}
.more > summary {font-size:1.13rem; font-weight:650}
</style>
</head>
<body>
<main>
<header>
  <h1><!--title--></h1>
  <p><!--intro--></p>
</header>
<section aria-label="<!--core-label-->"><!--core--></section>
<details class="more"><summary><!--more-label--></summary><!--extra--></details>
<section class="record">
  <h2><label for="feedback">试听记录</label></h2>
  <textarea id="feedback" readonly placeholder="选择 A、B 或差不多后，记录会出现在这里。"></textarea>
  <button type="button" id="copy">复制记录</button>
  <span id="copy-status" role="status"></span>
</section>
</main>
<script>
const audios = Array.from(document.querySelectorAll("audio"));
let sequence = null;

function stopSequence() {
  if (!sequence) return;
  sequence.button.textContent = "依次听 A、B";
  sequence = null;
}

function pauseOthers(current) {
  for (const audio of audios) if (audio !== current && !audio.paused) audio.pause();
}

function playStep(playback, index) {
  if (sequence !== playback) return;
  const audio = playback.pair[index];
  playback.current = audio;
  audio.currentTime = 0;
  pauseOthers(audio);
  audio.play().catch(() => {
    if (sequence === playback && playback.current === audio) stopSequence();
  });
}

for (const audio of audios) {
  audio.addEventListener("play", () => {
    if (sequence && sequence.current !== audio) stopSequence();
    pauseOthers(audio);
  });
}

for (const group of document.querySelectorAll(".pair")) {
  const pair = Array.from(group.querySelectorAll("audio"));
  const modes = Array.from(group.querySelectorAll("[data-mode]"));
  const button = group.querySelector(".sequence");
  pair.forEach(audio => { audio.dataset.full = audio.getAttribute("src"); });
  for (const mode of modes) {
    mode.addEventListener("click", () => {
      if (mode.getAttribute("aria-pressed") === "true") return;
      pauseOthers(null);
      stopSequence();
      modes.forEach(option => option.setAttribute("aria-pressed", String(option === mode)));
      pair.forEach(audio => {
        audio.src = audio.dataset[mode.dataset.mode];
        audio.load();
      });
    });
  }
  button.addEventListener("click", () => {
    if (sequence && sequence.button === button) {
      sequence.current.pause();
      stopSequence();
      return;
    }
    stopSequence();
    sequence = {button, pair};
    button.textContent = "停止连播";
    playStep(sequence, 0);
  });
  pair[0].addEventListener("ended", () => {
    const playback = sequence;
    if (playback && playback.button === button && playback.current === pair[0]) {
      setTimeout(() => playStep(playback, 1), 250);
    }
  });
  pair[1].addEventListener("ended", () => {
    if (sequence && sequence.button === button && sequence.current === pair[1]) stopSequence();
  });
}

const feedback = document.querySelector("#feedback");
const copyStatus = document.querySelector("#copy-status");

function updateRecord() {
  const lines = [];
  for (const trial of document.querySelectorAll(".trial")) {
    const parts = [];
    for (const [key, question] of [["voice", "音色更像"], ["buzz", "电流感更重"], ["reading", "读法更自然"]]) {
      const answer = trial.querySelector('input[name="' + key + '-' + trial.dataset.index + '"]:checked');
      if (answer) parts.push(question + " " + (answer.value === "same" ? "差不多" : answer.value));
    }
<!--acceptance-script-->    if (parts.length) lines.push(trial.dataset.title + "　" + parts.join("，"));
  }
  feedback.value = lines.join("\\n");
  copyStatus.textContent = "";
}

document.addEventListener("change", updateRecord);
window.addEventListener("pageshow", updateRecord);
document.querySelector("#copy").addEventListener("click", async () => {
  if (!feedback.value) return;
  try {
    await navigator.clipboard.writeText(feedback.value);
    copyStatus.textContent = "已复制";
  } catch {
    feedback.focus();
    feedback.select();
    copyStatus.textContent = "已选中记录，可以直接复制。";
  }
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--prior-dir", type=Path)
    build(**vars(parser.parse_args()))
