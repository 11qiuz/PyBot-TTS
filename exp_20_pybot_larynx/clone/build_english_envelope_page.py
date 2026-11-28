"""Build a self-contained V8 listening page from frozen English experiment outputs."""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path

from exp_20_pybot_larynx.clone.build_english_buzz_page import data_uri, excerpt, player

NAMES = {
    "v8": "当前 V8",
    "oracle": "按真人参数重合成",
    "oracle_v8_shape": "真人参数换入 V8 的包络形状",
    "v8_real_shape": "V8 换入真人的包络形状",
    "rule_v8": "当前 V8",
    "rule_phone": "每个元音固定一条修正曲线",
    "context": "按元音的起、中、尾和前后音生成包络修正",
    "state": "根据 V8 在这一次生成的元音频谱估计修正量",
    "oracle_one": "从这一处元音的真人录音取一条平均修正曲线",
    "oracle_three": "从同一处真人元音取三个时点的修正曲线",
}


def audio(folder, uid, kind, label, focus=None):
    extra = f'data-local="{excerpt(folder, uid, kind, focus["times"])}"' if focus else ""
    return player(label, data_uri((folder / f"{uid}_{kind}.wav").read_bytes()), extra)


def pair(folder, uid, heading, tracks, focus=None):
    choices = list(zip(("A", "B"), tracks))
    players = "".join(audio(folder, uid, name, label, focus) for label, name in choices)
    meaning = "。".join(f"{label} 是{NAMES[name]}" for label, name in choices)
    modes = ""
    if focus:
        ipa = escape(focus["ipa"])
        modes = (
            '<div class="audition-modes" role="group" aria-label="试听范围">'
            '<button type="button" data-mode="full" aria-pressed="true">整句</button>'
            f'<button type="button" data-mode="local" aria-pressed="false">/ {ipa} / 附近，重复三遍</button></div>'
        )
    return (
        f'<div class="pair"><h3>{escape(heading)}</h3>{modes}{players}'
        '<button class="sequence" type="button">依次听 A、B</button><details><summary>揭晓顺序</summary>'
        f"<p>{meaning}。</p></details></div>"
    )


def reference(folder, uid, name):
    return "<details><summary>听真人原声</summary>" + audio(folder, uid, name, "原声") + "</details>"


def words(row):
    return '<p class="line" lang="en">' + escape(row["text"]) + "</p>"


def card(title, content, *, opened=False):
    if opened:
        return f"<section><h2>{escape(title)}</h2>{content}</section>"
    return f'<details class="card"><summary>{escape(title)}</summary>{content}</details>'


def rows_by_id(folder, filename):
    data = json.loads((folder / filename).read_text("utf-8"))
    return {r["id"]: r for r in data["rows"]}


def build(folder, dest, motion_dir=None, state_dir=None):
    swaps = rows_by_id(folder, "envelope_swaps.json")
    static = rows_by_id(folder, "vowel_rules.json")
    content = []
    if state_dir:
        state = rows_by_id(state_dir, "vowel_state.json")
        for sp, order in (("rms", ("v8", "state")), ("bdl", ("state", "v8")), ("aew", ("state", "v8"))):
            row = next(r for r in state.values() if r["speaker"] == sp)
            uid = row["id"]
            focus = json.loads((state_dir / f"{uid}_focus.json").read_text("utf-8"))
            body = words(row) + pair(state_dir, uid, "两版都从文字合成", order, focus)
            body += reference(state_dir, uid, "reference")
            label = {
                "rms": "RMS · 新句试听",
                "bdl": "BDL · 同一句话",
                "aew": "AEW · 规则训练时未用过的说话人",
            }[sp]
            content.append(card(label, body, opened=sp == "rms"))
    if motion_dir:
        motion = rows_by_id(motion_dir, "vowel_motion.json")
        for uid, order in (("rms_0005", ("context", "v8")), ("bdl_0017", ("v8", "context"))):
            focus = json.loads((motion_dir / f"{uid}_focus.json").read_text("utf-8"))
            body = words(motion[uid]) + pair(motion_dir, uid, "两版都从文字合成", order, focus)
            body += reference(motion_dir, uid, "reference")
            if uid == "rms_0005":
                body += (
                    "<details><summary>听同一处元音的单点、三点对照</summary>"
                    '<p class="note">以下两段用到这句真人录音，对比同一元音内部变化的作用。</p>'
                    + pair(motion_dir, uid, "保留 V8 的音高和时长", ("oracle_three", "oracle_one"), focus)
                    + "</details>"
                )
            content.append(
                card(
                    motion[uid]["speaker"].upper() + " · 三段元音规则",
                    body,
                    opened=(uid == "rms_0005" and not state_dir),
                )
            )
    for uid in ("rms_0007", "bdl_0007"):
        first = uid == "rms_0007"
        on_original = ("oracle_v8_shape", "oracle") if first else ("oracle", "oracle_v8_shape")
        on_v8 = ("v8", "v8_real_shape") if first else ("v8_real_shape", "v8")
        body = words(swaps[uid]) + pair(folder, uid, "沿用真人的音高和节奏", on_original)
        body += pair(folder, uid, "沿用 V8 的音高和节奏", on_v8) + reference(folder, uid, "real")
        content.append(
            card(
                swaps[uid]["speaker"].upper() + " · 包络互换",
                body,
                opened=first and not (motion_dir or state_dir),
            )
        )
    uid = "rms_0023"
    body = (
        words(static[uid])
        + pair(folder, uid, "整句对照", ("rule_phone", "rule_v8"))
        + reference(folder, uid, "rule_reference")
    )
    content.append(card("RMS · 上轮固定元音曲线", body))
    if motion_dir or state_dir:
        title = "英语元音包络试听"
        intro = "先听 RMS 的新句。A、B 的音高、时长和整句音量一致。可以留意持续元音里的电流感，以及两版的单词是否同样清楚。"
    else:
        title = "英语包络互换"
        intro = "先听 RMS 第一组。每组两段的音高、时长和声门设置相同，整句音量已配平。"
    dest.write_text(
        TEMPLATE.replace("<!--title-->", title)
        .replace("<!--intro-->", intro)
        .replace("<!--body-->", "\n".join(content)),
        encoding="utf-8",
    )


TEMPLATE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>PyBotTTS · <!--title--></title>
<style>
:root{color-scheme:light;--ink:#172e32;--soft:#485e60;--line:#ccd6d1;--teal:#075f54}
*{box-sizing:border-box}body{margin:0;background:#f6f7f1;color:var(--ink);font:16px/1.65 "Source Sans 3","Microsoft YaHei",system-ui,sans-serif}
main{max-width:760px;margin:auto;padding:clamp(20px,5vw,52px) 18px}h1,h2,h3,p{margin:0}
h1{font-size:clamp(1.85rem,5vw,2.8rem);letter-spacing:-.025em;line-height:1.2}
h2{font-size:1.3rem}h3{font-size:1.02rem;margin:.2rem 0 .6rem}
header p,.note,details p{color:var(--soft)}header p{margin:.65rem 0 1.3rem}
section,.card{padding:clamp(16px,3vw,24px);margin:.9rem 0;background:white;border:1px solid var(--line);border-radius:12px}
section{border-top:4px solid var(--teal)}.line{font:italic 1.15rem/1.5 Georgia,serif;margin:.4rem 0 .8rem}
.pair{border-top:1px solid var(--line);padding:.8rem 0}.player{display:grid;grid-template-columns:2.2em minmax(0,1fr);align-items:center;gap:4px;margin:6px 0}
.player span{font-weight:650}audio{width:100%;height:37px}details{margin:.6rem 0 0}summary{cursor:pointer;color:var(--teal)}
.card>summary{font-weight:650}.note{margin:.5rem 0}button{cursor:pointer;font:inherit;font-size:.9rem;color:var(--teal);background:white;border:1px solid #a7bdb6;border-radius:24px;padding:.3rem .8rem;margin-top:.35rem}
.audition-modes{display:flex;gap:.4rem;flex-wrap:wrap;margin:.25rem 0 .75rem}
.audition-modes button[aria-pressed=true]{color:white;background:var(--teal);border-color:var(--teal)}
button:focus-visible,summary:focus-visible{outline:3px solid #c58d2a;outline-offset:3px}
</style></head><body><main><header><h1><!--title--></h1><p><!--intro--></p></header>
<!--body--></main><script>
const players = Array.from(document.querySelectorAll('audio'));
let sequence = null;
let token = 0;

function clearSequence() {
  token++;
  if (sequence) sequence.button.textContent = '依次听 A、B';
  sequence = null;
}

function pauseOthers(current) {
  for (const player of players) {
    if (player !== current && !player.paused) player.pause();
  }
}

function playStep(index) {
  const active = sequence;
  if (!active) return;
  active.index = index;
  const player = active.pair[index];
  player.currentTime = 0;
  pauseOthers(player);
  player.play().catch(() => {
    if (sequence === active) clearSequence();
  });
}

for (const player of players) {
  player.addEventListener('play', () => {
    pauseOthers(player);
    if (sequence && sequence.pair[sequence.index] !== player) clearSequence();
  });
}

for (const group of document.querySelectorAll('.pair')) {
  const pair = Array.from(group.querySelectorAll('audio'));
  const button = group.querySelector('.sequence');
  const modes = Array.from(group.querySelectorAll('[data-mode]'));
  if (modes.length) {
    pair.forEach(player => { player.dataset.full = player.getAttribute('src'); });
    for (const mode of modes) {
      mode.addEventListener('click', () => {
        if (mode.getAttribute('aria-pressed') === 'true') return;
        clearSequence();
        pauseOthers(null);
        modes.forEach(b => b.setAttribute('aria-pressed', String(b === mode)));
        pair.forEach(p => { p.src = p.dataset[mode.dataset.mode]; p.load(); });
      });
    }
  }
  button.addEventListener('click', () => {
    if (sequence && sequence.button === button) {
      sequence.pair[sequence.index].pause();
      clearSequence();
      return;
    }
    clearSequence();
    sequence = {pair, button, index: 0};
    button.textContent = '停止连播';
    playStep(0);
  });
  pair.forEach((player, index) => {
    player.addEventListener('ended', () => {
      if (!sequence || sequence.pair !== pair || sequence.index !== index) return;
      if (index === 1) {
        clearSequence();
        return;
      }
      const expected = token;
      setTimeout(() => { if (expected === token) playStep(1); }, 280);
    });
  });
}
</script></body></html>"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--motion-dir", type=Path)
    parser.add_argument("--state-dir", type=Path)
    build(**vars(parser.parse_args()))
