"""Create a portable, labeled listening page from M14 experiment WAVs."""

from __future__ import annotations

import argparse
import base64
from html import escape
from io import BytesIO
import json
from pathlib import Path

import soundfile as sf

from .m14_data import AUDITION_IDS
from .m14_probe import OUT


LABELS = {
    "real": "真人原录", "c0": "C0 同句重合成", "m12": "M12", "candidate": "M14 试验版",
    "clock": "只换时长和停顿", "shape": "换谱形", "level": "换强弱", "shape_level": "换谱形＋强弱",
    "pitch": "换音高＋清浊", "bap": "换六带非周期性", "shape_level_bap": "换谱形＋强弱＋非周期性",
    "c0_m12": "C0 控制＋M12 发声设置", "c0_roundtrip": "C0 时钟往返",
    "five": "真人谱形压成五段＋真人强弱", "edge": "仅换音内边缘谱形", "core": "仅换音内中段谱形",
    "cep64": "真人逐帧 64 项倒谱＋真人强弱", "oracle_dp": "现有候选择优＋真人强弱",
}
PRIMARY = ("real", "c0", "m12", "clock", "shape", "level", "shape_level", "pitch", "bap")
SECONDARY = ("shape_level_bap", "c0_m12", "c0_roundtrip", "cep64", "five", "oracle_dp", "edge", "core")
PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{color-scheme:dark;--bg:#12191c;--card:#1c272a;--line:#3a4a4d;--ink:#eef3f1;--muted:#b3c5c3;--mint:#a8ead6}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 "Microsoft YaHei",system-ui,sans-serif}
main{max-width:1040px;margin:auto;padding:36px 24px 64px}header{padding:0 0 18px}
h1{margin:0 0 8px;font-size:clamp(28px,5vw,45px);line-height:1.15;letter-spacing:-.035em}p{margin:0}
.intro,.source,.help{color:var(--muted)}article{margin:18px 0;padding:22px;border:1px solid var(--line);border-radius:15px;background:var(--card)}
.source{font-size:13px}h2{font-size:clamp(18px,3vw,22px);font-weight:650;margin:0 0 10px}
button,select,input{color:var(--ink);background:var(--bg);border:1px solid var(--line);border-radius:7px;font:inherit;padding:5px 9px}
button{cursor:pointer}button:hover{border-color:var(--mint)}button[aria-pressed=true],.export{background:var(--mint);color:#142623;border-color:var(--mint)}
.buttons,.controls,.notes{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:8px 0}
.audio{display:block;width:min(100%,530px);margin:12px 0;height:40px}.status{min-height:1.2em;color:#ffd0a8}
details{margin:8px 0 12px}summary{cursor:pointer;color:var(--muted)}label{font-size:14px;vertical-align:middle}
.notes input{width:min(100%,410px);flex:1 1 245px}.notes select{max-width:100%}.loop{max-width:100%}
:focus-visible{outline:2px solid var(--mint);outline-offset:2px}
@media(max-width:570px){main{padding:24px 12px 48px}article{padding:15px}button,select{font-size:14px}.notes input{flex-basis:100%}}
</style>
</head>
<body><main>
<header><h1>__TITLE__</h1><p class="intro">__INTRO__</p></header>
<button class="export" id="export" type="button">导出试听记录</button>
<div id="cases"></div>
</main>
<script id="experiment" type="application/json">__DATA__</script>
<script>
const data = JSON.parse(document.querySelector('#experiment').textContent);
const frameSeconds = 0.005;
const storageKey = 'PyBotTTS:M14:' + data.phase + ':' + data.cases.map(c => c.key).join(',');
let records = {};
try { records = JSON.parse(localStorage.getItem(storageKey) || '{}'); } catch {}

function node(tag, value, className) {
  const el = document.createElement(tag);
  if (value !== undefined) el.textContent = value;
  if (className) el.className = className;
  return el;
}
function select(options, className) {
  const result = node('select', undefined, className);
  for (const [value, label] of options) result.add(new Option(label, value));
  return result;
}
function save() {
  try { localStorage.setItem(storageKey, JSON.stringify(records)); } catch {}
}
function mapTime(seconds, from, to, item) {
  if (from === to || !item.timeline.length) return seconds;
  const n = item.duration;
  const points = [[0, 0], ...item.timeline.flatMap(phone => [0, 1].map(i =>
    [phone[from][i] * frameSeconds, phone[to][i] * frameSeconds])), [n[from], n[to]]];
  for (let i = 1; i < points.length; i++) {
    const [a, x] = points[i - 1], [b, y] = points[i];
    if (seconds <= b && b > a) return x + (y - x) * (Math.max(a, seconds) - a) / (b - a);
  }
  return n[to];
}
let activePlayer;
for (const item of data.cases) {
  const card = node('article');
  const language = item.lang === 'zh' ? '普通话' : '英语';
  card.append(node('p', language + ' · ' + item.speaker + ' · ' + item.uid, 'source'));
  const heading = node('h2', item.text);
  heading.lang = item.lang === 'zh' ? 'zh-CN' : 'en';
  card.append(heading);
  const buttons = new Map();
  const player = node('audio', undefined, 'audio');
  player.controls = true;
  player.preload = 'none';
  let loopTimer;
  const status = node('p', '', 'status');
  status.setAttribute('role', 'status');
  const saved = records[item.key] ??= {winner: '', acceptance: {}, notes: ''};
  const acceptance = select([['', '可接受？'], ['yes', '可接受'], ['unsure', '拿不准'], ['no', '有明显合成感']]);
  acceptance.setAttribute('aria-label', '当前版本是否可接受');
  let current = item.primary.includes('m12') ? 'm12' : item.primary[0];
  let loaded = false;
  let pending = 0;
  let request = 0;
  const options = item.timeline.map((entry, i) => [String(i), (i + 1) + ' · ' + entry.ipa]);
  const loop = select([['', '循环某个音'], ...options], 'loop');
  loop.setAttribute('aria-label', '选择循环播放的音');

  function loopRange() {
    if (loop.value === '') return null;
    const span = item.timeline[Number(loop.value)][item.clock[current]];
    return [Math.max(0, span[0] * frameSeconds - .065), Math.min(item.duration[item.clock[current]], span[1] * frameSeconds + .065)];
  }
  function repeatPhone() {
    const range = loopRange();
    if (range && player.currentTime >= range[1]) player.currentTime = range[0];
  }
  function choose(name, play, first = false) {
    if (loaded && name === current && !first) {
      if (player.paused) player.play().catch(() => status.textContent = '可以使用播放器的播放键。');
      return;
    }
    const source = loaded ? player.currentTime : pending;
    pending = mapTime(source, item.clock[current], item.clock[name], item);
    current = name;
    loaded = false;
    const id = ++request;
    player.pause();
    player.onloadedmetadata = () => {
      if (id !== request) return;
      loaded = true;
      const limits = loopRange();
      if (limits && (pending < limits[0] || pending >= limits[1])) pending = limits[0];
      player.currentTime = Math.max(0, Math.min(player.duration - .003, pending));
      if (play) player.play().catch(() => status.textContent = '可以使用播放器的播放键。');
    };
    player.src = 'data:audio/flac;base64,' + item.audio[name];
    player.preload = 'metadata';
    player.load();
    status.textContent = '';
    for (const [key, button] of buttons) button.setAttribute('aria-pressed', String(key === name));
    acceptance.value = saved.acceptance[name] || '';
  }
  function row(names) {
    const controls = node('div', undefined, 'buttons');
    for (const name of names) {
      const button = node('button', data.labels[name]);
      button.type = 'button';
      button.dataset.variant = name;
      button.addEventListener('click', () => choose(name, true));
      controls.append(button);
      buttons.set(name, button);
    }
    return controls;
  }
  card.append(row(item.primary), player, status);
  player.addEventListener('play', () => {
    if (activePlayer && activePlayer !== player) activePlayer.pause();
    activePlayer = player;
    clearInterval(loopTimer);
    loopTimer = setInterval(repeatPhone, 25);
  });
  player.addEventListener('pause', () => clearInterval(loopTimer));
  player.addEventListener('ended', () => {
    clearInterval(loopTimer);
    const range = loopRange();
    if (range) { player.currentTime = range[0]; player.play().catch(() => {}); }
  });
  player.addEventListener('error', () => status.textContent = '这段音频无法播放。');
  loop.addEventListener('change', () => {
    const range = loopRange();
    if (range && loaded) player.currentTime = range[0];
  });
  if (item.secondary.length) {
    const detail = node('details');
    detail.append(node('summary', '更多对照'), row(item.secondary));
    card.append(detail);
  }
  const notes = node('div', undefined, 'notes');
  const winnerNames = data.phase === 'locked' ? ['m12', 'candidate'] : item.primary.filter(n => !['real', 'c0'].includes(n));
  const winner = select([['', '哪版最自然？'], ...winnerNames.map(n => [n, data.labels[n]]), ['tie', '差不多']]);
  winner.setAttribute('aria-label', '自然度判断');
  winner.value = saved.winner || '';
  winner.addEventListener('change', () => { saved.winner = winner.value; save(); });
  acceptance.addEventListener('change', () => { saved.acceptance[current] = acceptance.value; save(); });
  const note = node('input');
  note.placeholder = '哪个字出戏、读错或变了音色';
  note.setAttribute('aria-label', note.placeholder);
  note.value = saved.notes || '';
  note.addEventListener('input', () => { saved.notes = note.value; save(); });
  if (options.length) notes.append(loop);
  notes.append(winner, acceptance, note);
  card.append(notes);
  document.querySelector('#cases').append(card);
  choose(current, false, true);
}
document.querySelector('#export').addEventListener('click', () => {
  const payload = {experiment: 'PyBotTTS M14', phase: data.phase, cases: records};
  const url = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], {type: 'application/json'}));
  const link = node('a');
  link.href = url;
  link.download = 'pybottts-m14-' + data.phase + '-listening.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
</script></body></html>
"""


def flac_data(path):
    wav, sr = sf.read(path, dtype="int16")
    stream = BytesIO()
    sf.write(stream, wav, sr, format="FLAC", subtype="PCM_16")
    return base64.b64encode(stream.getvalue()).decode("ascii")


def build(phase, source, out):
    paths = sorted((source / "rows").glob("*.json"))
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    if phase == "dev":
        by_uid = {r["uid"]: r for r in rows}
        rows = [by_uid[uid] for uid in AUDITION_IDS]
        title = "PyBotTTS 自然度诊断"
        intro = "四条平读。先听原录、C0 和 M12。后续对照沿用真人时长，分别换入不同的真人控制。"
    else:
        rows.sort(key=lambda r: (r["lang"] != "zh", r["speaker"], r["uid"]))
        if len(rows) != 40:
            raise ValueError("Expected all 40 locked texts")
        title = "PyBotTTS 新句对照"
        intro = "每种语言 20 条。标出 M12 与 M14 哪个更像人在自然说话。原录和 C0 可以随时作参照。"

    cases = []
    for row in rows:
        names = set(row["wav_samples"])
        primary = PRIMARY if phase == "dev" else ("real", "c0", "m12", "candidate")
        secondary = [key for key in SECONDARY if key in names] if phase == "dev" else []
        for key in primary:
            if key not in names:
                raise ValueError(f"{row['key']}: missing {key}")
        wav_dir = source / "wavs" / row["key"]
        cases.append({
            **{k: row[k] for k in ("key", "uid", "text", "lang", "speaker", "timeline")},
            "primary": primary, "secondary": secondary,
            "clock": {name: "m12" if name in ("m12", "candidate") else "real" for name in (*primary, *secondary)},
            "duration": {name: row["wav_samples"][name] / 24000 for name in ("m12", "real")},
            "audio": {name: flac_data(wav_dir / f"{name}.wav") for name in (*primary, *secondary)},
        })
    payload = json.dumps({"phase": phase, "labels": LABELS, "cases": cases}, ensure_ascii=False).replace("<", r"\u003c")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(PAGE.replace("__TITLE__", escape(title)).replace("__INTRO__", escape(intro)).replace("__DATA__", payload), encoding="utf-8")
    print(f"{out} ({out.stat().st_size:,} bytes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dev", "locked"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.phase, args.source or (OUT / args.phase), args.out)


if __name__ == "__main__":
    main()
