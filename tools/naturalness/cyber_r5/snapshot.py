"""Small portable listening snapshot of the 14 December development run."""

from __future__ import annotations

import base64
import hashlib
import html
import json
import wave
import zipfile

from tools.naturalness.cyber_r3.common import CACHE, WORKSPACE

DEST = WORKSPACE / "Downloads" / "PyBotTTS-R5-20261214"
R3, R4, R5 = (CACHE / f"cyber_r{i}" for i in (3, 4, 5))
LABELS = {
    "soft": "轻声叙述",
    "clear": "清晰朗读",
    "lively": "明快对话",
    "low": "低声区",
    "exchange": "对读",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def select(root, arm, sp, uid):
    if arm == "F5_Direct":
        rows = read(root / "anchors_manifest.json")[arm]
    else:
        rows = read(root / "mf" / (arm + ".json"))
    (row,) = [r for r in rows if r["sp"] == sp and r["uid"] == uid]
    return row


def check(path, row):
    data = path.read_bytes()
    if digest(data) != row["sha256"]:
        raise ValueError(f"Hash mismatch at {path}")
    with wave.open(str(path), "rb") as f:
        if f.getparams()[:4] != (1, 3, 24000, row["frames"]):
            raise ValueError(f"Unexpected PCM format at {path}")
        pcm = f.readframes(f.getnframes())
        if len(pcm) != row["frames"] * 3 or not any(pcm):
            raise ValueError(f"Invalid audio at {path}")
    return data


HEAD = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>灯还亮着 · PyBot R5</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f7f3e9;color:#1a332f;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:960px;margin:auto;padding:28px 20px 54px}header{background:#173c35;color:#fffdf6;
border-radius:20px;padding:30px 7%}small{font:600 13px/1.6 system-ui;letter-spacing:.09em}
header small{color:#eac088}h1{font-size:clamp(34px,6vw,56px);line-height:1.1;margin:25px 0 17px;letter-spacing:.06em}
header p{color:#d8e3db;max-width:620px}nav{display:flex;flex-wrap:wrap;gap:20px}
a{color:#ffe0b4;text-decoration-color:#ad875b;text-underline-offset:5px}
section{display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(min(340px,100%),1fr))}
article{background:#fffefa;border:1px solid #dfdacf;border-radius:16px;padding:20px;min-width:0}
h2{font-size:24px;margin:36px 0 10px}h3{font-size:19px;margin:5px 0 12px}
p{margin:8px 0 16px;color:#49615c;white-space:pre-line}summary{cursor:pointer;color:#41625a;font-size:14px}
audio{width:100%;height:43px}article small{color:#8b5829}details{margin-top:7px}
article label{display:block;font-size:14px;font-weight:bold;margin:13px 0 3px}
footer{border-top:1px solid #d6d5cb;margin:30px 0;padding:14px 0;color:#546962;font-size:14px}
</style><main>
<header><small>PYBOT  /  R5　　2026.12.14</small><h1>灯还亮着</h1>
<p>先听两个人怎样接话，再用同一句台词比较声音。所有音频都在本页，可以断网播放。</p>
<nav><a href="#scene">四段对话</a><a href="#solo">单人朗读</a><a href="#color">同句四读</a><a href="#compare">克隆对照</a></nav></header>
"""


def build():
    parts = [HEAD]
    source = read(DEST / "native.json")
    assert len(source) == 14
    files = [DEST / "native.json"]
    table = []

    def add(path, row):
        data = check(path, row)
        files.append(path)
        b64 = base64.b64encode(data).decode()
        parts.append(f'<audio controls preload="none" src="data:audio/wav;base64,{b64}"></audio>')

    for start, end, name, title, intro in [
        (0, 4, "scene", "01　四段对话", "原生朗读与低声区交替发声。两个角色共用一个普通话发音库。"),
        (4, 10, "solo", "02　单人朗读", "留意重音、问句和停顿里的气息。"),
        (10, 14, "color", "03　同句四读", "等会儿，你的围巾还在我这儿呢。"),
    ]:
        parts.append(f'<h2 id="{name}">{title}</h2><p>{intro}</p><section>')
        for row in source[start:end]:
            label = LABELS[row["mode"]]
            title = label if start == 10 else row["title"]
            parts.append(
                f"<article><small>{row['frames'] / 24000:.1f} 秒　{label}</small><h3>{title}</h3>"
            )
            add(DEST / "audio" / row["file"], row)
            if start < 10:
                parts.append(
                    "<details><summary>查看台词</summary><p>" + html.escape(row["text"]) + "</p></details>"
                )
            parts.append("</article>")
        parts.append("</section>")
    parts.append(
        '<h2 id="compare">04　克隆对照</h2><p>每组使用同一句话与同一个目标声线。H11 和 H14 是实验样本，尚未接入桌面版。F5-TTS 仅供比较，使用已有音频。</p><section>'
    )
    for sp, uid in (
        ("welt", "f_102"),
        ("ssb0005", "f_105"),
        ("welt", "SSB02730217"),
        ("ssb0073", "SSB02730124"),
    ):
        dev = uid.startswith("SSB")
        rows = [(R4, ("dev10" if dev else "fresh12") + "_Clear", "R4 清晰度优先")]
        if dev:
            rows.append((R5 / "evening", "Tonight", "R5 当前接口"))
        rows.extend([(R5, "H11", "R5 候选 H11"), (R5, "H14", "R5 候选 H14")])
        if dev:
            rows.append((R3, "F5_Direct", "F5-TTS 参考"))
        text = None
        for root, arm, label in rows:
            row = select(root, arm, sp, uid)
            if text is None:
                text = row["text"]
                parts.append(f"<article><small>{sp}</small><h3>{html.escape(text)}</h3>")
            assert text == row["text"]
            blob = check(root / row["wav"], row)
            dest = DEST / "audio" / f"{sp}-{uid}-{arm}.wav"
            dest.write_bytes(blob)
            parts.append(f"<label>{label}</label>")
            add(dest, row)
            table.append(
                dict(
                    sp=sp,
                    uid=uid,
                    text=text,
                    file=dest.name,
                    variant=arm,
                    frames=row["frames"],
                    sha256=row["sha256"],
                )
            )
        parts.append("</article>")
    parts.append("""</section><footer>本地开发试听　·　24 kHz / PCM 24 位　·　克隆声线仍有电子感，候选可能损失部分音色。试听页不采集数据。</footer>
    </main><script>document.addEventListener('play',e=>{for(const t of document.querySelectorAll('audio'))if(t!==e.target)t.pause()},true)</script></html>""")
    page = DEST / "Start.html"
    page.write_text("".join(parts), encoding="utf-8")
    meta = DEST / "comparison.json"
    meta.write_text(json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8")
    files.append(meta)
    intro = DEST / "说明.txt"
    intro.write_text(
        "本地试听，请打开 Start.html。该文件可以单独复制，音频已内嵌。\n也可直接播放 audio 下的 WAV。01 至 04 为对话，05 至 10 为独白，11 至 14 为同句四读。\n克隆对照中的 H11 和 H14 是未集成的候选。F5-TTS 仅用作已有参考。\n",
        encoding="utf-8-sig",
    )
    files.extend((intro, page))
    portable = DEST.with_suffix(".zip")
    with zipfile.ZipFile(portable, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        for p in files:
            z.write(p, p.relative_to(DEST).as_posix())
    with zipfile.ZipFile(portable) as z:
        assert z.testzip() is None and len(z.infolist()) == len(files)
        assert all(z.read(p.relative_to(DEST).as_posix()) == p.read_bytes() for p in files)
    assert page.read_text(encoding="utf-8").count("<audio controls") == len(source) + len(table)
    print(len(source), "native,", len(table), "comparison WAVs. ZIP and hashes verified.", flush=True)


if __name__ == "__main__":
    build()
