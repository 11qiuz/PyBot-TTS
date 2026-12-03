"""Re-render the two previously heard personal-half voices for the hyena sentence."""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import HOP, SR
from . import probe_paired_timbre as run
from .probe_paired_timbre_contrast import trained


OUT = run.OUT.parent / "hyena_fix"
UID = "a0317"
SPEAKERS = ("bdl", "rms")


def old_path(speaker):
    return run.OUT / "contrast_test" / "wavs" / "personal_half_12" / speaker / f"{UID}.wav"


def target_events(carrier):
    events = [e for e in carrier.events if e.word_id.lower().endswith("_hyena")]
    if not events:
        raise ValueError("No word event for hyena")
    return [{"ipa": e.ipa, "stress": e.prosody_tag, "start": e.start_fr * HOP / SR,
             "end": e.end_fr * HOP / SR} for e in events]


def render(capture_before):
    split = json.loads((run.OUT / "protocol.json").read_text(encoding="utf8"))
    carrier = run.carrier_for(UID, split["texts"][UID])
    if not capture_before:
        from exp_20_pybot_larynx.multilingual.vowel_hiatus import (
            prepare_english_hiatus, preserve_english_hiatus,
        )
        carrier.native_control = prepare_english_hiatus(carrier.native_control, carrier.events)
        carrier.control = prepare_english_hiatus(carrier.control, carrier.events)
    model, donors = trained(split)
    info = {"text": split["texts"][UID], "seed": carrier.seed, "word": target_events(carrier),
            "source": "personal_half_12", "audio": {}}
    OUT.mkdir(parents=True, exist_ok=True)
    for speaker in SPEAKERS:
        profile, pool = run.enroll(speaker, split["ids"]["test_enroll"])
        baseline = run.p3c_baseline(carrier, profile)
        x = run.mel_shape(baseline)
        own = model.predict(x, model.describe(pool), baseline.voiced) - x
        common = np.mean([model.predict(x, donor, baseline.voiced) - x for donor in donors], axis=0)
        candidate = run.set_mel_shape(baseline, x + 0.5 * own - 0.5 * common)
        if not capture_before:
            candidate = preserve_english_hiatus(carrier.control, candidate, carrier.events)
        wav = run.render_locked(carrier, candidate)
        encoded = io.BytesIO()
        sf.write(encoded, wav, SR, format="WAV", subtype="PCM_16")
        data = encoded.getvalue()
        original = old_path(speaker).read_bytes()
        if capture_before:
            old_pcm, _ = sf.read(io.BytesIO(original), dtype="int16")
            now_pcm, _ = sf.read(io.BytesIO(data), dtype="int16")
            if old_pcm.shape != now_pcm.shape:
                raise ValueError(f"{speaker}: changed duration {old_pcm.shape} vs {now_pcm.shape}")
            error = np.abs(old_pcm.astype(float)-now_pcm)
            print(speaker, "maximum PCM difference", error.max(), "RMS", np.sqrt(np.mean(error**2)),
                  "different samples", np.count_nonzero(error), flush=True)
            if error.max() > 1 or np.sqrt(np.mean(error**2)) > 0.1:
                raise ValueError(f"The original render was not reproduced for {speaker}")
        else:
            if original == data:
                raise ValueError(f"Re-rendered {speaker} is still identical to the frozen audio")
            (OUT / f"{speaker}_after.wav").write_bytes(data)
        info["audio"][speaker] = hashlib.sha256(data).hexdigest()
    path = OUT / ("before.json" if capture_before else "after.json")
    run.write_json(path, info)
    return info


def player(path, events=None):
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    button = ""
    if events:
        start, end = events[0]["start"], events[-1]["end"]
        button = f'<button data-start="{start}" data-end="{end}">只听 hyena</button>'
    return f'<audio controls preload="metadata" src="data:audio/wav;base64,{encoded}"></audio>{button}'


def write_page(before, after):
    rows = []
    for s in SPEAKERS:
        c0 = run.OUT / "test" / "wavs" / "c0" / s / f"{UID}.wav"
        cells = (player(run.audio_path(s, UID)), player(c0), player(old_path(s), before["word"]),
                 player(OUT / f"{s}_after.wav", after["word"]))
        rows.append(f"<tr><th scope='row'>{s.upper()}</th>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>hyena · 发音对照</title>
<style>body{font:16px system-ui,sans-serif;max-width:960px;margin:48px auto;padding:0 16px;color:#242a28;background:#fcfbf8}
h1{font-size:1.7rem}p{font-size:1.15rem}section{overflow:auto}table{width:100%;border-collapse:collapse}
th,td{text-align:left;padding:14px 8px;border-bottom:1px solid #c8cdc9;vertical-align:top}
audio{width:100%;min-width:160px;max-width:275px}button{display:block;margin-top:6px;color:#285d48;
background:#eaf4ea;border:1px solid #a9c7b0;border-radius:6px;padding:5px 10px;cursor:pointer}</style>
<h1>hyena 发音对照</h1><p>TEXT</p>
<section><table><thead><tr><th>说话人</th><th>真人原录</th><th>本人 C0</th><th>原版</th><th>修正版</th></tr></thead>
<tbody>ROWS</tbody></table></section><script>
const tracks=[...document.querySelectorAll('audio')];
tracks.forEach(a=>{a.addEventListener('play',()=>tracks.filter(b=>a!==b).forEach(b=>b.pause()));
a.addEventListener('timeupdate',()=>{if(a.dataset.end&&a.currentTime>=Number(a.dataset.end)){a.pause();delete a.dataset.end;}});
a.addEventListener('pointerdown',()=>delete a.dataset.end);});
document.querySelectorAll('button').forEach(b=>b.onclick=()=>{const a=b.previousElementSibling;
a.currentTime=Number(b.dataset.start);a.dataset.end=b.dataset.end;a.play();});
</script></html>"""
    (OUT / "hyena.html").write_text(page.replace("TEXT", html.escape(before["text"])).replace("ROWS", "".join(rows)),
                                    encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-before", action="store_true", help="Verify archived audio before a frontend edit.")
    args = parser.parse_args()
    info = render(args.capture_before)
    if not args.capture_before:
        before = json.loads((OUT / "before.json").read_text(encoding="utf8"))
        write_page(before, info)


if __name__ == "__main__":
    main()
