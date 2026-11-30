"""Build the offline EN-VOICE-01 listening page from verified Studio WAVs.

Run from the repository root:
python -m exp_20_pybot_larynx.clone.build_bdl_rms_enrollment_listen
"""

import base64
import hashlib
import io
import json
import random
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly


REPO = Path(__file__).resolve().parents[2]
SAMPLES = REPO / "exp_20_pybot_larynx" / "samples"
AUDIT = SAMPLES / "bdl_rms_route_audit"
OUTPUT = AUDIT / "listening_01"
PAGE = REPO.parent / "PyBotTTS-English-Voice-Listen.html"
SPEAKERS = ("bdl", "rms")
RATE = 24000
ROUND = "EN-VOICE-01"


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def read_pcm(path, expected=None):
    blob = path.read_bytes()
    if expected is not None and digest(blob) != expected:
        raise ValueError(f"Changed studio file: {path}")
    with wave.open(io.BytesIO(blob)) as audio:
        assert audio.getnchannels() == 1 and audio.getsampwidth() == 2
        rate = audio.getframerate()
        pcm = np.frombuffer(audio.readframes(audio.getnframes()), "<i2").astype(float) / 32768
    if expected is None:
        assert rate == 16000
        return resample_poly(pcm, 3, 2)
    assert rate == RATE
    return pcm


def active_rms(w):
    frames = w[:len(w) // 480 * 480].reshape(-1, 480)
    power = np.mean(frames ** 2, axis=1)
    assert np.isfinite(w).all() and power.max() > 0
    return np.sqrt(np.mean(power[power > power.max() * .001]))


def wav_bytes(pcm):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as audio:
        audio.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        audio.writeframes(np.asarray(pcm, dtype="<i2").tobytes())
    return buf.getvalue()


def uri(pcm):
    return "data:audio/wav;base64," + base64.b64encode(wav_bytes(pcm)).decode("ascii")


def stable_pick(ids, role):
    return min(ids, key=lambda sid: digest(f"enrollment-listen-01/{role}/{sid}".encode()))


def run():
    source = json.loads((SAMPLES / "bdl_rms_bilingual" / "manifest.json").read_text(encoding="utf8"))
    by_id = {(r["speaker"], r["sentence"]): r for r in source["items"]}
    report = json.loads((AUDIT / "partial_manifest.json").read_text(encoding="utf8"))
    checked = {(r["speaker"], r["sentence"], r["enroll"]): r for r in report["files"]}
    complete = set(report["complete_ids"])
    test = {sid for (sp, sid), row in by_id.items() if sp == "bdl" and row["split"] == "test"}

    def eligible(sid, shortest, longest):
        bdl, rms = (by_id[sp, sid] for sp in SPEAKERS)
        assert bdl["text"] == rms["text"] and bdl["split"] == rms["split"] == "test"
        return (5 <= len(bdl["text"].split()) <= 12
                and all(shortest <= row["duration_s"] <= longest for row in (bdl, rms)))

    # One from each ARCTIC prompt block. The selectors never open the score tables.
    sentences = [stable_pick([sid for sid in complete if sid.startswith(block) and eligible(sid, 1.8, 5)], "test")
                 for block in ("a", "b")]
    anchor_id = stable_pick([sid for sid in test - complete if eligible(sid, 1.5, 4.5)], "reference")
    enroll_text = {r["text"].casefold() for r in source["items"] if r["split"] == "enroll"}
    trial_text = [by_id["bdl", sid]["text"].casefold() for sid in [anchor_id, *sentences]]
    assert len(set(trial_text)) == 3 and not (set(trial_text) & enroll_text)

    audio = {}
    for sp in SPEAKERS:
        audio[sp, "ref"] = read_pcm(REPO / by_id[sp, anchor_id]["path"])
        for sid in sentences:
            for n in (3, 200):
                f = checked[sp, sid, n]
                wav = read_pcm(AUDIT / f["path"], expected=f["sha256"])
                assert len(wav) == f["samples"]
                audio[sp, sid, n] = wav
            assert checked[sp, sid, 3]["sha256"] != checked[sp, sid, 200]["sha256"]

    # One scalar per recording. Keep all headroom after matching active speech level.
    adjusted = {key: w / active_rms(w) for key, w in audio.items()}
    gain = min(10 ** (-21 / 20), .90 / max(np.max(np.abs(w)) for w in adjusted.values()))
    pcm = {key: np.round(w * gain * 32767).astype("<i2") for key, w in adjusted.items()}

    rng = random.Random(734916)
    first = [3, 200]
    rng.shuffle(first)
    trials, key_rows, playlist = [], [], []
    pause = np.zeros(round(.55 * RATE), dtype="<i2")
    between = np.zeros(round(1.25 * RATE), dtype="<i2")
    for speaker_no, sp in enumerate(SPEAKERS):
        for ix in ((0, 1) if speaker_no == 0 else (1, 0)):
            sid = sentences[ix]
            a, b = first if (ix + speaker_no) % 2 == 0 else reversed(first)
            trials.append(dict(speaker=sp.upper(), text=by_id[sp, sid]["text"], a=uri(pcm[sp, sid, a]),
                               b=uri(pcm[sp, sid, b])))
            key_rows.append(dict(trial=len(trials), speaker=sp, sentence=sid, A=a, B=b,
                                 sha256_A=checked[sp, sid, a]["sha256"], sha256_B=checked[sp, sid, b]["sha256"]))
            if playlist:
                playlist.append(between)
            playlist.extend((pcm[sp, "ref"], pause, pcm[sp, sid, a], pause, pcm[sp, sid, b]))
    anchors = {sp.upper(): dict(text=by_id[sp, anchor_id]["text"], url=uri(pcm[sp, "ref"])) for sp in SPEAKERS}
    template = Path(__file__).with_name("bdl_rms_enrollment_listen.html").read_text(encoding="utf8")
    assert template.count("__PAYLOAD__") == 1
    payload = json.dumps(dict(round=ROUND, anchors=anchors, trials=trials), ensure_ascii=False).replace("<", r"\u003c")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    PAGE.write_text(template.replace("__PAYLOAD__", payload), encoding="utf8")
    (OUTPUT / "EN-VOICE-01.wav").write_bytes(wav_bytes(np.concatenate(playlist)))
    key = dict(round=ROUND, eligible_complete_texts=len(complete), anchor=anchor_id, trials=key_rows,
               page_sha256=digest(PAGE.read_bytes()), active_rms_dbfs=float(20 * np.log10(gain)))
    (OUTPUT / "key.json").write_text(json.dumps(key, indent=2), encoding="utf8")
    print(f"{ROUND}: {len(trials)} pairs, {len(anchors)} real references, {PAGE}")


if __name__ == "__main__":
    run()
