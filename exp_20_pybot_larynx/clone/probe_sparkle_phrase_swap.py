"""Render the two previously judged endpoints and complementary phrase swaps.

Run from the repository root with
python -m exp_20_pybot_larynx.clone.probe_sparkle_phrase_swap
"""
import base64
from dataclasses import fields
import hashlib
import io
import json
from pathlib import Path
import random
import re
import wave

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, HOP, SR
from exp_20_pybot_larynx.clone import probe_sparkle_control_swap as swap
from exp_20_pybot_larynx.clone.probe_sparkle_excitation_factors import (
    LISTENING_HASH, PRIOR_PAGE, change_control, endpoint_check,
)
from pybot_webui.engine import encode_wav_bytes


UID = "s1_c"
OUTPUT = EXP_DIR / "samples" / "sparkle_phrase_listening"
PAGE = EXP_DIR.parents[1] / "PyBotTTS-Sparkle-Phrase-Listen.html"


def phrase_control(text, recorded, weight):
    mixed = text.copy()
    inside = (weight > 0) & (weight < 1)
    pure = weight == 1
    # Both carriers are continuously voiced at this phrase boundary. Keep the
    # mask binary everywhere and never interpolate through a zero-valued pitch.
    assert np.all(text.voiced[inside] & recorded.voiced[inside])
    for name in swap.MEASURED:
        getattr(mixed, name)[pure] = getattr(recorded, name)[pure]
    w = weight[inside]
    mixed.f0_hz[inside] = np.exp((1 - w) * np.log(text.f0_hz[inside]) + w * np.log(recorded.f0_hz[inside]))
    mixed.bap[inside] = (1 - w[:, None]) * text.bap[inside] + w[:, None] * recorded.bap[inside]
    for field in fields(text):
        data = getattr(mixed, field.name)
        if field.name in swap.MEASURED:
            assert np.array_equal(data[weight == 0], getattr(text, field.name)[weight == 0])
            assert np.array_equal(data[pure], getattr(recorded, field.name)[pure])
        else:
            assert np.array_equal(data, getattr(text, field.name))
    return mixed


def pcm_samples(blob):
    with wave.open(io.BytesIO(blob)) as reader:
        assert (reader.getframerate(), reader.getnchannels(), reader.getsampwidth()) == (SR, 1, 2)
        return np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2")


def uri(data):
    return "data:audio/wav;base64," + base64.b64encode(data).decode("ascii")


def run():
    clips = {c.uid: c for c in swap.load_clips(swap.DEMO / "sparkle_manifest.json")}
    clip = clips[UID]
    assert len({clips[k].source for k in (*swap.TRAIN, swap.ANCHOR, UID)}) == 5
    profile = swap.extract_clone_profile([swap._rms_norm(clips[k].wav) for k in swap.TRAIN],
                                         name="花火", profile_id="test_0")
    assets = (swap.AcousticKnowledgeStage7.load(swap.STAGE7_KNOWLEDGE_PATH), swap.load_base_speaker_profile(),
              swap.load_speaker_assets_v15()["glottal_bank"].coherent_phasor)
    ref, mapped, shape, settings, native = swap.prepare_controls(clip, profile, *assets)
    tts, spans, _, _ = swap.plan(clip, profile, *assets)
    assert [s.hanzi for s in spans] == list("尽管来找我")
    ir, it = swap.dtw_align_real_to_tts(ref.log_env, ref.voiced, tts.log_env, tts.voiced)
    positions = swap.path_positions(ir, it, len(ref.voiced))
    cut = int(np.searchsorted(positions, spans[2].start_fr))
    half_width = 8
    lo, hi = cut - half_width, cut + half_width
    assert 0 < lo < hi < len(ref.voiced) and np.all(ref.voiced[lo:hi + 1] & mapped.voiced[lo:hi + 1])
    ramp = np.clip((np.arange(len(ref.voiced)) - lo) / (hi - lo), 0, 1)
    tail = (1 - np.cos(np.pi * ramp)) / 2
    text = change_control("000", ref, mapped, shape)
    recorded = change_control("111", ref, mapped, shape)
    controls = {"text": text, "recorded": recorded, "prefix": phrase_control(text, recorded, 1 - tail),
                "suffix": phrase_control(text, recorded, tail)}
    waves = {k: swap.synthesize_larynx_v2(c, **settings) for k, c in controls.items()}
    for w in waves.values():
        assert len(w) == len(clip.wav) and np.isfinite(w).all() and np.max(np.abs(w)) > 0
    rt = text.copy()
    rt.log_env = ref.log_env.copy()
    calibration = swap.listen_levels(dict(native=native, real=clip.wav, RR=swap.synthesize_larynx_v2(ref, **settings),
                                          RT=swap.synthesize_larynx_v2(rt, **settings), **{k: waves[k] for k in ("text", "recorded")}))
    def active_rms(w):
        active = np.abs(w) > .01 * np.max(np.abs(w))
        return np.sqrt(np.mean(w[active] ** 2))

    checks, blobs = {}, {}
    historic = {}
    for value in re.findall(rb'data:audio/wav;base64,([A-Za-z0-9+/=]+)', PRIOR_PAGE.read_bytes()):
        blob = base64.b64decode(value, validate=True)
        historic[hashlib.sha256(blob).hexdigest()] = blob
    for name, key in (("text", "000"), ("recorded", "111")):
        digest = LISTENING_HASH[UID][key]
        checks[name] = endpoint_check(encode_wav_bytes(calibration[name]), digest)
        blobs[name] = historic[digest]
    for name in ("prefix", "suffix"):
        wav = waves[name] * (active_rms(calibration["text"]) / active_rms(waves[name]))
        assert np.max(np.abs(wav)) < .999
        blobs[name] = encode_wav_bytes(wav)
    assert len(set(blobs.values())) == 4
    order = list(controls)
    random.Random(942741).shuffle(order)
    anchor = encode_wav_bytes(swap._rms_norm(clips[swap.ANCHOR].wav, -21.5))
    assert hashlib.sha256(anchor).hexdigest() in historic
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # The fallback montage keeps all endpoint samples exactly as heard previously.
    silence = np.zeros(round(.65 * SR), dtype="<i2")
    joined = np.concatenate([a for k in order for a in (pcm_samples(blobs[k]), silence)][:-1])
    with wave.open(str(OUTPUT / "A-to-D.wav"), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SR)
        out.writeframes(joined.astype("<i2").tobytes())
    template = Path(__file__).with_name("sparkle_phrase_listen.html").read_text(encoding="utf8")
    assert template.count("__ANCHOR__") == template.count("__CLIPS__") == 1
    html = template.replace("__ANCHOR__", uri(anchor)).replace("__CLIPS__", json.dumps([uri(blobs[k]) for k in order]))
    PAGE.write_text(html, encoding="utf8")
    bounds = {k: float(np.abs(12 * np.diff(np.log2(c.f0_hz[lo:hi + 1]))).max()) for k, c in controls.items()}
    hard_steps = [float(abs(12 * np.log2(a.f0_hz[cut - 1] / b.f0_hz[cut]))) for a, b in ((text, recorded), (recorded, text))]
    assert max(bounds["prefix"], bounds["suffix"]) < min(hard_steps)
    result = dict(text=clip.text, uid=UID, seed=settings["seed"], public_order=order, historical_endpoints=checks,
                  estimated_cut_s=cut * HOP / SR, transition_s=[lo * HOP / SR, hi * HOP / SR],
                  max_adjacent_pitch_step_st=bounds, hard_switch_step_st=hard_steps, clip_samples=len(clip.wav),
                  pcm_peak={k: int(abs(pcm_samples(b).astype(int)).max()) for k, b in blobs.items()},
                  active_rms_dbfs={k: float(20 * np.log10(active_rms(pcm_samples(b).astype(float) / 32768))) for k, b in blobs.items()})
    (OUTPUT / "key.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8")
    print(f"{len(blobs)} trials, boundary at {result['estimated_cut_s']:.3f} seconds; endpoints {checks}")


if __name__ == "__main__":
    run()
