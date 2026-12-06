"""Measure the effect of true vowel shape, pitch and energy on the same recorded clock."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_english_envelope import log_level
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave

from .m14_probe import put_on_clock, seed_for
from .m14_ruler import decode
from .m15_lj import align, analyze, load_aligner, save_wave, speech_file
from .m15_lj_data import write_json
from .m15_lj_model import base_control, render
from .m16_check import quality
from .m16_spectral_model import contexts, set_shape
from .m16_study import pcm_distance
from .m17_study import OUT, freeze


MODES = ("clock", "vowel_shape", "vowel_pitch", "vowel_level", "vowel_all", "voiced_shape",
         "full_shape", "full_envelope", "full_source", "full_f0_voicing", "full_bap", "c0", "human")


def taper(mask):
    support = distance_transform_edt(np.r_[False, mask, False])[1:-1]
    return np.clip((support-1.) / 3., 0., 1.)


def variations(base, ref, spans, phones):
    speech = np.zeros(len(ref.voiced), dtype=bool)
    vowel = speech.copy()
    for a, b in spans:
        speech[a:b] = True
    for _, entry in contexts(phones):
        a, b = spans[entry.phone]
        vowel[a:b] = True
    both_voiced = base.voiced & ref.voiced & (base.f0_hz > 0.) & (ref.f0_hz > 0.)
    local = vowel & both_voiced
    voiced = speech & both_voiced
    weights = taper(local)
    if not np.any(weights):
        raise ValueError("No jointly voiced vowel frames for M17 parameter replacement")
    shape = base.copy()
    shape.log_env = set_shape(base.log_env, ref.log_env, weights)
    whole_shape = base.copy()
    whole_shape.log_env = set_shape(base.log_env, ref.log_env, taper(voiced))
    pitch = base.copy()
    ratio = ref.f0_hz[local] / base.f0_hz[local]
    pitch.f0_hz[local] *= np.exp(weights[local] * np.log(ratio))
    level = base.copy()
    dlevel = log_level(ref.log_env)[:, 0] - log_level(base.log_env)[:, 0]
    delta = (dlevel - np.median(dlevel[local])) * weights
    level.log_env += delta[:, None]
    corrected = shape.copy()
    corrected.log_env += delta[:, None]
    corrected.f0_hz = pitch.f0_hz.copy()
    full_shape = base.copy()
    full_shape.log_env = set_shape(base.log_env, ref.log_env, np.ones(len(ref.voiced)))
    full_envelope = base.copy()
    full_envelope.log_env = ref.log_env.copy()
    full_source = ref.copy()
    full_source.log_env = base.log_env.copy()
    f0_voicing = base.copy()
    f0_voicing.f0_hz = ref.f0_hz.copy()
    f0_voicing.voiced = ref.voiced.copy()
    aperiodicity = base.copy()
    aperiodicity.bap = ref.bap.copy()
    return {"clock": base, "vowel_shape": shape, "vowel_pitch": pitch, "vowel_level": level,
            "vowel_all": corrected, "voiced_shape": whole_shape, "full_shape": full_shape,
            "full_envelope": full_envelope, "full_source": full_source, "full_f0_voicing": f0_voicing,
            "full_bap": aperiodicity, "c0": ref}, int(local.sum()), int(voiced.sum())


def run(root=OUT):
    out = root / "reference_control"
    split = freeze(root)
    # Its two length strata and their original frozen order determine this diagnostic sample.
    cases = split["heldout"][:4] + split["heldout"][12:16]
    aligner = load_aligner()
    rows = []
    for case in cases:
        uid = case["id"]
        seed = seed_for(uid)
        phones, spans, base, subharm = base_control(case["text"], seed)
        original = decode(speech_file(uid))
        ref = analyze(original)
        ref_spans = align(aligner, original, ref, phones)
        on_clock = put_on_clock(base, spans, ref, ref_spans)
        controls, vowels, voiced = variations(on_clock, ref, ref_spans, phones)
        directory = out / "wavs" / uid
        for name, ctrl in controls.items():
            wave = render(ctrl, seed, subharm)
            if len(wave) != len(original):
                raise ValueError("M17 reference control changed the target sample count")
            save_wave(directory / f"{name}.wav", wave)
        save_wave(directory / "human.wav", original)
        mel = mel_frames(visible_wave(original), SR)
        rows.append({**case, "matched_vowel_frames": vowels, "matched_voiced_frames": voiced,
                     "db": {name: pcm_distance(mel, directory / f"{name}.wav") for name in controls}})
    write_json(out / "result.json", {"scope": "First four texts per length stratum; same recorded clock; reference parameters in diagnostic modes.",
                                    "rows": rows})
    quality(out, modes=MODES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=OUT, type=Path)
    run(parser.parse_args().out)
