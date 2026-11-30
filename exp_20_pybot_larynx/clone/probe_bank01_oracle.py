"""Locate the missing same-take spectral cues in the two BANK-01 identity trials."""

import numpy as np
from scipy.ndimage import distance_transform_edt

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import probe_audible_bank_residual as prior
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import assert_matched
from exp_20_pybot_larynx.clone.probe_english_envelope import exchange_envelope
from exp_20_pybot_larynx.clone.probe_timbre_coupling_cross import aligned_carriers
from exp_20_pybot_larynx.clone.probe_timbre_coupling_native import mel_contour
from exp_20_pybot_larynx.clone.render_bilingual_id import render_c0
from exp_20_pybot_larynx.crossling.en_articulation import VOWEL_IPAS


OUT = prior.SAMPLES / "bank01_oracle"
TRANSFER = prior.SAMPLES / "audible_bank_transfer"


def measured_region(control, measured, mask):
    # Taper inside each edit, preserving every frame outside its named region.
    distance = distance_transform_edt(np.pad(mask, 1))[1:-1]
    weight = 0.5 - 0.5 * np.cos(np.pi * np.minimum(distance / 3, 1))
    shape = control.log_env + weight[:, None] * (measured.log_env - control.log_env)
    result = exchange_envelope(control, shape, mask)
    assert_matched(control, result, mask)
    return result


def compare_targets(versions, masks):
    # All synthetic comparisons run on the same clock, energy and excitation.
    result = {}
    for name in ("candidate", "vowels", "other_voiced", "all_voiced"):
        diff = versions["rms"][name] - versions["bdl"][name]
        ref = versions["rms"]["all_voiced"] - versions["bdl"]["all_voiced"]
        areas = {}
        for tag, mask in masks.items():
            x, y = diff[mask].ravel(), ref[mask].ravel()
            areas[tag] = dict(
                difference_db=float(np.sqrt(np.mean(x ** 2))),
                same_clock_reference_difference_db=float(np.sqrt(np.mean(y ** 2))),
                cosine_to_same_clock_reference=float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))),
            )
        result[name] = areas
    return result


def run_sentence(studio, banks, calibration, item, takes, centers):
    sid = item["sentence"]
    canonical, _, controls = prior.capture_banks(studio, item, banks)
    performance, options, clip, spans = canonical["bdl"]
    natural = {s: prior._rms_norm(prior.data.active_region(takes[s, sid]), target_dbfs=-20)
               for s in prior.READERS}
    real_controls, common, active = aligned_carriers(clip, performance, natural)
    phone = np.zeros(len(common), bool)
    vowel = np.zeros_like(phone)
    for span in spans:
        phone[span.start:span.end] = True
        if span.phone in VOWEL_IPAS:
            vowel[span.start:span.end] = True
    voiced = phone & performance.voiced
    valid = voiced & common
    masks = {"vowels": valid & vowel, "other_voiced": valid & ~vowel, "all_voiced": valid}
    coverage = dict(voiced_phone=int(voiced.sum()), voiced_vowel=int((voiced & vowel).sum()),
                    voiced_nonvowel=int((voiced & ~vowel).sum()),
                    active_phone=int((phone & active).sum()),
                    active_voiced_phone=int((voiced & active).sum()),
                    active_unvoiced_phone=int((phone & ~voiced & active).sum()),
                    common_voiced_phone=int(valid.sum()), common_unvoiced_phone=int((phone & common & ~voiced).sum()),
                    **{name: int(mask.sum()) for name, mask in masks.items()})
    scores, shapes, verified = {}, {}, {}
    axis = centers["rms"] - centers["bdl"]
    for target in prior.READERS:
        corrected = prior.correct(controls["rms", target], spans, calibration, "rms", target, "new", "bdl")
        control = prior.lock_shape(performance, corrected)
        variants = {"candidate": control}
        variants.update({name: measured_region(control, real_controls[target], mask) for name, mask in masks.items()})
        audio = {name: prior.synthesize_larynx_v2(ctrl, **options) for name, ctrl in variants.items()}
        if (sid, target) in (("b0303", "bdl"), ("b0368", "rms")):
            prefix = prior.OUT if sid == "b0303" else TRANSFER
            user_clip = prior.data.read_wav_24k(prefix / f"{sid}_new_rmsbank_{target}target.wav")
            x, y = audio["candidate"].astype(float), user_clip.astype(float)
            gain = (x @ y) / (x @ x)
            discrepancy = float(np.sqrt(np.mean((x * gain - y) ** 2)))
            assert len(x) == len(y) and discrepancy < 1 / 32768
            verified[target] = dict(samples=len(x), gain_to_export=float(gain), replay_rms_residual=discrepancy)
        audio["recorded"] = natural[target]
        audio["c0"] = render_c0(natural[target], int(options["seed"]))
        prior.write_listening_wavs(OUT, f"{sid}_{target}", audio)
        complete = measured_region(control, real_controls[target], phone & common)
        audio["all_active"] = prior.synthesize_larynx_v2(complete, **options)
        shapes[target] = {name: mel_contour(audio[name], control, np.ones_like(valid)) for name in variants}
        ref = prior.mel_frames(natural[target], SR)
        scores[target] = {}
        for name, wav in audio.items():
            point = prior.descriptor(wav).ravel()
            row = dict(
                own_gallery=float(prior.paired_rms(point, centers[target])),
                axis=float((point - centers["bdl"]) @ axis / (axis @ axis)),
                original_take_mel=prior.score(ref, prior._rms_norm(prior.data.active_region(wav), target_dbfs=-20)),
            )
            if name in variants:
                row["same_clock_difference_to_all_voiced_db"] = {
                    part: prior.paired_rms(shapes[target][name][mask], shapes[target]["all_voiced"][mask])
                    for part, mask in masks.items()
                }
            scores[target][name] = row
    return dict(**item, coverage_frames=coverage, scores=scores, original_bank_trial_check=verified,
                matched_target_contrasts=compare_targets(shapes, masks))


def main():
    OUT.mkdir(exist_ok=True)
    fit, pool, _ = prior.splits()
    more = prior.load_json(TRANSFER / "protocol.json")
    assert more["anchors"] == {"bdl": "bdl", "rms": "bdl"}
    items = [next(r for r in pool if r["sentence"] == "b0303"),
             next(r for r in more["rows"] if r["sentence"] == "b0368")]
    centers, gallery, _ = prior.real_centers()
    assert not {r["sentence"] for r in items} & gallery
    banks = {s: prior.AcousticKnowledgeEnStage10.load(prior.MATCHED / f"bank_{s}.npz") for s in prior.READERS}
    studio = prior.PhoneCapture()
    calibration = prior.fit(studio, banks, fit)
    takes = prior.recordings(items)
    rows = [run_sentence(studio, banks, calibration, r, takes, centers) for r in items]
    prior.write_json(OUT / "results.json", dict(
        protocol="BANK-01 selected two sentences after listener feedback. Common BDL performance, RMS source bank, BDL development-chosen anchor, both enrolled targets for both sentences. The target's measured same-take envelope is time-aligned by DTW. All four synthetic versions keep each frame's envelope power, F0, articulation clock, excitation controls, rendering options and seed. Common active and voicing-consistent alignment for the two original speakers restricts the edit to in-phone voiced frames. For partial and complete substitutions, each contiguous edit has shape weights 0.25, 0.75, 1.0 moving inward; no envelope change outside mask. C0 and original use their own native timing and source. Same-take edits use information unavailable from text. Whole-utterance descriptor distances to 40 unrelated texts per speaker and DTW-Mel are acoustic measurements only; this two-take audit has no population inference.",
        all_active="Numerical upper-bound comparison includes every common active voiced or unvoiced phone frame. Both bounding source frames in each original must have voicing equal to the carrier. Only measured filter shape is changed. Masks and carrier are shared with the all_voiced condition.",
        frame_ms=5, rows=rows))


if __name__ == "__main__":
    main()
