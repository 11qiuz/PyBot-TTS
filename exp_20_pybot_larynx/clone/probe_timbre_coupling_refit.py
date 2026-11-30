"""Refit final phoneme-conditioned filter offsets on both English source banks.

All profiles and earlier production calibrations stay fixed. The extra layer is
the same size on LJ and SF and uses only each reader's enrollment utterances.
"""

from collections import defaultdict
import json
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.probe_arctic_label_bank import (
    LabelClockMismatch,
    match_labels,
    read_lab,
)
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import (
    mel_frames,
    output_shape,
    score,
    write_json,
)
from exp_20_pybot_larynx.clone.probe_buzz_oracle_ladder import Capture
from exp_20_pybot_larynx.clone.probe_english_envelope import (
    exchange_envelope,
    log_level,
)
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.clone.probe_timbre_coupling_native import (
    DB,
    READERS,
    SAMPLES,
    axis_position,
    lock_shape,
    mel_contour,
    paired_rms,
    real_centers,
)
from exp_20_pybot_larynx.clone.synthesize_arctic_phone import synthesize
from exp_20_pybot_larynx.crossling import en_stage10_renderer as english
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v5_eval.metrics import _mel_filterbank


OUT = SAMPLES / "timbre_coupling_refit"
BANKS = ("lj", "sf")
MEL_HZ = np.fft.rfftfreq(2048, 1 / SR)[_mel_filterbank(SR, 2048, 40).argmax(axis=1)]
SHRINK = 35


class SpanCapture(Capture):
    def synthesize_segment(self, *args, english_phone_transform, **kwargs):
        def capture(control, spans):
            self.spans = list(spans)
            return english_phone_transform(control, spans)

        return super().synthesize_segment(
            *args, english_phone_transform=capture, **kwargs
        )


def cells_for(studio, sf, text):
    cells = {}
    builder = english.build_en_stage10_control
    for bank in BANKS:

        def build(plans, pitch, voiced, knowledge, **settings):
            base, diag = builder(plans, pitch, voiced, knowledge, **settings)
            if bank == "sf":
                alternative, _ = builder(plans, pitch, voiced, sf, **settings)
                base = lock_shape(base, alternative)
            return base, diag

        for speaker in READERS:
            with patch.object(english, "build_en_stage10_control", build):
                synthesize(text, speaker, studio=studio)
            cells[bank, speaker] = studio.control, studio.options.copy(), studio.spans
    spans = cells["lj", "bdl"][2]
    assert all(sp == spans for _, _, sp in cells.values()), "phone boundary discrepancy"
    return cells, spans


def fit(studio, sf, ids, items):
    # Each real phone interval was labeled on its original untrimmed recording clock.
    values = defaultdict(lambda: defaultdict(list))
    training_rows = []
    for i, sid in enumerate(ids):
        recordings = {}
        try:
            for sp in READERS:
                wav = data.read_wav_24k(data.REPO / items[sp, sid]["path"])
                recordings[sp] = wav, read_lab(sp, sid, len(wav))
        except LabelClockMismatch:
            continue
        cells, spans = cells_for(studio, sf, items["bdl", sid]["text"])
        counts = {}
        for sp, (real, labs) in recordings.items():
            measured = measured_controls(real)
            truth = output_shape(real, len(measured.voiced))
            carrier, opts, _ = cells["lj", sp]
            base_mel = {}
            for bank in BANKS:
                waved = synthesize_larynx_v2(
                    lock_shape(carrier, cells[bank, sp][0]), **opts
                )
                base_mel[bank] = output_shape(waved, len(carrier.voiced))
            count = 0
            for a, b in match_labels(spans, labs):
                s = spans[a]
                low, high = labs[b][1:]
                if min(s.end - s.start, high - low) < 3:
                    continue
                ii = np.arange(s.start, s.end)
                phase = (ii - s.start + 0.5) / len(ii)
                jj = np.clip(
                    np.floor(low + phase * (high - low)).astype(int), 0, len(truth) - 1
                )
                valid = carrier.voiced[ii] & measured.voiced[jj]
                for knot in range(3):
                    use = valid & (np.minimum((phase * 3).astype(int), 2) == knot)
                    if not use.any():
                        continue
                    for bank in BANKS:
                        d = truth[jj[use]] - base_mel[bank][ii[use]]
                        values[bank, sp][s.phone, knot].append(d)
                    count += use.sum()
            counts[sp] = int(count)
        training_rows.append({"sid": sid, "frames": counts})
        if (i + 1) % 8 == 0:
            print("fit", i + 1, len(ids), flush=True)
    models = {}
    for key, groups in values.items():
        all_rows = np.concatenate([np.concatenate(group) for group in groups.values()])
        shared = all_rows.mean(0)
        table = {"*": shared}
        for phone, _ in groups:
            if phone in table:
                continue
            stack = []
            for k in range(3):
                rows = groups.get((phone, k), [])
                count = sum(map(len, rows))
                total = sum((x.sum(0) for x in rows), start=np.zeros_like(shared))
                stack.append((total + SHRINK * shared) / (count + SHRINK))
            table[phone] = np.stack(stack)
        models[key] = table
    return models, training_rows


def adjusted(carrier, ctrl, spans, model):
    source = lock_shape(carrier, ctrl)
    if model is None:
        return source
    gains = np.zeros((len(source.voiced), len(MEL_HZ)))
    used = np.zeros(len(gains), bool)
    for s in spans:
        ii = np.arange(s.start, s.end)
        if not len(ii):
            continue
        z = model.get(s.phone)
        if z is None:
            gains[ii] = model["*"]
        else:
            t = np.clip(3 * ((ii - s.start + 0.5) / len(ii)) - 0.5, 0, 2)
            lo = t.astype(int)
            gains[ii] = z[lo] + (t - lo)[:, None] * (z[np.minimum(lo + 1, 2)] - z[lo])
        used[ii] = True
    gains = gaussian_filter1d(np.clip(gains, -12 / DB, 12 / DB), 1, axis=0)
    freq = np.fft.rfftfreq(ctrl.n_fft, 1 / SR)
    taper = np.clip((7200.0 - freq) / 1000.0, 0.0, 1.0)
    correction = np.stack([np.interp(freq, MEL_HZ, row) for row in gains]) * taper
    new = exchange_envelope(source, source.log_env + correction, used & carrier.voiced)
    assert np.allclose(
        log_level(new.log_env), log_level(carrier.log_env), atol=1e-12, rtol=0
    )
    return new


def evaluate(studio, sf, models, row, centers):
    sid = row["sentence"]
    cells, spans = cells_for(studio, sf, row["text"])
    readings = {}
    for cr in READERS:
        carrier, opts, _ = cells["lj", cr]
        level = log_level(carrier.log_env).ravel()
        mask = carrier.voiced & (level > level.max() - 30 / DB)
        output = {}
        for bank in BANKS:
            for sp in READERS:
                ctrl = cells[bank, sp][0]
                for cal in ("old", *BANKS):
                    model = None if cal == "old" else models[cal, sp]
                    recontrol = adjusted(carrier, ctrl, spans, model)
                    wave = synthesize_larynx_v2(recontrol, **opts)
                    output[bank, sp, cal] = wave
        # Every test render is complete before the take's reference is opened for scoring.
        natural = {
            sp: data.active_region(
                data.read_wav_24k(
                    SAMPLES / f"arctic_fresh_texts/recordings/{sp}_{sid}.wav"
                )
            )
            for sp in READERS
        }
        mel = {k: mel_contour(wave, carrier, mask) for k, wave in output.items()}
        ref = {sp: mel_frames(natural[sp], SR) for sp in READERS}
        per = {}
        for bank in BANKS:
            for cal in ("old", *BANKS):
                axis = {
                    sp: axis_position(output[bank, sp, cal], centers) for sp in READERS
                }
                per[f"axis_{bank}_{cal}"] = axis["rms"] - axis["bdl"]
                per[f"target_mel_{bank}_{cal}"] = float(
                    np.mean(
                        [
                            score(ref[sp], data.active_region(output[bank, sp, cal]))
                            for sp in READERS
                        ]
                    )
                )
        for sp in READERS:
            for tag, c1, c2 in (
                ("old", "old", "old"),
                ("both_lj", "lj", "lj"),
                ("both_sf", "sf", "sf"),
                ("matched", "lj", "sf"),
            ):
                per[f"bank_change_{sp}_{tag}"] = paired_rms(
                    mel["lj", sp, c1], mel["sf", sp, c2]
                )
        readings[cr] = per
    stats = {
        k: float(np.mean([v[k] for v in readings.values()])) for k in readings["bdl"]
    }
    return {"sid": sid, "by_carrier": readings, "stats": stats}


def main():
    OUT.mkdir(exist_ok=True)
    items = data.by_key(data.load_manifest())
    gallery, gids, gtexts = real_centers()
    ids = list(
        np.random.default_rng(50159).permutation(data.load_split()["enroll_indices"])[
            :32
        ]
    )
    evaluation = json.loads(
        (SAMPLES / "arctic_fresh_texts/frozen_texts.json").read_text("utf8")
    )["rows"]
    evaluation_ids = {r["sentence"] for r in evaluation}
    fit_texts = {items["bdl", s]["text"].casefold().strip() for s in ids}
    assert set(ids).isdisjoint(gids | evaluation_ids)
    assert all(
        r["text"].casefold().strip() not in (fit_texts | gtexts) for r in evaluation
    )
    write_json(
        OUT / "protocol.json",
        {
            "enroll": ids,
            "heldout": [r["sentence"] for r in evaluation],
            "additional_layer": "32 same paired enrollment texts on each bank and target, 3 length-normalized phase bins by phone, 40 mel-band offsets, 35-frame shrinkage, cap +/-12 dB, fade to zero from 6200 to 7200 Hz, changes voiced phone frames only; target published phone alignments for fitting only. Keep all previous LJ-trained production parameters fixed. New fits supervise output-Mel differences on each reader's own fixed LJ carrier. Test all cells on both LJ carriers; no target take in synthesis.",
            "banks": "Same swap as probe_timbre_coupling_native. Old=off. Named calibration trained on the specified bank.",
        },
    )
    studio = SpanCapture()
    studio.ensure_ready()
    sf = english._get_sf_stage12_knowledge()
    models, training = fit(studio, sf, ids, items)
    write_json(OUT / "training.json", training)
    for (bank, sp), table in models.items():
        np.savez_compressed(OUT / f"{bank}_{sp}.npz", **table)
    rows = []
    for i, row in enumerate(evaluation):
        rows.append(evaluate(studio, sf, models, row, gallery))
        write_json(OUT / "rows.json", rows)
        print("test", i + 1, row["sentence"], flush=True)
    result = summarize(rows, len(training))
    write_json(OUT / "results.json", result)
    print(json.dumps(result["summary"], indent=2), flush=True)


def summarize(rows, n_train):
    values = {k: np.array([r["stats"][k] for r in rows]) for k in rows[0]["stats"]}
    contrasts = {
        "mel_benefit_of_matching_lj": values["target_mel_lj_sf"]
        - values["target_mel_lj_lj"],
        "mel_benefit_of_matching_sf": values["target_mel_sf_lj"]
        - values["target_mel_sf_sf"],
    }
    for sp in READERS:
        contrasts[f"bank_distance_drop_{sp}"] = (
            values[f"bank_change_{sp}_old"] - values[f"bank_change_{sp}_matched"]
        )
    draws = np.random.default_rng(95051).integers(0, len(rows), size=(10000, len(rows)))
    return {
        "matched_training_texts": n_train,
        "summary": {k: v.mean() for k, v in values.items()},
        "paired_by_text": {
            k: {
                "mean": v.mean(),
                "ci95": np.quantile(v[draws].mean(1), [0.025, 0.975]).tolist(),
                "positive": int((v > 0).sum()),
            }
            for k, v in contrasts.items()
        },
        "rows": rows,
    }


if __name__ == "__main__":
    main()
