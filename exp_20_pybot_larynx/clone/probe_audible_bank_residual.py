"""Cancel the predictable part of a matched source-bank difference on held-out text."""

from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist, pdist

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.probe_arctic_label_bank import frame_features, interp_rows
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames, output_shape, score
from exp_20_pybot_larynx.clone.probe_feedback02_rms import features as event_features
from exp_20_pybot_larynx.clone.probe_sparkle_cross_text_identity import descriptor
from exp_20_pybot_larynx.clone.probe_timbre_coupling_contrast import coeff, vowel_vectors
from exp_20_pybot_larynx.clone.probe_timbre_coupling_exemplar import recordings
from exp_20_pybot_larynx.clone.probe_timbre_coupling_matched import (
    AcousticKnowledgeEnStage10, PhoneCapture, READERS, SAMPLES, capture_banks,
    data, load_json, lock_shape, paired_rms, real_centers, synthesize_larynx_v2,
    write_json, write_listening_wavs, _rms_norm,
)

OUT = SAMPLES / "audible_bank_residual"
MATCHED = SAMPLES / "timbre_coupling_matched"
PHASE = np.linspace(0, 1, 9)
MODES = ("base", "sym", "new")


def splits():
    selected = load_json(MATCHED / "training.json")["selected"]
    items = data.by_key(data.load_manifest())
    train = []
    for idx in np.linspace(0, len(selected) - 1, 40).round().astype(int):
        sid = selected[idx]["id"]
        train.append(dict(sentence=sid, text=items["bdl", sid]["text"]))
    test = load_json(SAMPLES / "timbre_coupling_exemplar/protocol.json")["rows"]
    legacy = load_json(SAMPLES / "arctic_fresh_texts/frozen_texts.json")["rows"]
    anchor = next(r for r in legacy if r["sentence"] == "b0312")
    return train, test, anchor


def fit(studio, banks, rows):
    tokens = defaultdict(list)
    for i, row in enumerate(rows):
        canonical, _, controls = capture_banks(studio, row, banks)
        spans = canonical["bdl"][3]
        for target in READERS:
            delta = controls["rms", target].log_env - controls["bdl", target].log_env
            delta -= delta.mean(1, keepdims=True)
            for j, span in enumerate(spans):
                context, duration = frame_features(spans, None, j)
                frames = delta[span.start:span.end]
                traj = interp_rows(frames, PHASE * (len(frames) - 1))
                tokens[target, context[0]].append((context[1:], duration, traj.astype(np.float32)))
        print("fit", i + 1, row["sentence"], flush=True)
    table = {}
    for key, examples in tokens.items():
        contexts, durations, trajectories = zip(*examples)
        table[key] = np.array(contexts), np.array(durations), np.stack(trajectories)
    return table


def correct(ctrl, spans, table, source, target, mode, anchor):
    # Only a single source control reaches this function at inference.
    if mode == "base" or (mode == "new" and source == anchor):
        return ctrl
    signed = (1 if source == "bdl" else -1) * (0.5 if mode == "sym" else 1)
    shift = np.zeros_like(ctrl.log_env)
    for i, sp in enumerate(spans):
        context, duration = frame_features(spans, None, i)
        observations = table.get((target, context[0]))
        if observations is None:
            continue
        cats, durations, vectors = observations
        distance = (cats != context[1:]).sum(1) * 0.85 + 0.5 * abs(durations - duration)
        indices = np.argsort(distance, kind="stable")[:12]
        weights = np.exp(-2 * (distance[indices] - distance[indices].min()))
        trajectory = np.average(vectors[indices], axis=0, weights=weights)
        shift[sp.start:sp.end] = interp_rows(trajectory, np.linspace(0, len(PHASE) - 1, sp.end - sp.start))
    smooth = gaussian_filter1d(shift, 0.8, axis=0, mode="nearest")
    donor = ctrl.copy()
    donor.log_env += signed * smooth
    return lock_shape(ctrl, donor)


def trial(studio, banks, table, item, centers, natural, save, *, anchors=None, directory=OUT):
    sid = item["sentence"]
    canonical, _, controls = capture_banks(studio, item, banks)
    perf, opts, _, spans = canonical["bdl"]
    length = len(perf.voiced)
    mask = np.zeros(length, bool)
    for sp in spans:
        mask[sp.start:sp.end] = True
    mask &= perf.voiced
    ref = {t: mel_frames(_rms_norm(data.active_region(natural[t, sid]), target_dbfs=-20), SR) for t in READERS}
    audio, mel, cells, vowels = {}, {}, {}, {}
    axis = centers["rms"] - centers["bdl"]
    if anchors is None:
        anchors = {target: target for target in READERS}
    for source in READERS:
        for target in READERS:
            ctrl = controls[source, target]
            for mode in MODES:
                tag = f"{mode}_{source}bank_{target}target"
                patch = correct(ctrl, spans, table, source, target, mode, anchors[target])
                wav = synthesize_larynx_v2(lock_shape(perf, patch), **opts)
                if mode == "new" and source == anchors[target]:
                    assert np.array_equal(wav, audio[f"base_{source}bank_{target}target"])
                audio[tag] = wav
                shape = output_shape(wav, length)
                voiced = shape[mask, :30]
                mel[mode, source, target] = (20 / np.log(10)) * (voiced - voiced.mean(1, keepdims=True))
                point = descriptor(wav).ravel()
                cells[tag] = dict(
                    gallery_rms=paired_rms(point, centers[target]),
                    axis=float((point - centers["bdl"]) @ axis / (axis @ axis)),
                    take_mel=score(ref[target], _rms_norm(data.active_region(wav), target_dbfs=-20)),
                )
                vowels[tag] = {p: x.tolist() for p, x in vowel_vectors(spans, mask, coeff(shape)).items()}
    if save:
        write_listening_wavs(directory, sid, {k: v for k, v in audio.items() if not k.startswith("sym_")})
    stats = {}
    for mode in MODES:
        for target in READERS:
            ca = [cells[f"{mode}_{s}bank_{target}target"] for s in READERS]
            prefix = f"{mode}_{target}_"
            stats[prefix + "bank_db"] = paired_rms(mel[mode, "bdl", target], mel[mode, "rms", target])
            for key in ("gallery_rms", "take_mel"):
                stats[prefix + key] = float(np.mean([c[key] for c in ca]))
        stats[mode + "_target_db"] = float(np.mean([
            paired_rms(mel[mode, s, "bdl"], mel[mode, s, "rms"]) for s in READERS
        ]))
        stats[mode + "_target_axis"] = float(np.mean([
            cells[f"{mode}_{s}bank_rmstarget"]["axis"] - cells[f"{mode}_{s}bank_bdltarget"]["axis"]
            for s in READERS
        ]))
    return dict(**item, cells=cells, stats=stats, vowels=vowels)


def summarize(rows, gallery):
    keys = rows[0]["stats"].keys()
    summary = {k: float(np.mean([row["stats"][k] for row in rows])) for k in keys}
    draws = np.random.default_rng(4433).integers(len(rows), size=(5000, len(rows)))
    changes = {}
    for k in keys:
        if not k.startswith("base_"):
            base = "base_" + k.split("_", 1)[1]
            ds = np.array([r["stats"][k] - r["stats"][base] for r in rows])
            changes[k] = dict(mean=float(ds.mean()), ci95=np.quantile(ds[draws].mean(1), [0.025, 0.975]).tolist(),
                              lower=int((ds < 0).sum()))
    vowels = {}
    for tag in rows[0]["vowels"]:
        target = tag.split("_")[-1][:3]
        cell = {}
        for phone, references in gallery.items():
            points = [r["vowels"][tag][phone] for r in rows if phone in r["vowels"][tag]]
            if min(len(points), len(references)) < 4:
                continue
            own = np.array(list(references.values()))[:, list(READERS).index(target)]
            spread = float(pdist(points).mean())
            natural_spread = float(pdist(own).mean())
            cell[phone] = dict(n=len(points), ref_n=len(own), spread_ratio=spread/natural_spread,
                               energy_to_own=float(2 * cdist(points, own).mean() - spread - natural_spread))
        vowels[tag] = dict(phones=cell, mean_spread_ratio=float(np.mean([c["spread_ratio"] for c in cell.values()])),
                           mean_energy_to_own=float(np.mean([c["energy_to_own"] for c in cell.values()])))
    bank_by_vowel = {}
    for mode in MODES:
        for t in READERS:
            by_phone = defaultdict(list)
            for row in rows:
                a, b = [row["vowels"][f"{mode}_{s}bank_{t}target"] for s in READERS]
                for ph in a.keys() & b.keys():
                    by_phone[ph].append(paired_rms(np.array(a[ph]), np.array(b[ph])))
            bank_by_vowel[f"{mode}_{t}"] = {
                ph: dict(n=len(values), cepstrum_rms=float(np.mean(values)))
                for ph, values in sorted(by_phone.items()) if len(values) >= 4
            }
    return dict(means=summary, changes=changes, vowel_spread=vowels, bank_by_vowel=bank_by_vowel)


def listening_checks(rows):
    checks = {}
    for item in rows:
        sid = item["sentence"]
        flux = {}
        for target in READERS:
            for source in READERS:
                for mode in ("base", "new"):
                    tag = f"{mode}_{source}bank_{target}target"
                    wave = data.read_wav_24k(OUT / f"{sid}_{tag}.wav")
                    flux[tag] = event_features(wave)
        for target in READERS:
            source = next(s for s in READERS if s != target)
            old, new = [flux[f"{mode}_{source}bank_{target}target"] for mode in ("base", "new")]
            active = np.minimum(old[1], new[1]) > 10 ** (-36 / 20)
            a, b = [np.asarray(jump[active]) for jump, _ in (old, new)]
            checks[f"{sid}_{source}bank_{target}target"] = dict(
                active_windows=int(active.sum()), base_p95_db=float(np.quantile(a, 0.95)),
                new_p95_db=float(np.quantile(b, 0.95)),
                maximum_local_increase_db=float(np.max(b - a)),
            )
    write_json(OUT / "listening_checks.json", dict(
        method="Exploratory waveform check on the exported excerpts. Centered 18-band log spectra, 20 ms windows, 10 ms difference, 2.5 ms steps, both above -36 dBFS. No calibrated threshold for a perceived artifact.",
        clips=checks))


def main():
    OUT.mkdir(exist_ok=True)
    train, test, anchor = splits()
    centers, gids, gtexts = real_centers()
    norm = lambda s: "".join(c for c in s.lower() if c.isalnum())
    all_eval = [anchor, *test]
    fit_texts = {norm(r["text"]) for r in train} | {norm(t) for t in gtexts}
    assert not {r["sentence"] for r in all_eval} & (gids | {r["sentence"] for r in train})
    assert not fit_texts & {norm(r["text"]) for r in all_eval}
    write_json(OUT / "protocol.json", dict(train=train, test=test, legacy_anchor=anchor,
               gallery=sorted(gids), carrier="All cells replay the BDL timing, source and frame energy.",
               model="40 uniformly spaced enrollment ids; signed RMS-minus-BDL filter trajectories per target and phone, nine phase samples. Smooth 12 closest context/duration examples, then 0.8-frame time Gaussian. No held-out audio or counterpart bank is queried to correct a new source.",
               modes=dict(base="matched uncorrected", sym="move each bank halfway toward other", new="same bank/target stays identical; other bank receives full predicted correction"),
               scoring="20 exemplar-frozen test transcripts; b0312 excluded from aggregate results. Whole-utterance centers use 40 independent texts per reader; vowel comparisons use recordings from a 20-text subset per reader, with coverage reported per vowel."))
    gallery = load_json(SAMPLES / "timbre_coupling_contrast/distribution_vectors.json")["gallery"]
    assert {sid for by_sid in gallery.values() for sid in by_sid} <= gids
    banks = {s: AcousticKnowledgeEnStage10.load(MATCHED / f"bank_{s}.npz") for s in READERS}
    studio = PhoneCapture()
    table = fit(studio, banks, train)
    # Natural same-text recordings are opened only after the correction is fitted.
    natural = recordings(all_eval)
    rows = []
    for i, row in enumerate(all_eval):
        result = trial(studio, banks, table, row, centers, natural, i <= 2)
        if i == 0:
            write_json(OUT / "anchor.json", result)
        else:
            rows.append(result)
            write_json(OUT / "metrics.json", rows)
        print("test", row["sentence"], result["stats"], flush=True)
    write_json(OUT / "summary.json", summarize(rows, gallery))
    listening_checks(all_eval[:3])


if __name__ == "__main__":
    main()
