"""Check BANK-01 against held-out human references by phone class and spectral feature."""
from collections import defaultdict

import numpy as np
from scipy.fft import dct

from exp_20_pybot_larynx import HOP
from exp_20_pybot_larynx.clone.probe_arctic_label_bank import category, read_lab
from exp_20_pybot_larynx.clone.probe_timbre_coupling_contrast import BAND_MASK
from exp_20_pybot_larynx.clone.probe_audible_bank_residual import (
    MATCHED, PhoneCapture, READERS, SAMPLES, data, load_json, output_shape, write_json,
)
from exp_20_pybot_larynx.clone.probe_timbre_coupling_matched import VOWEL_IPAS, synthesize
from exp_20_pybot_larynx.clone.probe_timbre_coupling_bank import alignment_features, measured_controls, _dtw_align_path
from exp_20_pybot_larynx.clone.probe_timbre_coupling_exemplar import recordings

OUT = SAMPLES / "bank01_feedback" / "diagnostic"
VOWELS = {category(p) for p in VOWEL_IPAS}
CLASSES = {"vowels": VOWELS, "sonorant_consonants": set("mnlŋɹrwj"),
           "voiceless_fricatives": set("fsʃθh")}
MODES = ("shape", "motion", "tilt")
LISTEN = {"b0303": ("audible_bank_residual", "bdl"), "b0368": ("audible_bank_transfer", "rms")}


def measure(wave, spans):
    # C1 captures the broad tilt, C2 to C13 characterize narrower spectral contours.
    shape = output_shape(wave, (len(wave) - 1) // HOP + 1)
    cep = dct(shape[:, BAND_MASK] * (20 / np.log(10)), norm="ortho", axis=1)[:, 1:14]
    phones = defaultdict(list)
    for p, start, end in spans:
        n = end - start
        if n < 8 or end > len(cep):
            continue
        phase = (np.arange(n) + 0.5) / n
        slices = [cep[start:end][(phase >= lo) & (phase < hi)]
                  for lo, hi in ((.10, .35), (.375, .625), (.65, .90))]
        if all(len(part) for part in slices):
            phones[p].append([x.mean(0) for x in slices])
    return {p: np.mean(v, axis=0) for p, v in phones.items()}


def feature(x, mode):
    if mode == "tilt":
        return x[:, :1].mean(0)
    shape = x[:, 1:]
    if mode == "shape":
        return shape.mean(0)
    return (shape - shape.mean(0)).ravel()


def fit(records, ids):
    ref = {}
    for p in set.union(*CLASSES.values()):
        paired = [[records[s, sid][p] for s in READERS] for sid in ids
                  if all(p in records[s, sid] for s in READERS)]
        if len(paired) < 8:
            continue
        for mode in MODES:
            x = np.array([[feature(pair[i], mode) for i in range(2)] for pair in paired])
            centers = x.mean(0)
            radius = np.sqrt(((x - centers)**2).sum(-1).sum(0) / (len(x) - 1))
            ref[p, mode] = centers, radius
    return ref


def position(points, centers):
    axes = centers[:, 1] - centers[:, 0]
    return float(np.sum((points - centers[:, 0]) * axes) / np.sum(axes**2))


def scores(phones, ref):
    out = {}
    for family, classes in CLASSES.items():
        for mode in MODES:
            keys = sorted(p for p in classes & phones.keys() if (p, mode) in ref)
            if not keys:
                continue
            x = np.array([feature(phones[p], mode) for p in keys])
            centers = np.stack([ref[p, mode][0] for p in keys])
            radii = np.stack([ref[p, mode][1] for p in keys])
            distances = np.linalg.norm(x[:, None] - centers, axis=-1)
            out[f"{family}_{mode}"] = dict(phones=keys, axis=position(x, centers),
                per_phone_axis={p: position(a[None], c[None]) for p, a, c in zip(keys, x, centers)},
                relative_radius=dict(zip(READERS, (distances / radii).mean(0).tolist())))
    return out


def cached_midpoints():
    ref = load_json(SAMPLES / "timbre_coupling_contrast/distribution_vectors.json")
    centers = {p: np.mean(list(rows.values()), axis=0) for p, rows in ref["gallery"].items() if len(rows) >= 4}
    natural = dict(ref["test"])
    exemplar = load_json(SAMPLES / "timbre_coupling_exemplar/vectors.json")["test"]
    assert natural.keys().isdisjoint(exemplar)
    natural.update(exemplar)
    def project(phones):
        use = sorted(centers.keys() & phones.keys())
        xs = np.array([phones[p] for p in use])
        cs = np.array([centers[p] for p in use])
        return dict(axis=position(xs, cs), per_phone_axis={p: position(x[None], c[None]) for p, x, c in zip(use, xs, cs)})
    positive = {}
    for i, speaker in enumerate(READERS):
        vals = [project({p: v[i] for p, v in row["recorded"].items()}) for row in natural.values()]
        positive[speaker] = dict(correct=sum(bool(q["axis"] > .5) == bool(i) for q in vals), total=len(vals))
    test, listen = {}, {}
    for sid, (directory, target) in LISTEN.items():
        batch = load_json(SAMPLES / directory / "metrics.json")
        test[directory] = {}
        for t in READERS:
            for mode in ("base", "new"):
                tag = f"{mode}_rmsbank_{t}target"
                values = {row["sentence"]: project(row["vowels"][tag]) for row in batch}
                test[directory][tag] = dict(correct=sum((x["axis"] > .5) == (t == "rms") for x in values.values()), total=len(values))
                if t == target:
                    listen[f"{sid}_{mode}"] = values[sid]
    return dict(natural_positive_control=positive, synthetic_by_batch=test, listening=listen)


def specific_s(ref, waves, test, studio):
    # b0303 has two unvoiced /s/ phones. The word-final /z/ is excluded.
    center = ref["s", "shape"][0]
    def look(points):
        return position(feature(points, "shape")[None], center[None])
    result = {}
    for speaker in READERS:
        observed = [look(waves[speaker, sid]["s"]) for sid in test if "s" in waves[speaker, sid]]
        result[speaker + "_human_control"] = dict(n=len(observed), correct=sum((x > .5) == (speaker == "rms") for x in observed),
            quantiles=np.quantile(observed, [.1,.5,.9]).tolist())
    item = next(r for r in load_json(SAMPLES / "audible_bank_residual/metrics.json") if r["sentence"] == "b0303")
    rec = recordings([item])
    synthesize(item["text"], "bdl", studio=studio)
    spans = [(sp.start, sp.end) for sp in studio.spans if category(sp.phone) == "s"]
    pre_ctrl = studio.control
    for src in READERS:
        for t in READERS:
            for mode in ("base","new"):
                tag = f"{mode}_{src}bank_{t}target"
                audio = data.read_wav_24k(SAMPLES / "audible_bank_residual" / f"b0303_{tag}.wav")
                result[tag] = [look(measure(audio,[("s",a,b)])["s"]) for a,b in spans]
    for speaker in READERS:
        wav = data.active_region(rec[speaker, "b0303"])
        natural = measured_controls(wav)
        obs, _ = alignment_features(wav, natural)
        result["natural_" + speaker] = {}
        for target in READERS:
            anchor = data.read_wav_24k(SAMPLES / "audible_bank_residual" / f"b0303_base_rmsbank_{target}target.wav")
            pred, _ = alignment_features(anchor, pre_ctrl)
            di, si = _dtw_align_path(pred, obs)
            aligned = []
            for start, end in spans:
                coords = si[(di >= start) & (di < end)]
                lo, hi = int(coords.min()), int(coords.max() + 1)
                points = measure(wav, [("s", lo, hi)])
                aligned.append(dict(start_trimmed_frame=lo,end_trimmed_frame=hi,
                    axis=look(points["s"]) if points else None,
                    voiced_fraction=float(natural.voiced[lo:hi].mean())))
            result["natural_" + speaker][target + "_alignment_anchor"] = aligned
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items = data.by_key(data.load_manifest())
    ids = sorted(x["id"] for x in load_json(MATCHED / "training.json")["selected"])
    split = np.random.default_rng(20717).permutation(ids).tolist()
    gallery, test = split[:120], split[120:]
    assert set(ids).isdisjoint(LISTEN)
    waves = {}
    for sid in ids:
        for speaker in READERS:
            wave = data.read_wav_24k(data.REPO / items[speaker, sid]["path"])
            waves[speaker, sid] = measure(wave, read_lab(speaker, sid, len(wave)))
    ref = fit(waves, gallery)
    controls = {s: [scores(waves[s, sid], ref) for sid in test] for s in READERS}
    summary = {}
    for speaker, rows in controls.items():
        summary[speaker] = {}
        for key in sorted(set.union(*(set(row) for row in rows))):
            valid = [row[key] for row in rows if key in row]
            axis = np.array([x["axis"] for x in valid])
            radius = [x["relative_radius"][speaker] for x in valid]
            summary[speaker][key] = dict(correct=int(np.sum((axis > .5) == (speaker == "rms"))),
                total=len(axis), axis_quantiles=np.quantile(axis, [.1,.5,.9]).tolist(),
                radius_quantiles=np.quantile(radius, [.1,.5,.9]).tolist())
    studio = PhoneCapture()
    listening = {}
    for sid, (directory, target) in LISTEN.items():
        batch = load_json(SAMPLES / directory / "metrics.json")
        row = next(x for x in batch if x["sentence"] == sid)
        synthesize(row["text"], "bdl", studio=studio)
        labels = [(category(sp.phone), sp.start, sp.end) for sp in studio.spans]
        for mode in ("base", "new"):
            for t in READERS:
                tag = f"{mode}_rmsbank_{t}target"
                wave = data.read_wav_24k(SAMPLES / directory / f"{sid}_{tag}.wav")
                listening[f"{sid}_{tag}"] = scores(measure(wave, labels), ref)
    write_json(OUT / "phone_identity.json", dict(
        protocol="Cached same-vowel midpoints use a disjoint 20-text gallery. Independent phone-class diagnostic uses 199 paired labeled enrollment texts split by NumPy seed 20717 into 120 references and 79 human positive-control texts. Both are distinct from BANK-01 test clips. Each phone type contributes one mean per sentence. Natural phone times are published labels; playback uses known synthesis phone times. Three phase windows measure tilt (cepstral C1), finer shape (C2-13), and phase-minus-average motion in C2-13. Axes pool the squared-separation-weighted projections across present phone types; 0=BDL,1=RMS, class midpoint=.5. Radius is distance to target mean divided by that phone's natural RMS radius; it has no calibrated identity threshold. No feature was selected as a putative listening cue. Microphone and speaker are associated.",
        gallery_ids=gallery, positive_control_ids=test, midpoints=cached_midpoints(),
        natural_controls=summary, listening=listening, solicitors_s=specific_s(ref, waves, test, studio),
        s_centers=ref["s","shape"][0].tolist()))


if __name__ == "__main__":
    main()
