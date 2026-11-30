"""Test one enrollment-only spectral profile for all sufficiently sampled unvoiced fricatives."""
from collections import defaultdict

import numpy as np

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.clone import probe_audible_bank_residual as base
from exp_20_pybot_larynx.clone import probe_bank01_phone_identity as identity
from exp_20_pybot_larynx.clone.probe_arctic_label_bank import category, read_lab
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import assert_matched
from exp_20_pybot_larynx.clone.probe_english_envelope import exchange_envelope
from exp_20_pybot_larynx.clone.probe_timbre_coupling_contrast import BANDS

OUT = base.SAMPLES / "bank01_fricative_profile"
FRICATIVES = identity.CLASSES["voiceless_fricatives"]
DB = 20 / np.log(10)


def phone_means(wave, labels):
    shape = base.output_shape(wave, (len(wave) - 1) // HOP + 1)
    tokens = defaultdict(list)
    for phone, start, end in labels:
        if phone not in FRICATIVES or end - start < 8 or end > len(shape):
            continue
        trim = (end - start) // 4
        tokens[phone].append(shape[start + trim:end - trim].mean(axis=0))
    return {p: np.mean(x, axis=0) for p, x in tokens.items()}


def baseline(studio, banks, calibration, row):
    canonical, _, controls = base.capture_banks(studio, row, banks)
    perf, opts, _, spans = canonical["bdl"]
    output = {}
    for sp in base.READERS:
        ctrl = base.correct(controls["rms", sp], spans, calibration, "rms", sp, "new", "bdl")
        ctrl = base.lock_shape(perf, ctrl)
        output[sp] = ctrl, base.synthesize_larynx_v2(ctrl, **opts)
    return output, opts, [(category(s.phone), s.start, s.end) for s in spans]


def enroll(rows, items, studio, banks, calibration):
    examples = defaultdict(list)
    for row in rows:
        sid = row["sentence"]
        output, _, labels = baseline(studio, banks, calibration, row)
        for sp in base.READERS:
            wave = base.data.read_wav_24k(base.data.REPO / items[sp, sid]["path"])
            gold = phone_means(wave, read_lab(sp, sid, len(wave)))
            syn = phone_means(output[sp][1], labels)
            for ph in sorted(gold.keys() & syn.keys()):
                shift = gold[ph] - syn[ph]
                shift -= shift[(BANDS >= 350) & (BANDS <= 7200)].mean()
                examples[sp, ph].append(shift)
        print("enroll", sid, flush=True)
    profiles = {}
    counts = {s: {p: len(examples[s, p]) for p in FRICATIVES} for s in base.READERS}
    for ph in FRICATIVES:
        if min(counts[s][ph] for s in base.READERS) < 4:
            continue
        for sp in base.READERS:
            n = counts[sp][ph]
            mean = np.mean(examples[sp, ph], axis=0)
            profiles[sp, ph] = (n / (n + 4)) * np.clip(mean, -8 / DB, 8 / DB)
    return profiles, counts


def apply(ctrl, labels, profiles, speaker):
    shape = ctrl.log_env.copy()
    hz = np.fft.rfftfreq(ctrl.n_fft, 1 / SR)
    band = np.interp(hz, [0, 200, 350, 7200, 7800, SR / 2], [0, 0, 1, 1, 0, 0])
    mask = np.zeros(len(ctrl.voiced), bool)
    for ph, start, end in labels:
        curve = profiles.get((speaker, ph))
        if curve is None:
            continue
        indices = np.flatnonzero(~ctrl.voiced[start:end]) + start
        for run in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1):
            if len(run) < 3:
                continue
            edge = np.minimum(np.arange(len(run)), np.arange(len(run))[::-1])
            taper = .5 - .5 * np.cos(np.pi * np.minimum(edge / 3, 1))
            shape[run] += taper[:, None] * band * np.interp(hz, BANDS, curve)
            mask[run[taper > 0]] = True
    result = exchange_envelope(ctrl, shape, mask)
    assert_matched(ctrl, result, mask)
    return result, mask


def gallery(ids, items):
    real = {}
    for sid in ids:
        for sp in base.READERS:
            wave = base.data.read_wav_24k(base.data.REPO / items[sp, sid]["path"])
            real[sp, sid] = identity.measure(wave, read_lab(sp, sid, len(wave)))
    return identity.fit(real, ids)


def evaluate(row, natural, output, opts, labels, profiles, refs, save):
    sid = row["sentence"]
    cells = {}
    for sp in base.READERS:
        ctrl, before = output[sp]
        new, mask = apply(ctrl, labels, profiles, sp)
        after = base.synthesize_larynx_v2(new, **opts)
        covered = sorted(ph for owner, ph in profiles if owner == sp)
        gold = base.mel_frames(base._rms_norm(base.data.active_region(natural[sp, sid])), SR)
        edges = []
        for ph, start, end in labels:
            if ph in covered and mask[start:end].any():
                edges += [start, end]
        cell = {"edited_frames": int(mask.sum()), "conditions": {}}
        for name, wave in (("base", before), ("profile", after)):
            measured = identity.measure(wave, labels)
            phones = {}
            for ph in sorted(set(covered) & measured.keys()):
                if (ph, "shape") not in refs:
                    continue
                value = identity.feature(measured[ph], "shape")
                cs, radii = refs[ph, "shape"]
                i = base.READERS.index(sp)
                phones[ph] = dict(axis=identity.position(value[None], cs[None]),
                                  norm_distance=float(np.linalg.norm(value - cs[i]) / radii[i]))
            measured_shape = base.output_shape(wave, len(ctrl.voiced))
            flux = np.sqrt(np.mean(np.diff(measured_shape, axis=0) ** 2, axis=1)) * DB
            near = {idx for edge in edges for idx in range(max(0, edge - 2), min(edge + 2, len(flux)))}
            cell["conditions"][name] = dict(
                phones=phones, mel=base.score(gold, base._rms_norm(base.data.active_region(wave))),
                edge_p95_db=float(np.percentile(flux[sorted(near)], 95)) if near else None)
        if save:
            base.write_listening_wavs(OUT, f"{sid}_{sp}", dict(base=before, profile=after))
        cells[sp] = cell
    return dict(sentence=sid, cells=cells)


def summarize(rows, profiles):
    result = {}
    for sp in base.READERS:
        cells = [r["cells"][sp]["conditions"] for r in rows]
        group = {}
        for ph in sorted(p for s, p in profiles if s == sp):
            included = [c for c in cells if ph in c["base"]["phones"]]
            if not included:
                continue
            group[ph] = {"n_texts": len(included)}
            for mode in ("base", "profile"):
                values = [c[mode]["phones"][ph] for c in included]
                ax = np.array([v["axis"] for v in values])
                group[ph][mode] = dict(axis=float(ax.mean()), correct=int(((ax > .5) == (sp == "rms")).sum()),
                    norm_distance=float(np.mean([v["norm_distance"] for v in values])))
        total = {"by_phone": group}
        for m in ("mel", "edge_p95_db"):
            included = [c for c in cells if c["base"][m] is not None]
            total[m] = {mode: float(np.mean([c[mode][m] for c in included])) for mode in ("base", "profile")}
        text_distances = {}
        for mode in ("base", "profile"):
            d = np.array([np.mean([v["norm_distance"] for v in c[mode]["phones"].values()])
                          for c in cells if c[mode]["phones"]])
            text_distances[mode] = d
            total[mode] = dict(mean_text_distance=float(np.mean(d)), n_texts=len(d))
        change = text_distances["profile"] - text_distances["base"]
        indices = np.random.default_rng(1247).integers(len(change), size=(5000, len(change)))
        total["paired_distance_change"] = dict(mean=float(change.mean()), lower_texts=int((change < 0).sum()),
            ci95=np.quantile(change[indices].mean(1), [.025, .975]).tolist())
        result[sp] = total
    return result


def main(calibration=None):
    OUT.mkdir(parents=True, exist_ok=True)
    items = base.data.by_key(base.data.load_manifest())
    ids = [r["id"] for r in base.load_json(base.MATCHED / "training.json")["selected"]]
    enroll_ids = [ids[i] for i in np.linspace(0, len(ids) - 1, 32).round().astype(int)]
    train = [dict(sentence=i, text=items["bdl", i]["text"]) for i in enroll_ids]
    test = base.load_json(base.SAMPLES / "audible_bank_transfer/protocol.json")["rows"]
    anchor = next(r for r in base.splits()[1] if r["sentence"] == "b0303")
    ref_ids = sorted(set(base.load_json(identity.OUT / "phone_identity.json")["gallery_ids"]) - set(enroll_ids))
    assert not {r["sentence"] for r in test + [anchor]} & (set(ids) | set(ref_ids))
    base.write_json(OUT / "protocol.json", dict(train=enroll_ids, test=test, reference=ref_ids, anchor=anchor,
        rule="Single 40-band median-window (middle half) log-mel shape residual per reader and unvoiced fricative. "
             "Equal weight per text. Minimum 4 paired enrollment texts per reader/phone. Clip to 8 dB, shrink by n/(n+4). "
             "Full correction 350–7200 Hz, linear tapers to 200/7800 Hz, 15 ms time taper. Same RMS source and common "
             "BDL carrier as BANK-01. Evaluate untouched 20 transfer texts; b0303 is a separate motivating case."))
    banks = {s:base.AcousticKnowledgeEnStage10.load(base.MATCHED / f"bank_{s}.npz") for s in base.READERS}
    studio = base.PhoneCapture()
    if calibration is None:
        calibration = base.fit(studio, banks, base.splits()[0])
    profiles, counts = enroll(train, items, studio, banks, calibration)
    base.write_json(OUT / "profiles.json", dict(counts=counts, mel_hz=BANDS.tolist(),
        profiles={s:{p: v.tolist() for (owner, p),v in profiles.items() if owner == s} for s in base.READERS}))
    reference = gallery(ref_ids, items)
    recordings = base.recordings([anchor] + test)
    results = []
    for row in [anchor] + test:
        output, opts, labels = baseline(studio, banks, calibration, row)
        result = evaluate(row, recordings, output, opts, labels, profiles, reference, row["sentence"] == "b0303")
        results.append(result)
        print("test", row["sentence"], flush=True)
    base.write_json(OUT / "results.json", dict(anchor=results[0], rows=results[1:],
                    summary=summarize(results[1:], profiles)))


if __name__ == "__main__":
    main()
