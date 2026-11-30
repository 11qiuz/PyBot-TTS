"""Change only the two enrolled readers' spectral difference, scored on other texts by vowel."""

import argparse
from collections import defaultdict

import numpy as np
from scipy.fft import dct
from scipy.spatial.distance import cdist, pdist

from exp_20_pybot_larynx.clone.probe_timbre_coupling_bank import (
    FRESH,
    SPEAKERS,
    SR,
    TRAINED,
    CaptureInput,
    LabeledBank,
    alignment_features,
    data,
    engine,
    frame_map,
    load_json,
    measured_controls,
    mel_frames,
    output_shape,
    reader,
    render,
    score,
    synthesize_larynx_v2,
    write_json,
    _dtw_align_path,
    _rms_norm,
)
from exp_20_pybot_larynx.clone.probe_arctic_label_bank import category
from exp_20_pybot_larynx.clone.probe_timbre_coupling_bank import mapped_references
from exp_20_pybot_larynx.crossling.en_articulation import VOWEL_IPAS
from exp_v5_eval.metrics import _mel_filterbank

OUT = data.OUT.parent / "timbre_coupling_contrast"
BANDS = np.argmax(_mel_filterbank(SR, 2048, 40), axis=1) * SR / 2048
BAND_MASK = (BANDS >= 120) & (BANDS <= 6250)
OPTIONS = {
    "release": (1.0, 0.0),
    "scale075": (0.75, 0.0),
    "scale125": (1.25, 0.0),
    "scale150": (1.50, 0.0),
    "mix50": (0.5, 0.5),
    "mix100": (0.0, 1.0),
}


def coeff(shape):
    return dct(shape[:, BAND_MASK] * (20 / np.log(10)), norm="ortho", axis=1)[:, 2:14]


def vowel_vectors(spans, use, values):
    grouped = defaultdict(list)
    for s in spans:
        if s.phone not in VOWEL_IPAS or s.end - s.start < 4:
            continue
        middle = slice(s.start + (s.end - s.start) // 4, s.end - (s.end - s.start) // 4)
        valid = use[middle]
        if valid.sum() >= 3:
            grouped[category(s.phone)].append(np.mean(values[middle][valid], axis=0))
    return {p: np.mean(x, axis=0) for p, x in grouped.items()}


def reference_vectors(carrier, spans, pre, path):
    return reference_wave_vectors(carrier, spans, pre, data.read_wav_24k(path))


def reference_wave_vectors(carrier, spans, pre, waveform):
    wave = _rms_norm(data.active_region(waveform))
    natural = measured_controls(wave)
    syn, active = alignment_features(pre, carrier)
    obs, natural_active = alignment_features(wave, natural)
    di, si = _dtw_align_path(syn, obs)
    mapping = frame_map(carrier, natural, di, si)
    use = carrier.voiced & active & mapping.valid & (mapping.sample(natural_active.astype(float)) > 0.999)
    natural_shape = coeff(output_shape(wave, len(natural.voiced)))
    return vowel_vectors(spans, use, mapping.sample(natural_shape)), wave


def preplan(studio, banks, text):
    readers = {sp: reader(studio, banks[sp], sp, text) for sp in SPEAKERS}
    left, right = readers.values()
    assert left.spans == right.spans
    return readers


def make_gallery(studio, banks, items, ids, stored=None):
    examples = defaultdict(list)
    for sid in ids:
        anchor = reader(studio, banks["bdl"], "bdl", items["bdl", sid]["text"])
        pre = synthesize_larynx_v2(anchor.base, **anchor.options)
        voices = [
            reference_vectors(anchor.base, anchor.spans, pre, data.REPO / items[sp, sid]["path"])[0]
            for sp in SPEAKERS
        ]
        for p in voices[0].keys() & voices[1].keys():
            examples[p].append([v[p] for v in voices])
            if stored is not None:
                stored.setdefault(p, {})[sid] = [v[p].tolist() for v in voices]
    centers = {p: np.mean(samples, axis=0) for p, samples in examples.items() if len(samples) >= 4}
    return centers, {p: len(examples[p]) for p in centers}


def metric(voices, centers, phones):
    real = np.stack([centers[p] for p in phones])
    obs = np.array([[voices[sp][p] for sp in SPEAKERS] for p in phones])
    ref = real[:, 1] - real[:, 0]
    pred = obs[:, 1] - obs[:, 0]
    squared = np.sum(ref**2)
    unit = np.sqrt(squared / len(phones))
    centered_ref = ref - ref.mean(axis=0)
    centered_pred = pred - pred.mean(axis=0)
    return dict(
        contrast_error=float(np.linalg.norm(pred - ref) / np.sqrt(squared)),
        contrast_gain=float(np.sum(pred * ref) / squared),
        off_axis=float(np.linalg.norm(pred - ref * (np.sum(pred * ref) / squared)) / np.sqrt(squared)),
        shape_cos=float(np.sum(pred * ref) / (np.linalg.norm(pred) * np.sqrt(squared))),
        vowel_specific_cos=float(
            np.sum(centered_pred * centered_ref)
            / max(1e-8, np.linalg.norm(centered_ref) * np.linalg.norm(centered_pred))
        ),
        own_distance=float(np.linalg.norm(obs - real, axis=2).mean() / unit),
        own_bdl=float(np.linalg.norm(obs[:, 0] - real[:, 0], axis=1).mean() / unit),
        own_rms=float(np.linalg.norm(obs[:, 1] - real[:, 1], axis=1).mean() / unit),
        right_voice=float(
            np.mean(np.linalg.norm(obs - real, axis=2) < np.linalg.norm(obs - real[:, ::-1], axis=2))
        ),
    )


def one(studio, banks, centers, sid, text, paths, conditions, save_audio=False, stored=None):
    readers = preplan(studio, banks, text)
    p = readers["bdl"]
    carrier = p.base
    support = p.supported & readers["rms"].supported
    pre = synthesize_larynx_v2(carrier, **p.options)
    _, active = alignment_features(pre, carrier)
    synth_mask = carrier.voiced & active & support
    natural = {}
    target_mels = {}
    for sp in SPEAKERS:
        natural[sp], wav = reference_vectors(carrier, p.spans, pre, paths[sp])
        target_mels[sp] = mel_frames(wav, SR)
    # The reference determines eligibility only for evaluation. Every render uses the same
    # complete set of text-derived phone spans, with no call to same-take controls.
    phones = sorted(
        centers.keys()
        & natural["bdl"].keys()
        & natural["rms"].keys()
        & vowel_vectors(p.spans, synth_mask, np.zeros((len(support), 1))).keys()
    )
    if len(phones) < 2:
        raise ValueError((sid, phones))
    release = [readers[sp].shapes["release"] for sp in SPEAKERS]
    direct = [readers[sp].shapes["direct"] for sp in SPEAKERS]
    common = 0.5 * (release[0] + release[1])
    delta = 0.5 * (release[1] - release[0])
    delta_bank = 0.5 * (direct[1] - direct[0])
    outcomes = {"recorded": metric(natural, centers, phones)}
    if stored is not None:
        stored["recorded"] = {ph: [natural[sp][ph].tolist() for sp in SPEAKERS] for ph in phones}
    for name in conditions:
        voices, costs = {}, []
        for i, sp in enumerate(SPEAKERS):
            if name in ("signature", "direct"):
                env = readers[sp].shapes[name]
            else:
                a, b = OPTIONS[name]
                env = common + (2 * i - 1) * (a * delta + b * delta_bank)
            wave = render(carrier, env, support, p.options)
            voices[sp] = vowel_vectors(p.spans, synth_mask, coeff(output_shape(wave, len(support))))
            costs.append(score(target_mels[sp], _rms_norm(data.active_region(wave))))
            if save_audio:
                (OUT / f"{sid}_{sp}_{name}.wav").write_bytes(
                    engine.encode_wav_bytes(_rms_norm(wave, target_dbfs=-21))
                )
        outcomes[name] = dict(**metric(voices, centers, phones), mel=float(np.mean(costs)))
        if stored is not None:
            stored[name] = {ph: [voices[sp][ph].tolist() for sp in SPEAKERS] for ph in phones}
    return dict(sid=sid, phones=phones, scores=outcomes)


def means(rows):
    return {
        tag: {key: float(np.mean([r["scores"][tag][key] for r in rows])) for key in value}
        for tag, value in rows[0]["scores"].items()
    }


def run():
    OUT.mkdir(exist_ok=True)
    split = data.load_split()
    old = sorted(split["test_indices"])
    gallery, dev = old[::2], old[1::2][:10]
    fresh = load_json(FRESH / "frozen_texts.json")["rows"]
    groups = [set(split["enroll_indices"]), set(gallery), set(dev), {r["sentence"] for r in fresh}]
    assert all(a.isdisjoint(b) for i, a in enumerate(groups) for b in groups[i + 1 :])
    items = data.by_key(data.load_manifest())
    lines = [{items["bdl", s]["text"].strip().casefold() for s in group} for group in groups[:3]]
    lines.append({r["text"].strip().casefold() for r in fresh})
    assert all(a.isdisjoint(b) for i, a in enumerate(lines) for b in lines[i + 1 :])
    banks = {sp: LabeledBank.load(TRAINED / f"test_{sp}_bank.npz") for sp in SPEAKERS}
    studio = CaptureInput()
    centers, counts = make_gallery(studio, banks, items, gallery)
    print("gallery", len(centers), flush=True)
    dev_rows = []
    for sid in dev:
        dev_rows.append(
            one(
                studio,
                banks,
                centers,
                sid,
                items["bdl", sid]["text"],
                {sp: data.REPO / items[sp, sid]["path"] for sp in SPEAKERS},
                OPTIONS,
            )
        )
        print("dev", sid, flush=True)
    stats = means(dev_rows)
    winner = min(OPTIONS, key=lambda c: stats[c]["contrast_error"])
    write_json(
        OUT / "locked.json",
        dict(
            criterion="minimum equal-text mean normalized distance between produced two-reader vowel contrast and disjoint gallery contrast",
            gallery=gallery,
            gallery_vowel_text_counts=counts,
            dev=dev,
            options=OPTIONS,
            selected=winner,
            means=stats,
            rows=dev_rows,
        ),
    )
    print("frozen winner", winner, flush=True)
    rows = []
    conditions = list(dict.fromkeys(["release", winner, "signature", "direct"]))
    for i, item in enumerate(fresh):
        sid = item["sentence"]
        rows.append(
            one(
                studio,
                banks,
                centers,
                sid,
                item["text"],
                {sp: FRESH / "recordings" / f"{sp}_{sid}.wav" for sp in SPEAKERS},
                conditions,
                save_audio=i == 0,
            )
        )
        print("test", sid, flush=True)
    boot = np.random.default_rng(4819).integers(0, len(rows), size=(10000, len(rows)))
    delta = {}
    for mode in conditions:
        delta[mode] = {}
        for k in rows[0]["scores"][mode]:
            d = np.array([r["scores"][mode][k] - r["scores"]["release"][k] for r in rows])
            delta[mode][k] = dict(
                mean=float(d.mean()),
                higher=int((d > 1e-9).sum()),
                ci95=np.quantile(d[boot].mean(1), [0.025, 0.975]).tolist(),
            )
    result = dict(
        method="Hold the BDL clock, pitch, excitation and frame powers fixed. Preserve the released pair's mean log spectrum while scaling or replacing the target difference by a difference from the two registration palettes. For each vowel compare BDL/RMS with real centers from 20 separate texts, contributing equal weight per gallery text within phone. Use central 50% of predicted vowel; identify reference vowel positions by acoustic DTW only for scoring. DCT 2..13 of 120-6250 Hz centered log Mel in waveform. Use equal weight per distinct vowel in each sentence, then equal weight per sentence. Paired two-reader difference error is L2 divided by the gallery contrast norm. Cosine after subtracting the across-vowel mean isolates phone-dependent identity on these different texts. A two-person study; no listening verdict.",
        selected=winner,
        means=means(rows),
        contrasts_vs_release=delta,
        rows=rows,
    )
    write_json(OUT / "results.json", result)
    print(result["means"], flush=True)


def distribution_stats(gallery, tests, minimum=4):
    tags = list(next(iter(tests.values())))
    rows = []
    for phone, points in sorted(gallery.items()):
        at_test = [sid for sid, v in tests.items() if phone in v["recorded"]]
        if min(len(at_test), len(points)) < minimum:
            continue
        source = np.array(list(points.values()))
        for i, sp in enumerate(SPEAKERS):
            own, other = source[:, i], source[:, 1 - i]
            within_g = pdist(own).mean()
            within_other = pdist(other).mean()
            outcomes = {}
            for tag in tags:
                pts = np.array([tests[s][tag][phone][i] for s in at_test])
                # Within-utterance offsets common to all tokens of the phone were averaged before this point.
                # pdist excludes the diagonal (independent pairs) so each term has a finite-sample baseline.
                within = pdist(pts).mean()
                own_ed = (2 * cdist(pts, own).mean() - within - within_g) / within_g
                other_ed = (2 * cdist(pts, other).mean() - within - within_other) / within_g
                outcomes[tag] = dict(
                    relative_spread=float(within / within_g),
                    own_energy=float(own_ed),
                    other_energy=float(other_ed),
                    id_margin=float(other_ed - own_ed),
                )
            rows.append(
                dict(phone=phone, speaker=sp, gallery_n=len(points), test_n=len(at_test), scores=outcomes)
            )
    means_table = {
        t: {m: float(np.mean([row["scores"][t][m] for row in rows])) for m in rows[0]["scores"][t]}
        for t in tags
    }
    return rows, means_table


def distribution():
    lock = load_json(OUT / "locked.json")
    alternative = min(
        (c for c in OPTIONS if c != "release"), key=lambda c: lock["means"][c]["contrast_error"]
    )
    tags = list(dict.fromkeys(["release", lock["selected"], alternative, "signature", "direct"]))
    print("distribution conditions", tags, flush=True)
    items = data.by_key(data.load_manifest())
    banks = {sp: LabeledBank.load(TRAINED / f"test_{sp}_bank.npz") for sp in SPEAKERS}
    studio = CaptureInput()
    samples, tests = {}, {}
    centers, counts = make_gallery(studio, banks, items, lock["gallery"], samples)
    assert counts == lock["gallery_vowel_text_counts"]
    rows = []
    for item in load_json(FRESH / "frozen_texts.json")["rows"]:
        sid = item["sentence"]
        tests[sid] = {}
        rows.append(
            one(
                studio,
                banks,
                centers,
                sid,
                item["text"],
                {sp: FRESH / "recordings" / f"{sp}_{sid}.wav" for sp in SPEAKERS},
                tags,
                stored=tests[sid],
            )
        )
        print("distribution", sid, flush=True)
    write_json(OUT / "distribution_vectors.json", dict(speaker_order=SPEAKERS, gallery=samples, test=tests))
    cells, stats = distribution_stats(samples, tests)
    center_scores = means(rows)
    write_json(
        OUT / "distribution.json",
        dict(
            method="One central-vowel 12-D waveform vector per speaker, phone, and text. Use the same phone/text pairs for every submitted condition. Require at least four distinct gallery and four distinct test texts in each phone cell. Euclidean U-statistic energy = 2 mean cross-distance minus the two independent-pair within distances. Normalize by the natural gallery's own within distance in that cell. Report the unmodified real test readings as the finite-sample, disjoint-text reference (an unbiased energy estimate can be negative). Spread = within-test independent-pair distance divided by within-gallery; equal weights to phones and speakers. No tuning on this metric.",
            selected=lock["selected"],
            diagnostic_runner_up=alternative,
            means=stats,
            center_metrics=center_scores,
            cell_count=len(cells),
            cells=cells,
        ),
    )
    print(stats, flush=True)


def oracle_distribution():
    banks = {sp: LabeledBank.load(TRAINED / f"test_{sp}_bank.npz") for sp in SPEAKERS}
    studio = CaptureInput()
    rows, valid_counts = {}, {}
    for item in load_json(FRESH / "frozen_texts.json")["rows"]:
        sid = item["sentence"]
        readers = preplan(studio, banks, item["text"])
        p = readers["bdl"]
        ctrl = p.base
        pre = synthesize_larynx_v2(ctrl, **p.options)
        _, active = alignment_features(pre, ctrl)
        support = p.supported & readers["rms"].supported
        eval_mask = support & active & ctrl.voiced
        refs = {}
        for sp in SPEAKERS:
            wav = _rms_norm(data.active_region(data.read_wav_24k(FRESH / "recordings" / f"{sp}_{sid}.wav")))
            refs[sp] = wav, measured_controls(wav)
        good, env, _ = mapped_references(ctrl, pre, refs)
        good &= support
        tokens = {}
        for sp in SPEAKERS:
            wave = render(ctrl, env[sp], good, p.options)
            tokens[sp] = vowel_vectors(p.spans, eval_mask, coeff(output_shape(wave, len(good))))
        rows[sid] = {ph: [tokens[sp][ph].tolist() for sp in SPEAKERS] for ph in tokens["bdl"]}
        valid_counts[sid] = [int(good.sum()), int(eval_mask.sum())]
        print("fixed source oracle", sid, flush=True)
    write_json(
        OUT / "oracle_vowel_vectors.json", dict(rows=rows, matched_common_periodic_frames=valid_counts)
    )


def combine():
    base = load_json(OUT / "distribution_vectors.json")
    oracle = load_json(OUT / "oracle_vowel_vectors.json")
    for sid, values in base["test"].items():
        values["fixed_source_oracle"] = {p: oracle["rows"][sid][p] for p in values["recorded"]}
    cells, stats = distribution_stats(base["gallery"], base["test"])
    out = dict(
        method="Same disjoint texts, vowel features, cells and scoring as distribution.json. Added fixed-source oracle uses the corresponding target recording's actual envelope shape on common correctly aligned voiced frames only; fixed BDL clock, F0, excitation, power and vocoder. Every projected vowel vector uses the same synthetic eligible mask as for release. Per-speaker and per-vowel statistics are provided.",
        means=stats,
        cells=cells,
        matched_common_periodic_frames=oracle["matched_common_periodic_frames"],
    )
    write_json(OUT / "distribution_with_oracle.json", out)
    print(stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--distribution", action="store_true")
    mode.add_argument("--oracle", action="store_true")
    mode.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    if args.distribution:
        distribution()
    elif args.oracle:
        oracle_distribution()
    elif args.combine:
        combine()
    else:
        run()
