"""Paired held-out evaluation of same-donor and split-donor voiced transitions."""

import argparse

import numpy as np
from scipy.spatial.distance import cdist, pdist

from exp_20_pybot_larynx.clone.probe_audible_bank_residual import (
    PhoneCapture, READERS, SAMPLES, load_json, recordings, splits, write_json,
)
from exp_20_pybot_larynx.clone.probe_timbre_coupling_contrast import reference_wave_vectors
from exp_20_pybot_larynx.clone.probe_timbre_coupling_matched import synthesize


OUT = SAMPLES / "voicecue_joined"
TRANSFER = SAMPLES / "audible_bank_transfer"
REPLICAS = {"base": ("base",), "joined": ("joined0", "joined1"), "split": ("split0", "split1")}
CONTRASTS = (("joined", "base"), ("split", "base"), ("joined", "split"))


def text_rows():
    test = load_json(TRANSFER / "protocol.json")["rows"]
    anchor = next(r for r in splits()[1] if r["sentence"] == "b0303")
    assert len(test) == 20 and test[0]["sentence"] == "b0368"
    return test, anchor


def measure_recordings():
    test, anchor = text_rows()
    items = [anchor, *test]
    waves = recordings(items)
    studio = PhoneCapture()
    result = {}
    for item in items:
        sid = item["sentence"]
        synthesize(item["text"], "bdl", studio=studio)
        speakers = {}
        for speaker in READERS:
            phones, _ = reference_wave_vectors(studio.control, studio.spans, studio.clip.samples, waves[speaker, sid])
            speakers[speaker] = {phone: vec.tolist() for phone, vec in phones.items()}
        result[sid] = speakers
        print("recorded control", sid, flush=True)
    write_json(OUT / "recorded_vowels.json", result)


def paired_scalars(rows, speaker, rng):
    modes = [k for ks in REPLICAS.values() for k in ks]
    keys = sorted({k for r in rows for k, v in r["cells"][speaker]["base"].items() if isinstance(v, (int, float))})
    out = {}
    for key in keys:
        values = {m: np.asarray([r["cells"][speaker][m][key] for r in rows], dtype=float) for m in modes}
        valid = np.logical_and.reduce([np.isfinite(v) for v in values.values()])
        if not valid.any():
            continue
        series = {
            treatment: np.mean([values[m][valid] for m in names], axis=0)
            for treatment, names in REPLICAS.items()
        }
        n = valid.sum()
        draws = rng.integers(n, size=(10000, n))
        contrasts = {}
        for left, right in CONTRASTS:
            diff = series[left] - series[right]
            contrasts[f"{left}_minus_{right}"] = {
                "delta": float(diff.mean()), "texts_lower": int((diff < 0).sum()),
                "ci95": np.quantile(diff[draws].mean(1), [.025, .975]).tolist(),
            }
        out[key] = {
            "n": int(n), "mean": {k: float(v.mean()) for k, v in series.items()},
            "replica_mean": {k: float(v[valid].mean()) for k, v in values.items()},
            "paired": contrasts,
        }
    return out


def same_take_comparison(rows, speaker, rng):
    natural_control = np.array([r["cells"][speaker]["same_take_control"]["take_mel"] for r in rows])
    base = np.array([r["cells"][speaker]["base"]["take_mel"] for r in rows])
    headroom = base - natural_control
    draws = rng.integers(len(rows), size=(10000, len(rows)))
    result = {"all_matched_voiced_same_take_mel": float(natural_control.mean()),
              "base_minus_same_take": float(headroom.mean())}
    for mode in ("joined", "split"):
        trial = np.array([np.mean([r["cells"][speaker][m]["take_mel"] for m in REPLICAS[mode]]) for r in rows])
        gain = base - trial
        ratio = gain[draws].mean(1) / headroom[draws].mean(1)
        result[mode] = {"fraction_of_full_voiced_same_take_mel_gain": float(gain.mean() / headroom.mean()),
                        "ci95": np.quantile(ratio, [.025, .975]).tolist()}
    return result


def sample_distribution(vectors, own_ref, other_ref, weights):
    """Off-diagonal distances across test texts, weighted jointly for every version."""
    total = weights.sum(1)
    pair_weight = total**2 - (weights**2).sum(1)
    within = ((weights @ cdist(vectors, vectors)) * weights).sum(1) / pair_weight
    reference_spread = pdist(own_ref).mean()
    own = (2 * (weights @ cdist(vectors, own_ref).mean(1)) / total - within - reference_spread) / reference_spread
    other = (2 * (weights @ cdist(vectors, other_ref).mean(1)) / total - within - pdist(other_ref).mean()) / reference_spread
    return {"spread_ratio": within / reference_spread, "own_energy": own, "identity_margin": other - own}


def vowel_distributions(rows, speaker, recordings_by_id, gallery, allowed_phones, weights):
    """Freeze the same words and phone types across all versions and the real-take control."""
    ix = list(READERS).index(speaker)
    modes = [k for ks in REPLICAS.values() for k in ks]
    by_type = {}
    accumulated = []
    for phone in allowed_phones:
        indices = [i for i, row in enumerate(rows)
                   if phone in recordings_by_id[row["sentence"]][speaker]
                   and all(phone in row["cells"][speaker][m]["vowels"] for m in modes)]
        if min(len(indices), len(gallery[phone])) < 4:
            continue
        refs = np.array(list(gallery[phone].values()))
        vectors = {m: [rows[i]["cells"][speaker][m]["vowels"][phone] for i in indices] for m in modes}
        vectors["recorded"] = [recordings_by_id[rows[i]["sentence"]][speaker][phone] for i in indices]
        measured = {m: sample_distribution(x, refs[:, ix], refs[:, 1 - ix], weights[:, indices])
                    for m, x in vectors.items()}
        combined = {}
        for mode, replicas in {**REPLICAS, "recorded": ("recorded",)}.items():
            combined[mode] = {k: np.mean([measured[t][k] for t in replicas], 0) for k in measured["recorded"]}
        for mode, scores in combined.items():
            scores["spread_error_to_recorded"] = abs(scores["spread_ratio"] - combined["recorded"]["spread_ratio"])
        by_type[phone] = {
            "test_n": len(indices), "gallery_n": len(refs),
            "scores": {m: {k: float(v[0]) for k, v in scores.items()} for m, scores in combined.items()},
        }
        accumulated.append(combined)
    assert accumulated
    summary = {}
    for metric in accumulated[0]["base"]:
        means = {m: np.mean([p[m][metric] for p in accumulated], 0) for m in accumulated[0]}
        comparisons = {}
        for left, right in CONTRASTS:
            diff = means[left] - means[right]
            comparisons[f"{left}_minus_{right}"] = {
                "delta": float(diff[0]), "conditional_paired_weighted_ci95": np.quantile(diff[1:], [.025, .975]).tolist(),
            }
        summary[metric] = {"mean": {k: float(v[0]) for k, v in means.items()}, "paired": comparisons}
    return {"phone_types": by_type, "mean_across_types": summary}


def summarize():
    tests, _ = text_rows()
    ids = [r["sentence"] for r in tests]
    trials = load_json(OUT / "trajectory_metrics.json")
    by_id = {r["sentence"]: r for r in trials["rows"]}
    rows = [by_id[sid] for sid in ids]
    recorded = load_json(OUT / "recorded_vowels.json")
    refset = load_json(SAMPLES / "timbre_coupling_contrast/distribution_vectors.json")
    assert tuple(refset["speaker_order"]) == tuple(READERS)
    gallery = refset["gallery"]
    assert not set(ids).intersection(sid for phone in gallery.values() for sid in phone)
    comparison = load_json(TRANSFER / "summary.json")["vowel_spread"]["new_rmsbank_bdltarget"]
    allowed = sorted(comparison["phones"])
    rng = np.random.default_rng(88021)
    weights = np.vstack([np.ones(len(ids)), rng.exponential(size=(4000, len(ids)))])
    distribution = {s: vowel_distributions(rows, s, recorded, gallery, allowed, weights) for s in READERS}
    scalars = {s: paired_scalars(rows, s, rng) for s in READERS}
    ceiling = {s: same_take_comparison(rows, s, rng) for s in READERS}
    old_baseline = {r["sentence"]: r for r in load_json(TRANSFER / "metrics.json")}
    replay_delta = {s: max(abs(r["cells"][s]["base"]["take_mel"] - old_baseline[r["sentence"]]
                           ["cells"][f"new_rmsbank_{s}target"]["take_mel"]) for r in rows) for s in READERS}
    coverage = {name: sum(r[name] for r in rows) for name in (
        "eligible_pairs", "covered_pairs", "voiced_frames", "eligible_voiced", "covered_voiced", "covered_scorable")}
    anchors = {}
    for sid in ("b0303", "b0368"):
        row = by_id[sid]
        anchors[sid] = {
            s: {m: {k: v for k, v in scores.items() if isinstance(v, (float, int))}
                for m, scores in row["cells"][s].items()} for s in READERS
        }
    result = {
        "test_ids": ids, "extra_case": "b0303; b0368 also appears in the 20-text aggregate",
        "method": "Two donors as two pictures of the same test text: score each donor realization separately, "
                  "then equally average within joined/split. All text-level scalar intervals use paired ordinary "
                  "bootstrap (10000 draws). Vowel ensemble spread/energy compares all test texts with each other "
                  "and with the 20 independent gallery texts per speaker. Each previously eligible vowel has at "
                  "least 4 common held-out observations, averaged once per text. Report finite-sample energy "
                  "distance normalized by own gallery spread, identity margin (other minus own), and spread ratio. "
                  "Distribution intervals use shared exponential text weights (4000 Bayesian bootstrap draws) with "
                  "the gallery, type list, and donor rules held fixed. Pairs of the same text are excluded.",
        "scalars_by_speaker": scalars, "vowels_by_speaker": distribution, "case_scores": anchors,
        "same_take_comparison": ceiling, "coverage": coverage,
        "baseline_max_abs_take_mel_disagreement_with_prior": replay_delta,
    }
    write_json(OUT / "paired_scores.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.recordings:
        measure_recordings()
    else:
        summarize()
