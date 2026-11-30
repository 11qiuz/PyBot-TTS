"""Freeze the reference-selected acoustic bank on development texts, confirm on unused IDs."""

from collections import Counter
import hashlib

import numpy as np
from scipy.spatial.distance import cdist, pdist

from exp_20_pybot_larynx.clone import probe_audible_bank_residual as prior
from exp_20_pybot_larynx.clone.probe_arctic_fresh_texts import ID, load_prompt_table, norm

OUT = prior.SAMPLES / "audible_bank_transfer"


def freeze():
    path = OUT / "protocol.json"
    if path.exists():
        return prior.load_json(path)
    dev = prior.load_json(prior.OUT / "metrics.json")
    assert len(dev) == 20
    dev_distance = {}
    for target in prior.READERS:
        dev_distance[target] = {
            src: float(np.mean([r["cells"][f"base_{src}bank_{target}target"]["gallery_rms"] for r in dev]))
            for src in prior.READERS
        }
    anchors = {t: min(v, key=v.get) for t, v in dev_distance.items()}
    split = prior.data.load_split()
    used = set(split["enroll_indices"] + split["test_indices"])
    training_rows, _, familiar = prior.splits()
    used.update(r["sentence"] for r in [*training_rows, *dev, familiar])
    source = prior.SAMPLES.parent
    audit = {}
    for root in [*sorted(source.glob("samples*")), source.parent / "docs", source / "clone", source / "tests"]:
        if not root.is_dir():
            continue
        historical = set()
        for f in root.rglob("*"):
            if not f.is_file() or OUT in f.parents:
                continue
            hits = set(ID.findall(str(f.relative_to(root))))
            if f.suffix.lower() in {".json", ".jsonl", ".csv", ".tsv", ".md", ".py", ".txt", ".html"}:
                hits.update(ID.findall(f.read_text(encoding="utf8", errors="ignore")))
            historical.update(hits)
        used.update(historical)
        audit[str(root.relative_to(source.parent))] = sorted(historical)
    prompts = load_prompt_table()  # File names and text only.
    bdl = prompts["bdl"]
    rms = prompts["rms"]
    normalized = {sid: norm(t) for sid, t in bdl.items()}
    counts = Counter(normalized.values())
    other_counts = Counter(norm(t) for t in rms.values())
    banned = {norm(prompts[s][i]) for s in prior.READERS for i in used if i in prompts[s]}
    eligible = sorted(i for i, words in normalized.items()
                      if i.startswith("b") and int(i[1:]) >= 300 and words
                      and bdl[i] == rms.get(i) and counts[words] == other_counts[words] == 1
                      and i not in used and words not in banned)
    assert len(eligible) >= 20, len(eligible)
    dev_summary = prior.load_json(prior.OUT / "summary.json")
    dev_vowels = sorted(set.intersection(*[set(x["phones"]) for x in dev_summary["vowel_spread"].values()]))
    protocol = dict(
        rule="Before decoding new recordings, choose the lowest 20 eligible IDs from b0300 up. Identical verbatim BDL/RMS text, unique normalized text in each full speaker index; exclude all development, reference, enrollment and previously recorded IDs in the scanned project directories, including other IDs for normalized prior texts.",
        history_scan="All filenames and contents of JSON/JSONL/CSV/TSV/Markdown/Python/TXT/HTML files in the listed sample, experiment code and documentation directories. Undocumented listening history cannot be determined from files.",
        scanned_ids=audit, excluded_ids=sorted(used), eligible_count=len(eligible),
        dev_ids=[r["sentence"] for r in dev],
        dev_artifact_sha256=hashlib.sha256((prior.OUT / "metrics.json").read_bytes()).hexdigest(),
        anchor_selection="For each target, minimize mean uncorrected source-to-own-center distance on the previous 20 texts, using the same independent 40-text real gallery. No adjustment after opening this test.",
        dev_source_distance=dev_distance, anchors=anchors, fit_ids=[r["sentence"] for r in training_rows],
        candidates="Reuse the 40-text difference estimator, 9-phase text/context matching and strength. Baseline, symmetric halves, and chosen anchor held fixed with full predicted correction applied to the other source.",
        evaluation="BDL carrier. Whole-utterance distance and matched-text reconstruction, centered spectral source/target differences, target-axis projection and nearest-gallery labels. Vowel spread and energy against the 20-text natural vowel gallery; development phones frozen and at least four fresh texts per cell required.",
        dev_vowels=dev_vowels, rows=[dict(sentence=i, text=bdl[i]) for i in eligible[:20]])
    prior.write_json(path, protocol)
    return protocol


def summarize(rows, protocol):
    gallery = prior.load_json(prior.SAMPLES / "timbre_coupling_contrast/distribution_vectors.json")["gallery"]
    gallery = {p: gallery[p] for p in protocol["dev_vowels"]}
    summary = prior.summarize(rows, gallery)
    checks = {}
    draws = np.random.default_rng(2817).integers(len(rows), size=(5000, len(rows)))
    for target, anchor in protocol["anchors"].items():
        changed = next(s for s in prior.READERS if s != anchor)
        table = {}
        for src in (anchor, changed):
            for field in ("gallery_rms", "take_mel"):
                values = {mode: np.array([r["cells"][f"{mode}_{src}bank_{target}target"][field] for r in rows])
                          for mode in prior.MODES}
                delta = values["new"] - values["base"]
                table[f"{src}_{field}"] = dict(
                    means={m:float(v.mean()) for m, v in values.items()},
                    new_minus_base_ci95=np.quantile(delta[draws].mean(1), [.025, .975]).tolist(),
                    n_better=int((delta < 0).sum()))
        checks[target] = dict(anchor=anchor, changed=changed, cells=table)
    counts = {}
    for mode in prior.MODES:
        counts[mode] = {}
        for target in prior.READERS:
            for src in prior.READERS:
                axes = np.array([r["cells"][f"{mode}_{src}bank_{target}target"]["axis"] for r in rows])
                counts[mode][f"{src}bank_{target}target"] = int(((axes > .5) == (target == "rms")).sum())
    summary.update(by_target=checks, nearest_center_counts=counts,
                   changed_source_vowel_intervals=vowel_intervals(rows, gallery, protocol, summary))
    return summary


def vowel_intervals(rows, gallery, protocol, summary):
    """Conditional paired delete-one-text interval; retain the full sample's eligible phones."""
    result = {}
    for target, anchor in protocol["anchors"].items():
        source = next(s for s in prior.READERS if s != anchor)
        base = f"base_{source}bank_{target}target"
        new = f"new_{source}bank_{target}target"
        full = summary["vowel_spread"]
        phones = list(full[base]["phones"])
        assert set(phones) == set(full[new]["phones"])
        replicas = []
        for skip in range(len(rows)):
            deltas = []
            for phone in phones:
                ref = np.array(list(gallery[phone].values()))[:, list(prior.READERS).index(target)]
                natural_spread = pdist(ref).mean()
                measures = []
                for tag in (base, new):
                    pts = [r["vowels"][tag][phone] for j, r in enumerate(rows)
                           if j != skip and phone in r["vowels"][tag]]
                    spread = pdist(pts).mean()
                    measures.append(np.array([spread / natural_spread,
                                              2 * cdist(pts, ref).mean() - spread - natural_spread]))
                deltas.append(measures[1] - measures[0])
            replicas.append(np.mean(deltas, axis=0))
        stderr = np.std(replicas, axis=0, ddof=0) * np.sqrt(len(rows) - 1)
        intervals = {}
        for j, key in enumerate(("mean_spread_ratio", "mean_energy_to_own")):
            diff = full[new][key] - full[base][key]
            intervals[key] = dict(delta=diff, approx_ci95=[diff-1.96*stderr[j], diff+1.96*stderr[j]])
        result[target] = dict(phones=phones, missing=sorted(set(protocol["dev_vowels"]) - set(phones)),
                              changed_source=source, intervals=intervals)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    protocol = freeze()
    print("locked", protocol["anchors"], protocol["rows"][0], "eligible", protocol["eligible_count"], flush=True)
    train, _, _ = prior.splits()
    assert [r["sentence"] for r in train] == protocol["fit_ids"]
    banks = {s: prior.AcousticKnowledgeEnStage10.load(prior.MATCHED / f"bank_{s}.npz") for s in prior.READERS}
    studio = prior.PhoneCapture()
    table = prior.fit(studio, banks, train)
    centers, gids, _ = prior.real_centers()
    assert not gids & {r["sentence"] for r in protocol["rows"]}
    natural = prior.recordings(protocol["rows"])
    rows = []
    for idx, item in enumerate(protocol["rows"]):
        result = prior.trial(studio, banks, table, item, centers, natural, idx == 0,
                             anchors=protocol["anchors"], directory=OUT)
        rows.append(result)
        prior.write_json(OUT / "metrics.json", rows)
        print("confirm", idx + 1, item["sentence"], flush=True)
    prior.write_json(OUT / "summary.json", summarize(rows, protocol))


if __name__ == "__main__":
    main()
