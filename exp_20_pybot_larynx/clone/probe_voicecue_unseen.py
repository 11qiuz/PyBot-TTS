"""Confirm the frozen voiced predictors on the next previously unused matched texts."""

from collections import Counter
import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import pdist

from exp_20_pybot_larynx.clone import probe_voicecue_voiced_prediction as predictor
from exp_20_pybot_larynx.clone.probe_arctic_fresh_texts import ID, load_prompt_table, norm
from exp_20_pybot_larynx.clone.probe_timbre_coupling_contrast import reference_wave_vectors
from exp_20_pybot_larynx.clone.synthesize_arctic_phone import synthesize

prior = predictor.prior
OUT = prior.SAMPLES / "voicecue_unseen"
MODES = ("base", "mean", "state", "other_mean", "other_state", "oracle")


def freeze():
    path = OUT / "protocol.json"
    if path.exists():
        return prior.load_json(path)
    old_path = predictor.TRANSFER / "protocol.json"
    old = prior.load_json(old_path)
    source = prior.SAMPLES.parent
    used = set(old["excluded_ids"]) | {r["sentence"] for r in old["rows"]}
    split = prior.data.load_split()
    used.update(split["enroll_indices"])
    used.update(split["test_indices"])
    before = used.copy()
    roots = [*source.glob("samples*"), source.parent / "docs", source / "clone",
             source / "tests", source.parent.parent / "Downloads"]
    extensions = {".json", ".jsonl", ".csv", ".tsv", ".py", ".md", ".txt", ".html"}
    for root in roots:
        if not root.is_dir():
            continue
        for f in root.rglob("*"):
            if not f.is_file() or OUT in f.parents:
                continue
            used.update(ID.findall(str(f.relative_to(root))))
            if f.suffix.lower() in extensions and f.stat().st_mtime >= old_path.stat().st_mtime:
                used.update(ID.findall(f.read_text(encoding="utf8", errors="ignore")))
    prompts = load_prompt_table()
    bdl, rms = (prompts[sp] for sp in prior.READERS)
    counts = [Counter(norm(t) for t in table.values()) for table in (bdl, rms)]
    old_texts = {norm(table[i]) for table in (bdl, rms) for i in used if i in table}
    ids = sorted(i for i, text in bdl.items()
                 if i.startswith("b") and int(i[1:]) >= 300 and i not in used and text == rms.get(i)
                 and norm(text) and norm(text) not in old_texts
                 and all(c[norm(text)] == 1 for c in counts))
    assert len(ids) >= 12, ids
    p = dict(rule="First 12 matching, unique transcript IDs by ascending ID >= b0300. Inherit the prior "
                  "transfer protocol's exclusions and its 20 tests, scan experiment artifact filenames "
                  "and newer text/metadata contents before accessing the new audio. Undocumented use "
                  "cannot be ruled out; this is distinct from all identified enroll/gallery/test texts.",
             used=sorted(used), extra_excluded=sorted(used-before), eligible_count=len(ids),
             rows=[dict(sentence=i, text=bdl[i]) for i in ids[:12]],
             design="All baseline, mean, and state predictions and controls are unchanged from the "
                    "48-text voiced prediction experiment. Oracle reads the same take only for scoring. "
                    "Group by speaker and text, include all 12 sentences. Vowel spread is summarized "
                    "on the previously frozen vowel list only with >=4 test and 4 reference texts.",
             train=prior.load_json(predictor.OUT/"protocol.json")["training"],
             predictor_sha256=hashlib.sha256(Path(predictor.__file__).read_bytes()).hexdigest(),
             transfer_sha256=hashlib.sha256(old_path.read_bytes()).hexdigest(),
             vowel_list=old["dev_vowels"])
    prior.write_json(path, p)
    return p


def summarize(rows, protocol):
    gallery = prior.load_json(prior.SAMPLES / "timbre_coupling_contrast/distribution_vectors.json")["gallery"]
    samples = np.random.default_rng(302901).integers(0, len(rows), size=(10000,len(rows)))
    result = {}
    for i, sp in enumerate(prior.READERS):
        ratings = [r["speakers"][sp] for r in rows]
        summary = {}
        for field in ("to_oracle", "take_mel", "gallery"):
            data = {m: np.array([x["cells"][m][field] for x in ratings]) for m in MODES}
            summary[field] = {m: dict(mean=float(arr.mean()), lower_than_base=int((arr < data["base"]).sum()))
                              for m, arr in data.items()}
            comparisons = {}
            for mode, control in (("mean", "base"), ("state", "base"), ("state", "mean"),
                                  ("mean", "other_mean"), ("state", "other_state")):
                diff = data[mode] - data[control]
                comparisons[mode+"_minus_"+control] = dict(
                    difference=float(diff.mean()), lower=int((diff < 0).sum()),
                    ci95=np.quantile(diff[samples].mean(axis=1), (.025,.975)).tolist())
            summary[field]["paired"] = comparisons
        spread = {}
        recorded_file = OUT / "recorded_vowels.json"
        recorded = prior.load_json(recorded_file) if recorded_file.is_file() else {}
        for p in protocol["vowel_list"]:
            subset = [r for r in rows if all(p in r["speakers"][sp]["cells"][m]["vowels"] for m in MODES)
                      and (not recorded or p in recorded[r["sentence"]][sp])]
            cells = [r["speakers"][sp]["cells"] for r in subset]
            gt = np.array(list(gallery[p].values()))[:, i]
            if min(len(gt), len(cells)) < 4:
                continue
            denom = pdist(gt).mean()
            spread[p] = dict(n=len(cells), reference_n=len(gt),
                             relative={m:float(pdist([c[m]["vowels"][p] for c in cells]).mean()/denom)
                                       for m in MODES})
            if recorded:
                spread[p]["relative"]["recorded"] = float(pdist(
                    [recorded[r["sentence"]][sp][p] for r in subset]).mean()/denom)
        summary["vowel_spread"] = dict(phones=spread, equal_phone_mean={
            m: float(np.mean([v["relative"][m] for v in spread.values()]))
            for m in next(iter(spread.values()))["relative"]
        } if spread else {})
        result[sp] = summary
    return result


def save_models(models, protocol):
    keys = sorted(models)
    names = ("offset", "scale", "z_mean", "mean", "ridge", "shrink")
    arrays = {name: np.stack([models[k][i] for k in keys]) for i, name in enumerate(names)}
    np.savez_compressed(OUT/"voiced_48_models.npz", keys=np.array(keys), **arrays,
                        training=np.array(protocol["train"]), code_sha256=protocol["predictor_sha256"])


def reference_vowels():
    protocol = prior.load_json(OUT / "protocol.json")
    takes = prior.recordings(protocol["rows"])
    studio = prior.PhoneCapture()
    vectors = {}
    for r in protocol["rows"]:
        sid = r["sentence"]
        synthesize(r["text"], "bdl", studio=studio)
        vectors[sid] = {}
        for sp in prior.READERS:
            vals, _ = reference_wave_vectors(studio.control, studio.spans, studio.clip.samples, takes[sp, sid])
            vectors[sid][sp] = {p: v.tolist() for p, v in vals.items()}
    prior.write_json(OUT / "recorded_vowels.json", vectors)


def main(cache_only=False):
    OUT.mkdir(exist_ok=True)
    protocol = freeze()
    prior.write_json(OUT / "swap_control.json", dict(
        assignment="Each target's own baseline control receives either its own or the other "
                   "reader's per-phone learned corrections; all six conditions use the same frozen IDs. "
                   "This intervention was added before evaluation audio was loaded.",
        predictor_sha256=protocol["predictor_sha256"]))
    print("frozen", [r["sentence"] for r in protocol["rows"]], flush=True)
    enrollment = prior.data.by_key(prior.data.load_manifest())
    whole_train = [r["id"] for r in prior.load_json(prior.MATCHED/"training.json")["selected"]]
    ids = [whole_train[i] for i in np.linspace(0,len(whole_train)-1,48).round().astype(int)]
    assert ids == protocol["train"]
    assert hashlib.sha256(Path(predictor.__file__).read_bytes()).hexdigest() == protocol["predictor_sha256"]
    train = [dict(sentence=i, text=enrollment["bdl",i]["text"]) for i in ids]
    centers, gallery, _ = prior.real_centers()
    calibration_ids, _, _ = prior.splits()
    tests = protocol["rows"]
    assert not {r["sentence"] for r in tests} & (set(whole_train) | gallery |
               {r["sentence"] for r in calibration_ids} | set(protocol["used"]))
    banks = {s: prior.AcousticKnowledgeEnStage10.load(prior.MATCHED / f"bank_{s}.npz") for s in prior.READERS}
    studio = prior.PhoneCapture()
    calibration = prior.fit(studio, banks, calibration_ids)
    models = predictor.learn(studio, banks, calibration, train, enrollment)
    save_models(models, protocol)
    if cache_only:
        print("cached target/phone rows", len(models), flush=True)
        return
    takes = prior.recordings(tests)
    with patch.object(predictor, "OUT", OUT):
        rows = [predictor.trial(studio, banks, calibration, models, r, takes, centers, i == 0,
                                swap_personal_tables=True)
                for i, r in enumerate(tests)]
    if not (OUT / "recorded_vowels.json").is_file():
        reference_vowels()
    summary = summarize(rows, protocol)
    prior.write_json(OUT / "results.json", dict(rows=rows, summary=summary))
    prior.write_json(OUT / "summary.json", summary)


if __name__ == "__main__":
    opts = argparse.ArgumentParser(description=__doc__)
    opts.add_argument("--cache-only", action="store_true")
    opts.add_argument("--reference-vowels", action="store_true")
    args = opts.parse_args()
    if args.reference_vowels:
        reference_vowels()
    else:
        main(args.cache_only)
