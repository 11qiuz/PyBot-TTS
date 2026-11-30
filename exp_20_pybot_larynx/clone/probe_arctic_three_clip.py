"""Select a regularized three-clip correction inside BDL/RMS enrollment; confirm on fresh texts."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.arctic_spectral_calibration import ArcticCalibration, BroadRegression
from exp_20_pybot_larynx.clone.prepare_bdl_rms_audio import CACHE
from exp_20_pybot_larynx.clone.probe_arctic_new_speaker import ROOT as PREVIOUS, normalize
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import build_model, evaluate, load_json, write_json
from exp_20_pybot_larynx.clone.profile import extract_clone_profile_from_wavs
from pybot_webui import engine

OUT = data.OUT.parent / "arctic_three_clip"
CONFIG = {name + str(int(s*100)): (name, s)
          for name in ("full", "broad", "static") for s in (.25, .5, 1.)}


class ThreeClip:
    def __init__(self, examples):
        self.full = ArcticCalibration.fit(examples)
        self.broad = ArcticCalibration.fit(examples, regression=BroadRegression)

    def apply(self, control, mode, strength):
        model = self.broad if mode == "broad" else self.full
        return model.apply(control, "static" if mode == "static" else "dynamic", strength)


def run(sp, part):
    OUT.mkdir(exist_ok=True)
    if part == "dev":
        enroll = data.load_split()["enroll_indices"]
        order = np.random.default_rng(20261129).permutation(enroll)
        items = data.by_key(data.load_manifest())
        test = list(order[:8])
        triples = [list(order[8:11]), list(order[11:14])]
        modes = list(CONFIG)
    else:
        split = load_json(OUT / f"split_{sp}.json")
        items = {(sp,r["sentence"]): r for r in split["items"]}
        triples, test = [split["enrollment"]], split["test"]
        choice = load_json(OUT / "locked.json")["choice"]
        modes = list(dict.fromkeys(([choice] if choice != "studio" else []) + ["full100"]))
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    rows = []
    for train in triples:
        assert len(set(train)) == 3 and set(train).isdisjoint(test)
        profile = extract_clone_profile_from_wavs([data.REPO / items[sp, s]["path"] for s in train],
                                                  name=sp, profile_id=sp)
        calibrated = build_model(studio, profile, items, sp, train, "output", fit=ThreeClip)
        for row in evaluate(studio, profile, items, sp, test, calibrated, modes, "swap", params=CONFIG):
            rows.append(dict(train=train, **row))
    means = {metric: {k: np.mean([r[metric][k] for r in rows]) for k in rows[0][metric]}
             for metric in ("scores", "below_6khz_db")}
    write_json(OUT / f"{part}_{sp}.json", dict(means=means, rows=rows))
    print(sp, part, means, flush=True)


def prepare(sp):
    folder = OUT / sp
    folder.mkdir(parents=True, exist_ok=True)
    excluded = {normalize(i["text"]) for i in data.load_manifest()["items"]}
    for s in ("clb", "awb"):
        prior = load_json(PREVIOUS / s / "split.json")
        excluded.update(normalize(r["text"]) for r in prior["items"])
    table = pq.ParquetFile(next(CACHE.glob(f"{sp}-*.parquet")))
    texts = {}
    for r in table.read(columns=["text", "file"]).to_pylist():
        sid = Path(r["file"]).stem.split("-")[-1]
        if sid.startswith("b") and normalize(r["text"]) not in excluded:
            texts[sid] = r["text"].strip()
            excluded.add(normalize(r["text"]))
    order = np.random.default_rng(20261131).permutation(sorted(texts))
    test = list(order[:24])
    if sp in ("clb", "awb"):
        prior = load_json(PREVIOUS / sp / "split.json")
        enrollment = prior["enrollment"][:3]
        items = [r for r in prior["items"] if r["sentence"] in enrollment]
        keep = set(test)
    else:
        enrollment = list(order[24:27])
        items = []
        keep = set(test + enrollment)
    for batch in table.iter_batches(columns=["file","audio"], batch_size=24):
        for r in batch.to_pylist():
            sid = Path(r["file"]).stem.split("-")[-1]
            if sid in keep:
                path = folder / f"{sp}_{sid}.wav"
                path.write_bytes(r["audio"]["bytes"])
                items.append(dict(speaker=sp, sentence=sid, text=texts[sid], path=str(path.relative_to(data.REPO))))
    assert len(items) == 27 and len({normalize(r["text"]) for r in items}) == 27
    write_json(OUT / f"split_{sp}.json", dict(items=items, test=test, enrollment=enrollment))


def lock():
    rows = [r for sp in data.SPEAKERS for r in load_json(OUT / f"dev_{sp}.json")["rows"]]
    means = {k: np.mean([r["scores"][k] for r in rows]) for k in rows[0]["scores"]}
    choice = min(means, key=means.get)
    write_json(OUT / "locked.json", dict(choice=choice, fullband_development_means=means,
              selection="lowest full-band mean over 2 speakers x 2 fixed enrollment triples x 8 dev texts, including Studio bypass"))
    print(choice, means)


def report():
    choice = load_json(OUT / "locked.json")["choice"]
    previous = set()
    for sp in ("awb","clb"):
        previous.update(normalize(r["text"]) for r in load_json(PREVIOUS / sp / "split.json")["items"])
    previous.update(normalize(r["text"]) for r in data.load_manifest()["items"])
    by_speaker = {}
    for sp in ("clb","awb","ksp"):
        rows = load_json(OUT / f"fresh_{sp}.json")["rows"]
        assert len(rows) == 24 and not previous.intersection(normalize(r["text"]) for r in rows)
        summary = {}
        for metric in ("scores","below_6khz_db"):
            values = {k: np.array([r[metric][k] for r in rows]) for k in rows[0][metric]}
            gains = values["studio"] - values[choice]
            draws = np.random.default_rng(20261129).integers(24, size=(8000, 24))
            summary[metric] = dict(means={k: a.mean() for k,a in values.items()}, gain=gains.mean(),
                                    improved=int((gains > 0).sum()),
                                    gain_ci95=np.quantile(gains[draws].mean(1), [.025,.975]).tolist())
        by_speaker[sp] = summary
    result = dict(choice=choice, n_fresh=72, per_speaker=by_speaker,
                  limits="Fixed three-clip enrollment for each reader. Selection used only BDL/RMS. "
                         "24 entirely fresh text prompts per reader, not used in prior CLB/AWB tests or BDL/RMS setup. "
                         "Across readers the same text can occur; intervals resample texts within a single speaker.")
    write_json(OUT / "summary.json", result)
    print(by_speaker)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("prepare","dev","lock","fresh","report"))
    parser.add_argument("--speaker")
    args = parser.parse_args()
    if args.part == "report":
        report()
    elif args.part == "lock":
        lock()
    elif args.part == "prepare":
        prepare(args.speaker)
    else:
        run(args.speaker, args.part)
