"""Ablate donor-average corrections on development, then measure the frozen choice."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import SR
from . import probe_paired_timbre as run
from .paired_timbre_model import SharedTimbreModel, TrainingUtterance


# alpha*own_delta - beta*common_delta. The last candidate leaves half the common delta.
VARIANTS = {"personal_half": (0.5, 0.5), "personal_full": (1.0, 1.0),
            "full_minus_half_common": (1.0, 0.5)}


def trained(split):
    digest = hashlib.sha256(json.dumps(split, sort_keys=True).encode())
    for filename in ("paired_timbre_carrier.py", "profile.py", "xling_profile.py", "probe_paired_timbre.py"):
        digest.update(Path(__file__).with_name(filename).read_bytes())
    cache = run.OUT / "train_cache" / digest.hexdigest()[:16]
    enrollment, pairs = {}, []
    for speaker in split["speakers"]["train"]:
        with np.load(cache / f"{speaker}.npz", allow_pickle=False) as records:
            enrollment[speaker] = records["enrollment"]
            for i in range(len(split["ids"]["train"])):
                pairs.append(TrainingUtterance(speaker, records[f"x{i}"], records[f"y{i}"], records[f"m{i}"]))
    model = SharedTimbreModel.fit(pairs, enrollment)
    return model, [model.describe(pool) for pool in enrollment.values()]


def summarize(acoustic, identity, speakers):
    result = {}
    for variant, metrics in identity["variants"].items():
        rows = [r for r in acoustic if r["variant"] == variant]
        summary = {
            "mel_lsd_db": float(np.mean([r["mel_lsd_db"] for r in rows])),
            "target_sim": metrics["target_sim"]["mean"],
            "margin": metrics["margin"]["mean"],
            "by_speaker": {},
        }
        for s in speakers:
            individual = metrics["by_speaker"][s]
            summary["by_speaker"][s] = {
                "mel_lsd_db": float(np.mean([r["mel_lsd_db"] for r in rows if r["speaker"] == s])),
                "target_sim": individual["target_sim"]["mean"], "margin": individual["margin"]["mean"],
            }
        result[variant] = summary
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locked-test", action="store_true",
                        help="Evaluate only the previously selected personal_half at 12/3 shots.")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    stage = "test" if args.locked_test else "dev"
    directory = (args.out or run.OUT / f"contrast_{stage}").resolve()
    split = json.loads((run.OUT / "protocol.json").read_text(encoding="utf8"))
    model, donors = trained(split)
    speakers = split["speakers"][stage]
    ids = split["ids"][stage]
    if len(ids) != len(set(ids)) or len(ids) != (20 if args.locked_test else 8):
        raise ValueError(f"Unexpected number of independent {stage} utterances.")
    if args.locked_test:
        selection = json.loads((run.OUT / "contrast_dev" / "summary.json").read_text(encoding="utf8"))
        if selection["selected"] != "personal_half":
            raise ValueError("The prespecified personal_half did not qualify on development.")
        budgets = (12, 3)
        variants = {"personal_half_12": (0.5, 0.5), "personal_half_3": (0.5, 0.5),
                    "wrong_descriptor_half_12": (0.5, 0.5)}
    else:
        budgets = (12,)
        variants = VARIANTS
    bases = {f"p3c_{n}" for n in budgets}
    prior = run.OUT / stage
    acoustic = [r for r in json.loads((prior / "acoustic.json").read_text(encoding="utf8"))
                if r["variant"] in bases]
    manifest = json.loads((prior / "manifest.json").read_text(encoding="utf8"))
    manifest["items"] = [r for r in manifest["items"] if r["variant"] in bases]
    manifest["variant_baselines"] = {"p3c_3": "p3c_3", "personal_half_3": "p3c_3"} if args.locked_test else {}
    run.write_json(directory / "protocol.json", {"candidates": variants, "ids": ids, "speakers": speakers,
                                                  "training_speakers": split["speakers"]["train"],
                                                  "selection": "locked personal_half" if args.locked_test else
                                                  "lowest dB among pooled dB, target, margin all improving"})
    targets = {}
    for s in speakers:
        for n in budgets:
            profile, pool = run.enroll(s, split["ids"][f"{stage}_enroll"][:n])
            targets[s, n] = profile, model.describe(pool)
    for uid in ids:
        text = split["texts"][uid]
        carrier = run.carrier_for(uid, text)
        for (s, n), (profile, descriptor) in targets.items():
            baseline = run.p3c_baseline(carrier, profile)
            x = run.mel_shape(baseline)
            own = model.predict(x, descriptor, baseline.voiced) - x
            common = np.mean([model.predict(x, d, baseline.voiced) - x for d in donors], axis=0)
            real = run._decode_24k(run.audio_path(s, uid))
            reference = run.mel_frames(run.visible_wave(real), SR)
            if args.locked_test:
                names = [f"personal_half_{n}"]
                if n == 12:
                    names.append("wrong_descriptor_half_12")
            else:
                names = list(variants)
            for name in names:
                alpha, beta = variants[name]
                delta = own
                if name == "wrong_descriptor_half_12":
                    other = next(t for t in speakers if t != s)
                    delta = model.predict(x, targets[other, n][1], baseline.voiced) - x
                ctrl = run.set_mel_shape(baseline, x + alpha * delta - beta * common)
                wave = run.render_locked(carrier, ctrl)
                path = directory / "wavs" / name / s / f"{uid}.wav"
                path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(path), wave, SR, subtype="PCM_16")
                row = {"speaker": s, "uid": uid, "variant": name, "text": text}
                manifest["items"].append({**row, "wav": str(path)})
                acoustic.append({**row, "mel_lsd_db": run.score(reference, run.visible_wave(wave))})
        print("Rendered", uid, flush=True)
    run.write_json(directory / "manifest.json", manifest)
    run.write_json(directory / "acoustic.json", acoustic)
    subprocess.run([sys.executable, "-B", "-m", "tools.judge.score_paired_timbre",
                    str(directory / "manifest.json"), "--out", str(directory / "identity.json")],
                   cwd=run.REPO, env={**os.environ, **run.EVAL_PYTHON_ENV}, check=True)
    identity = json.loads((directory / "identity.json").read_text(encoding="utf8"))
    summaries = summarize(acoustic, identity, speakers)
    if args.locked_test:
        run.write_json(directory / "summary.json", {"locked": "personal_half", "test": summaries})
        print(json.dumps(summaries, indent=2))
        return
    b = summaries["p3c_12"]
    passed = [k for k in VARIANTS if summaries[k]["mel_lsd_db"] < b["mel_lsd_db"]
              and summaries[k]["target_sim"] > b["target_sim"] and summaries[k]["margin"] > b["margin"]]
    selected = min(passed, key=lambda k: summaries[k]["mel_lsd_db"]) if passed else None
    result = {"selected": selected, "dev": summaries}
    run.write_json(directory / "summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
