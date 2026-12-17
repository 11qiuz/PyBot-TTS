"""Run the frozen local evaluators on saved speech. Never imported by synthesis."""

from __future__ import annotations

import argparse
from pathlib import Path

from tools.naturalness.cyber_r3.checks import run as check_clones, summarize
from tools.naturalness.cyber_r3.common import read, save, sha, SPEAKERS

from .corpus import OUT


def manifest(out, groups):
    data = {}
    for name in groups:
        rows = read(out / "mf" / (name + ".json"))
        if not rows or len({(r["sp"], r["uid"]) for r in rows}) != len(rows):
            raise ValueError(f"Missing or duplicate data in {name}")
        for r in rows:
            rel = Path("wavs") / name / (r["sp"] + "_" + r["uid"] + ".wav")
            if r["wav"] != rel.as_posix() or sha(out / rel) != r["sha256"]:
                raise ValueError(f"Inconsistent recording {r['wav']}")
        data[name] = rows
    return data


def check_studio(out, data):
    """Single native speaker, with no claim or measurement of clone identity."""
    import torch
    from tools.naturalness.zh_nat_p6_bank import normalize_zh_cer_text
    from tools.judge.judge_cli import JudgeModels, _edit_distance, load_audio_16k_mono

    torch.set_num_threads(2)
    model = JudgeModels(load_asr=True, sv2="campplus")
    backend = [model.whisper_device, model.whisper_compute_type]
    for name, rows in data.items():
        scores = []
        for r in rows:
            if r["sp"] != "studio":
                raise ValueError("Only native performances belong in this comparison")
            dest = out / "scores" / "checks" / name / (Path(r["wav"]).stem + ".json")
            s = read(dest) if dest.is_file() else {}
            if (s.get("sha256"), s.get("text"), s.get("backend")) != (r["sha256"], r["text"], backend):
                prediction = model.transcribe(load_audio_16k_mono(out / r["wav"]), "zh")
                if backend != [model.whisper_device, model.whisper_compute_type]:
                    raise RuntimeError("Whisper backend changed")
                text = normalize_zh_cer_text(r["text"])
                actual = normalize_zh_cer_text(prediction)
                s = dict(
                    **r,
                    backend=backend,
                    prediction=prediction,
                    edits=int(_edit_distance(text, actual)),
                    n=len(text),
                )
                save(dest, s)
            scores.append(s)
        report = dict(backend=backend, means=summarize(scores), rows=scores)
        save(out / "checks" / (name + ".json"), report)
        print(name, report["means"], flush=True)


def run(out, groups, stage, threads=3, *, prior_dev=False):
    if prior_dev:
        from .release_data import grid

        if groups != ["dev10_Rebuilt"] or stage not in ("physics", "mos"):
            raise ValueError("Prior score supplementation is only for DEV10 v4 physics and MOS")
        data = {"dev10_Rebuilt": grid(out, out, "dev10", "Rebuilt")[2]}
    else:
        data = manifest(out, groups)
    if stage == "checks":
        studios = {k: v for k, v in data.items() if v[0]["sp"] == "studio"}
        cloned = {k: v for k, v in data.items() if k not in studios}
        if cloned:
            for k, rows in cloned.items():
                ids = [(r["uid"], r["text"]) for r in rows if r["sp"] == SPEAKERS[0]]
                expected = [(sp, uid, text) for sp in SPEAKERS for uid, text in ids]
                if [(r["sp"], r["uid"], r["text"]) for r in rows] != expected:
                    raise ValueError(f"Incomplete clone grid {k}")
            check_clones(out, cloned, list(cloned))
        if studios:
            check_studio(out, studios)
    else:
        from tools.naturalness.cyber_r3.collect import collect

        collect(out, stage, threads=threads, groups=groups, manifest=data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["checks", "quality", "w2v", "mos", "physics"])
    p.add_argument("groups", nargs="+")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--prior-dev", action="store_true")
    a = p.parse_args()
    run(a.out, a.groups, a.stage, a.threads, prior_dev=a.prior_dev)
