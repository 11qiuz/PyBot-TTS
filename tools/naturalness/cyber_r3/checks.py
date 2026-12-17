"""Independent content and speaker checks for matched DEV utterances only."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from .common import DEFAULT_OUT, PAIRED, SPEAKERS, load_manifest, read, save, sha


def summarize(data):
    n = sum(r["n"] for r in data)
    if n <= 0:
        raise ValueError("No target characters to score")
    means = {}
    for k in ("ecapa", "campp", "ind_ecapa", "ind_campp"):
        vals = [r[k] for r in data if r.get(k) is not None]
        if vals:
            means[k] = float(np.mean(vals))
    return dict(
        count=len(data),
        edits=sum(r["edits"] for r in data),
        n=n,
        cer=100.0 * sum(r["edits"] for r in data) / n,
        **means,
    )


def run(out, mf, groups):
    from tools.naturalness.zh_p9_trajectory_eval import _speakers, _references, _independent
    from tools.naturalness.zh_nat_p6_bank import normalize_zh_cer_text
    from tools.judge.judge_cli import JudgeModels, _edit_distance, load_audio_16k_mono, _l2_norm
    import torch

    torch.set_num_threads(2)
    speakers = _speakers("dev")
    if set(speakers) != set(SPEAKERS) or any(r["sp"] not in speakers for g in groups for r in mf[g]):
        raise ValueError("Unknown speaker")
    other = _independent(speakers)
    model = JudgeModels(load_asr=True, sv2="campplus")
    backend = (model.whisper_device, model.whisper_compute_type)
    refs, ref_hash = {}, {}
    for sp in SPEAKERS:
        for independent, paths in enumerate((_references(speakers[sp]), other[sp])):
            if not paths:
                continue
            audios = [load_audio_16k_mono(path) for path in paths]
            refs[sp, independent] = [
                _l2_norm(np.mean([fn(y) for y in audios], axis=0)) for fn in (model.embed, model.embed_sv2)
            ]
            ref_hash[f"{sp}_{independent}"] = [sha(p) for p in paths]
    source = hashlib.sha256(repr((ref_hash, backend)).encode()).hexdigest()
    for group in groups:
        result = []
        for item in mf[group]:
            sp = item["sp"]
            path = out / item["wav"]
            key = item["sha256"]
            if sha(path) != key:
                raise ValueError(f"Changed input {path}")
            dest = out / "scores" / "checks" / group / (path.stem + ".json")
            row = read(dest) if dest.is_file() else {}
            if (row.get("sha256"), row.get("source"), row.get("text")) != (key, source, item["text"]):
                y = load_audio_16k_mono(path)
                prediction = model.transcribe(y, "zh")
                if backend != (model.whisper_device, model.whisper_compute_type):
                    raise RuntimeError("ASR device changed during evaluation")
                target = normalize_zh_cer_text(item["text"])
                actual = normalize_zh_cer_text(prediction)
                row = dict(
                    sp=sp,
                    uid=item["uid"],
                    text=item["text"],
                    prediction=prediction,
                    n=len(target),
                    edits=int(_edit_distance(target, actual)),
                    sha256=key,
                    source=source,
                )
                ec, ca = model.embed(y), model.embed_sv2(y)
                for ind, prefix in enumerate(("", "ind_")):
                    if (sp, ind) in refs:
                        r1, r2 = refs[sp, ind]
                        row[prefix + "ecapa"] = float(ec @ r1)
                        row[prefix + "campp"] = float(ca @ r2)
                save(dest, row)
            result.append(row)
        by_voice = {sp: summarize([r for r in result if r["sp"] == sp]) for sp in SPEAKERS}
        by_text = {
            uid: summarize([r for r in result if r["uid"] == uid])
            for uid in sorted({r["uid"] for r in result})
        }
        report = dict(
            backend=backend,
            reference_sha256=ref_hash,
            means=summarize(result),
            per_speaker=by_voice,
            per_text=by_text,
            rows=result,
        )
        save(out / "checks" / (group + ".json"), report)
        print(group, report["means"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--groups", nargs="+", choices=PAIRED, default=PAIRED)
    args = parser.parse_args()
    run(args.out, load_manifest(args.out), args.groups)
