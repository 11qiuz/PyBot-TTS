"""Run offline recording quality, speaker and intelligibility checks for M15."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from exp_20_pybot_larynx import REPO_ROOT

from .m15_lj import file_sha, speech_file
from .m15_lj_data import OUT, rank, read_json, write_json
from .m15_lj_model import MODES

CACHE = REPO_ROOT.parent / ".cache"


def add_eval_site():
    path = REPO_ROOT.parent / ".venvs/pybot-eval-site"
    if path.is_dir():
        sys.path.append(str(path))


def quality(out):
    from .m14_ruler import decode
    from .m14_ruler_dnsmos import load_model, predict

    weights = CACHE / "m14-dnsmos-model-v8.onnx"
    model = load_model(weights)
    heldout = read_json(out / "heldout/scores.json")["rows"]
    repeats = read_json(out / "repeats.json")["rows"]
    oracle = read_json(out / "oracle.json")["rows"]

    def measure(records, folder, labels):
        return [{"id": r["id"], "p808": {k: predict(model, decode(folder / r["id"] / f"{k}.wav"))
                  for k in labels}} for r in records]

    predictions = {
        "weights_sha256": file_sha(weights),
        "heldout": measure(heldout, out / "heldout/wavs", ("human", "c0", *MODES)),
        "repeats": measure(repeats, out / "repeat_wavs", ("human", "c0", "roundtrip", "mixed", "other_full")),
        "oracle": [{"id": r["id"], "p808": predict(model, decode(out / "oracle_wavs" / f"{r['id']}.wav"))}
                   for r in oracle],
    }
    write_json(out / "quality.json", predictions)
    print(f"Scored {len(heldout)} texts and {len(repeats)} repeated-reading directions with P.808", flush=True)


def speaker(out, *, waves_dir=None, modes=("human", "c0", *MODES)):
    import torch
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import FetchConfig, LocalStrategy
    from tools.judge.judge_cli import JudgeModels, load_audio_16k_mono

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source = CACHE / "speechbrain/ecapa"
    model = EncoderClassifier.from_hparams(
        source=source.as_posix(), savedir=str(out / "ecapa_eval"),
        overrides={"pretrained_path": source.as_posix(), "pretrainer": {"paths": {
            "label_encoder": (source / "label_encoder.ckpt").as_posix(),
        }}},
        local_strategy=LocalStrategy.COPY, fetch_config=FetchConfig(allow_network=False), run_opts={"device": "cpu"},
    )
    model.eval()
    context = SimpleNamespace(ecapa=model)
    split = read_json(out / "split.json")
    # These recording texts are independent of the listening and heldout prompts.
    refs = sorted(split["fit_ids"], key=rank)[:12]
    center = np.mean([JudgeModels.embed(context, load_audio_16k_mono(speech_file(uid))) for uid in refs], axis=0)
    center /= np.linalg.norm(center)
    rows = []
    root = waves_dir if waves_dir is not None else out / "heldout/wavs"
    for trial in split["heldout"]:
        base = root / trial["id"]
        sims = {name: float(JudgeModels.embed(context, load_audio_16k_mono(base / f"{name}.wav")) @ center)
                for name in modes}
        rows.append({"id": trial["id"], "cosine": sims})
    write_json(out / "speaker.json", {"reference_ids": refs, "rows": rows})
    print(f"Scored {len(rows)} texts against 12 separate LJSpeech recordings", flush=True)


def clarity(out, quick=False):
    from faster_whisper import WhisperModel
    from tools.judge.judge_cli import _edit_distance, load_audio_16k_mono, normalize_for_wer

    root = CACHE / "whisper/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots"
    cache, = [p for p in root.iterdir() if (p / "model.bin").is_file() and (p / "tokenizer.json").is_file()]
    model = WhisperModel(str(cache), device="cpu", compute_type="int8", cpu_threads=2, num_workers=1,
                         local_files_only=True)
    split = read_json(out / "split.json")
    options = dict(language="en", beam_size=1, best_of=1, vad_filter=False, max_new_tokens=64,
                   condition_on_previous_text=False, temperature=0.)
    rows = []
    cases = split["heldout"]
    modes = ("human", "baseline", "mean", "independent", "joint")
    if quick:
        cases = [r for r in cases if r["id"] in split["listen_ids"]]
        modes = ("baseline", "joint")
    for trial in cases:
        ref = normalize_for_wer(trial["text"])
        judgments = {}
        base = out / "heldout/wavs" / trial["id"]
        for name in modes:
            segments, _ = model.transcribe(load_audio_16k_mono(base / f"{name}.wav"), **options)
            hyp = "".join(seg.text for seg in segments).strip()
            judgments[name] = {"transcript": hyp, "errors": _edit_distance(ref, normalize_for_wer(hyp))}
            if quick:
                print(f"Transcribed {trial['id']} {name}", flush=True)
        rows.append({**trial, "words": len(ref), "results": judgments})
        if len(rows) % 4 == 0:
            print(f"Transcribed {len(rows) * len(modes)} of {len(cases) * len(modes)} heldout WAVs", flush=True)
    summary = {name: sum(r["results"][name]["errors"] for r in rows) / sum(r["words"] for r in rows) for name in modes}
    path = out / ("clarity-quick.json" if quick else "clarity.json")
    write_json(path, {"model": cache.name, "corpus_word_error": summary, "rows": rows})
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("quality", "speaker", "clarity"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--quick", action="store_true", help="Check only the two preselected sentences with Whisper")
    args = parser.parse_args()
    add_eval_site()
    if args.action == "clarity":
        clarity(args.out, quick=args.quick)
    else:
        {"quality": quality, "speaker": speaker}[args.action](args.out)


if __name__ == "__main__":
    main()
