"""Uniform offline judges for RULER-R1.  Every judge returns a score where higher is better.

Run only in the evaluation environment:
    PYTHONPATH = pybot-eval-site;pybot-ruler-site
Neural packages are imported lazily so the statistics and page builder stay importable.
"""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from exp_20_pybot_larynx import REPO_ROOT, SR

from .m15_lj_data import rank, read_json
from .ruler_r1_data import OUT, SAMPLES, file_sha, load_stimuli, resolve

CACHE = REPO_ROOT.parent / ".cache"
RULER_CACHE = CACHE / "ruler_r1"
JUDGES = ("mel_lsd", "dnsmos_p808", "utmos22", "distillmos", "utmosv2", "ecapa", "whisper_wer")
CONTROLS = ("ecapa", "whisper_wer")
UTMOS22_REPO = "tarepan/SpeechMOS:v1.2.0"
UTMOSV2_FILE = ("sarulab-speech/UTMOSv2", "fold0_s42_best_model.pth")
THREADS = 4


def setup_env():
    os.environ.setdefault("HF_HOME", str(CACHE / "hf"))
    os.environ.setdefault("TORCH_HOME", str(RULER_CACHE / "torch"))
    import torch
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    return torch


def load_16k(path):
    from tools.judge.judge_cli import load_audio_16k_mono
    return np.asarray(load_audio_16k_mono(Path(path)), dtype=np.float32)


class MelLSD:
    name = "mel_lsd"

    def __init__(self):
        from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
        from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
        from .m14_ruler import decode
        from .m16_study import pcm_distance
        self._mel, self._vis, self._decode, self._dist = mel_frames, visible_wave, decode, pcm_distance
        self._refs = {}

    def __call__(self, path, entry):
        if entry.get("ref") is None or resolve(entry["ref"]) == Path(path):
            return None  # degenerate: a recording measured against itself
        ref = resolve(entry["ref"])
        if ref not in self._refs:
            self._refs[ref] = self._mel(self._vis(self._decode(ref)), SR)
        return -float(self._dist(self._refs[ref], path))


class DNSMOS:
    name = "dnsmos_p808"

    def __init__(self):
        from .m14_ruler import decode
        from .m14_ruler_dnsmos import load_model, predict
        self.weights = CACHE / "m14-dnsmos-model-v8.onnx"
        self._model, self._predict, self._decode = load_model(self.weights), predict, decode

    def __call__(self, path, entry):
        return float(self._predict(self._model, self._decode(path)))


class UTMOS22:
    name = "utmos22"

    def __init__(self):
        torch = setup_env()
        local = Path(os.environ["TORCH_HOME"]) / "hub" / UTMOS22_REPO.replace("/", "_").replace(":", "_")
        if local.is_dir():
            self._model = torch.hub.load(str(local), "utmos22_strong", source="local", trust_repo=True)
        else:
            self._model = torch.hub.load(UTMOS22_REPO, "utmos22_strong", trust_repo=True)
        self._model.eval()
        self._torch = torch

    def __call__(self, path, entry):
        wave = self._torch.from_numpy(load_16k(path))[None]
        with self._torch.inference_mode():
            return float(self._model(wave, 16000).reshape(-1)[0])


class DistillMOS:
    name = "distillmos"

    def __init__(self):
        torch = setup_env()
        import distillmos
        self._model = distillmos.ConvTransformerSQAModel()
        self._model.eval()
        self._torch = torch

    def __call__(self, path, entry):
        wave = self._torch.from_numpy(load_16k(path))[None]
        with self._torch.inference_mode():
            return float(self._model(wave).reshape(-1)[0])


class UTMOSv2:
    name = "utmosv2"

    def __init__(self):
        torch = setup_env()
        from huggingface_hub import hf_hub_download
        import utmosv2
        checkpoint = hf_hub_download(*UTMOSV2_FILE)
        self._model = utmosv2.create_model(pretrained=True, checkpoint_path=checkpoint, device="cpu")
        self._model.eval()
        self.checkpoint = checkpoint
        self._torch = torch

    def __call__(self, path, entry):
        wave = load_16k(path)
        with self._torch.inference_mode():
            value = self._model.predict(data=wave, sr=16000, device="cpu", verbose=False)
        return float(np.asarray(value).reshape(-1)[0])


class ECAPA:
    """Negative control: speaker similarity to 12 unrelated recordings of the same reader."""
    name = "ecapa"

    def __init__(self):
        torch = setup_env()
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import FetchConfig, LocalStrategy
        from .m15_lj import speech_file
        source = CACHE / "speechbrain/ecapa"
        self._model = EncoderClassifier.from_hparams(
            source=source.as_posix(), savedir=str(OUT / "ecapa_eval"),
            overrides={"pretrained_path": source.as_posix(), "pretrainer": {"paths": {
                "label_encoder": (source / "label_encoder.ckpt").as_posix()}}},
            local_strategy=LocalStrategy.COPY, fetch_config=FetchConfig(allow_network=False), run_opts={"device": "cpu"})
        self._model.eval()
        self._torch = torch
        split = read_json(SAMPLES / "m15_lj_prosody/split.json")
        refs = sorted(split["fit_ids"], key=rank)[:12]
        center = np.mean([self._embed(speech_file(uid)) for uid in refs], axis=0)
        self._center = center / np.linalg.norm(center)

    def _embed(self, path):
        wave = self._torch.from_numpy(load_16k(path))[None]
        with self._torch.inference_mode():
            e = self._model.encode_batch(wave).reshape(-1).numpy()
        return e / np.linalg.norm(e)

    def __call__(self, path, entry):
        return float(self._embed(path) @ self._center)


class WhisperWER:
    """Negative control: minus the word error rate against the prompt text."""
    name = "whisper_wer"

    def __init__(self):
        from faster_whisper import WhisperModel
        from tools.judge.judge_cli import _edit_distance, normalize_for_wer
        root = CACHE / "whisper/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots"
        cache, = [p for p in root.iterdir() if (p / "model.bin").is_file()]
        self._model = WhisperModel(str(cache), device="cpu", compute_type="int8", cpu_threads=THREADS,
                                   num_workers=1, local_files_only=True)
        self._edit, self._norm = _edit_distance, normalize_for_wer

    def __call__(self, path, entry):
        if entry["group"] == "history" or not entry.get("text"):
            return None
        segments, _ = self._model.transcribe(load_16k(path), language="en", beam_size=1, best_of=1,
                                             vad_filter=False, condition_on_previous_text=False, temperature=0.)
        ref = self._norm(entry["text"])
        hyp = self._norm("".join(s.text for s in segments))
        return -float(self._edit(ref, hyp)) / max(1, len(ref))


FACTORIES = {"mel_lsd": MelLSD, "dnsmos_p808": DNSMOS, "utmos22": UTMOS22, "distillmos": DistillMOS,
             "utmosv2": UTMOSv2, "ecapa": ECAPA, "whisper_wer": WhisperWER}


def score_path(out=OUT):
    return out / "scores.jsonl"


def load_scores(out=OUT):
    """Return {judge: {stimulus key: score}} for the current stimulus files."""
    manifest = load_stimuli(out)
    keys = {s["key"] for s in manifest["stimuli"]}
    table = {}
    path = score_path(out)
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["key"] in keys:
                table.setdefault(row["judge"], {})[row["key"]] = row
    return {j: {k: r["score"] for k, r in rows.items()} for j, rows in table.items()}, table


def run(name, out=OUT, smoke=False, log=print):
    manifest = load_stimuli(out)
    path = score_path(out)
    done = set()
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["judge"] == name:
                done.add((row["key"], row["sha256"]))
    started = perf_counter()
    judge = FACTORIES[name]()
    log(f"{name}: loaded in {perf_counter() - started:.1f} s")
    entries = manifest["stimuli"]
    if smoke:
        uid = manifest["chosen"][0]["id"]
        entries = [e for e in entries if e["key"] in (f"ladder/{uid}/human", f"ladder/{uid}/ladder_0", f"ladder/{uid}/ladder_3")]
    count = 0
    with path.open("a", encoding="utf-8") as fh:
        for i, entry in enumerate(entries):
            wav = resolve(entry["path"])
            digest = file_sha(wav)
            if (entry["key"], digest) in done and not smoke:
                continue
            value = judge(wav, entry)
            if value is not None and not np.isfinite(value):
                raise ValueError(f"{name} returned a non-finite score for {entry['key']}")
            row = {"judge": name, "key": entry["key"], "sha256": digest, "score": value}
            if smoke:
                log(f"  {entry['key']}: {value}")
                continue
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            count += 1
            if count % 50 == 0:
                log(f"{name}: {count} new scores ({i + 1}/{len(entries)}), {perf_counter() - started:.0f} s")
    log(f"{name}: finished {count} new scores in {perf_counter() - started:.0f} s")


def provenance():
    """Record the judge weights that produced the scores."""
    info = {"dnsmos_p808": file_sha(CACHE / "m14-dnsmos-model-v8.onnx")}
    hub = RULER_CACHE / "torch/hub/checkpoints"
    if hub.is_dir():
        info["utmos22"] = {p.name: file_sha(p) for p in sorted(hub.iterdir()) if p.is_file()}
    try:
        import distillmos
        info["distillmos"] = file_sha(Path(distillmos.__file__).parent / "weights/distill_mos_v7.pt")
    except ImportError:
        pass
    try:
        from huggingface_hub import hf_hub_download
        info["utmosv2"] = file_sha(hf_hub_download(*UTMOSV2_FILE, local_files_only=True))
    except Exception as failure:  # noqa: BLE001 - provenance is best effort
        info["utmosv2"] = f"unavailable: {type(failure).__name__}"
    info["python"] = sys.version
    return info
