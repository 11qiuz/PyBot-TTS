"""Score frozen WAVs offline. No inference libraries are imported by anchors.py."""

from __future__ import annotations

import argparse
import hashlib
import os
import time
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from .common import CACHE, DEFAULT_OUT, GROUPS, SR, load_manifest, read, save

LAYERS = ("W2V_CNN", "W2V_L2", "W2V_L6", "W2V_L11", "Whisper_Enc")
CROPS = 5
VERSION = "dev-r3-1"


def wave16(path):
    import soundfile as sf

    y, sr = sf.read(path, dtype="float64")
    if sr != SR or y.ndim != 1 or len(y) < 2400:
        raise ValueError(f"Invalid audio {path}")
    x = resample_poly(y, 2, 3).astype(np.float32)
    return x * np.float32(0.10 / np.sqrt(np.mean(x * x) + 1e-12))


def active(x, features):
    # Keep frame positions until feature differencing to avoid spurious jumps across silences.
    n = min(len(x) // 320, len(features))
    rms = np.mean(x[: 320 * n].reshape(n, 320).astype(float) ** 2, axis=1)
    mask = rms > np.percentile(rms, 95) * 10.0 ** (-3.5)
    if mask.sum() < 6:
        raise ValueError("Fewer than six active frames")
    return mask


def mos_scorer(include_crops=True):
    import torch
    import distillmos
    from tools.naturalness.m14_ruler import decode
    from tools.naturalness.m14_ruler_dnsmos import load_model, predict

    dns = load_model(CACHE / "m14-dnsmos-model-v8.onnx")
    dm = distillmos.ConvTransformerSQAModel().eval()
    if include_crops:
        import utmosv2
        from huggingface_hub import hf_hub_download

        ck = hf_hub_download("sarulab-speech/UTMOSv2", "fold0_s42_best_model.pth", local_files_only=True)
        ut = utmosv2.create_model(pretrained=True, checkpoint_path=ck, device="cpu")
        ut.eval()

    @torch.inference_mode()
    def score(path, row):
        x = wave16(path)
        base = dict(
            DistillMOS=float(dm(torch.from_numpy(x)[None]).item()),
            DNSMOS=float(predict(dns, decode(path))),
        )
        if not include_crops:
            return base
        # UTMOS crops both streams randomly. Pair by speaker + text ID, never arm/order.
        key = f"20261214/{row['sp']}/{row['uid']}"
        seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
        np.random.seed(seed)
        torch.manual_seed(seed)
        preds = np.asarray(
            ut.predict(data=np.tile(x, (CROPS, 1)), sr=16000, device="cpu", num_workers=0, verbose=False)
        ).reshape(-1)
        if len(preds) != CROPS:
            raise ValueError("UTMOS crop count mismatch")
        return dict(UTMOSv2=float(preds.mean()), **base, crops=preds.tolist(), seed=seed)

    return score


def w2v_scorer():
    import torch
    from transformers import Wav2Vec2Model

    model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base", local_files_only=True).eval()

    @torch.inference_mode()
    def score(path, row):
        x = wave16(path)
        y = torch.from_numpy(x)[None]
        result = model((y - y.mean()) / (y.std() + 1e-7), output_hidden_states=True)
        mats = [result.extract_features, *(result.hidden_states[i] for i in (2, 6, 11))]
        mask = active(x, mats[0][0])
        return dict(mask=mask, **{k: v[0, : len(mask)].numpy() for k, v in zip(LAYERS[:4], mats)})

    return score


def whisper_scorer(device):
    from tools.judge.judge_cli import _register_cuda_dll_dirs, WHISPER_DIR

    if device == "cuda":
        _register_cuda_dll_dirs()
    import ctranslate2
    from faster_whisper import WhisperModel

    wm = WhisperModel(
        "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        device=device,
        compute_type="float16" if device == "cuda" else "float32",
        download_root=str(WHISPER_DIR),
        local_files_only=True,
    )

    def score(path, row):
        x = wave16(path)
        fe = wm.feature_extractor  # The loaded model uses 128 mel bands, not the standalone default.
        if len(x) > fe.n_samples:
            raise ValueError("Clip exceeds one Whisper segment")
        mel = fe(x, padding=fe.n_samples)[:, : fe.nb_max_frames]
        view = ctranslate2.StorageView.from_array(np.ascontiguousarray(mel[None], np.float32))
        enc = np.asarray(wm.model.encode(view, to_cpu=True))[0]
        mask = active(x, enc)
        return dict(mask=mask, Whisper_Enc=enc[: len(mask)].astype(np.float32))

    return score


def entry_path(out, stage, row):
    suffix = ".npz" if stage in ("w2v", "whisper") else ".json"
    return out / "scores" / stage / (row["wav"].split("/")[-2]) / (Path(row["wav"]).stem + suffix)


def load_entry(out, stage, row):
    p = entry_path(out, stage, row)
    if p.suffix == ".npz":
        with np.load(p, allow_pickle=False) as src:
            data = {k: src[k] for k in src.files}
    else:
        data = read(p)
    if str(data.pop("sha256")) != row["sha256"] or str(data.pop("schema")) != VERSION:
        raise ValueError(f"Stale score: {p}")
    return data


def collect(out, stage, device="cuda", threads=6, groups=GROUPS, manifest=None, limit=None):
    start = time.monotonic()
    mf = load_manifest(out) if manifest is None else manifest
    if stage == "physics":
        from .physics import extract_physics_metrics

        def scorer(path, row):
            return extract_physics_metrics(path)
    else:
        import torch

        torch.set_num_threads(threads)
        torch.manual_seed(2026)
        scorer = {
            "mos": mos_scorer,
            "quality": lambda: mos_scorer(False),
            "w2v": w2v_scorer,
            "whisper": lambda: whisper_scorer(device),
        }[stage]()
    for group in groups:
        rows = mf[group][:limit]
        for i, row in enumerate(rows):
            path = entry_path(out, stage, row)
            if path.exists():
                try:
                    previous = load_entry(out, stage, row)
                    if stage != "whisper" or str(previous["device"]) == device:
                        continue
                except (KeyError, ValueError):
                    pass
            data = scorer(out / row["wav"], row)
            if not all(np.isfinite(v).all() for v in data.values()):
                raise ValueError(f"Non-finite {stage} results for {row['wav']}")
            data.update(sha256=row["sha256"], schema=VERSION)
            if stage == "whisper":
                data["device"] = device
            if path.suffix == ".npz":
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
                np.savez(tmp, **data)
                tmp.replace(path)
            else:
                save(path, data)
            if stage == "mos" and (i + 1) % 10 == 0:
                print(f"{group} {i + 1}/{len(rows)} ({time.monotonic() - start:.1f}s)", flush=True)
        print(f"{stage} {group} {len(rows)} checked in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("mos", "physics", "w2v", "whisper"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--groups", choices=GROUPS, nargs="+", default=GROUPS)
    parser.add_argument("--limit", type=int)
    a = parser.parse_args()
    collect(a.out.resolve(), a.stage, a.device, a.threads, a.groups, limit=a.limit)
