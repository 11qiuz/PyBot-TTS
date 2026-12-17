"""Local speaker embeddings and transcripts. An isolated post-render operation."""

from __future__ import annotations
import argparse
from importlib.metadata import version
import io
import os
import sys
import time

import numpy as np
import soundfile as sf
from . import registry as reg, study as st, wavlm

NAME = "judge"
BASE = st.CACHE / NAME
MODELS = ("ecapa", "campp", "wavlm")
BACKEND = ("cuda", "int8_float16")
GROUPS = ("pair", "wavlm", "cer")
TORCH_THREADS = 2
CATEGORIES = {"pair": ("ecapa", "campp"), "wavlm": ("wavlm",), "cer": ()}
C = st.WORK / ".cache"
LIB = st.WORK / ".venvs/pybot-eval-site"


def insulate():
    if not sys.dont_write_bytecode or any(
        os.environ.get(k) != "1" for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    ):
        raise ValueError("Use offline environment('check') with -B")
    if str(LIB) not in sys.path or any(
        k.startswith(
            (
                "pybot_cyber_larynx",
                "tools.naturalness.segment_study",
                "tools.naturalness.coda_study",
                "tools.naturalness.similarity_study.synthesis",
            )
        )
        for k in sys.modules
    ):
        raise ValueError("Mixed synthesis/scoring environment")


def tag(record=False):
    insulate()
    versions = {
        k: version(k)
        for k in (
            "torch",
            "torchaudio",
            "speechbrain",
            "onnxruntime",
            "faster-whisper",
            "ctranslate2",
            "numpy",
            "scipy",
            "soundfile",
            "huggingface-hub",
        )
    }
    versions["python"] = sys.version
    versions["byteorder"] = sys.byteorder
    versions["threads"] = TORCH_THREADS
    versions["backend"] = list(BACKEND)
    if versions["torch"] != "2.15.0+cpu" or versions["torchaudio"] != "2.11.1+cpu":
        raise ValueError("Unexpected PyTorch deployment")
    whisper = (
        C
        / "whisper/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"
    )
    ec = C / "speechbrain/ecapa"
    files = [st.HERE / (k + ".py") for k in ("registry", "judge", "wavlm")]
    files.extend(
        [
            st.REPO / "tools/judge/judge_cli.py",
            st.CODE / "zh_nat_p6_bank.py",
            st.CODE / "cyber_r3/checks.py",
            st.CODE / "cyber_r4/run.py",
            st.CODE / "cyber_r5/run.py",
            C / "campplus/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx",
            *wavlm.FILES,
            *(
                ec / k
                for k in (
                    "classifier.ckpt",
                    "embedding_model.ckpt",
                    "hyperparams.yaml",
                    "label_encoder.ckpt",
                    "mean_var_norm_emb.ckpt",
                )
            ),
            *(
                whisper / k
                for k in (
                    "model.bin",
                    "config.json",
                    "preprocessor_config.json",
                    "tokenizer.json",
                    "vocabulary.json",
                )
            ),
            *(st.DOCS / (k + "-lock.json") for k in ("synthesis", "bank", "context")),
            st.HERE / "blind.py",
        ]
    )
    return st.lock(NAME, files, record, external=versions)


def expected(rows, group):
    items = {}
    for r in rows:
        if group == "cer" and r["panel"] == "real":
            continue
        items.setdefault(r["sha256"], r)
    return list(items.values())


def packet(group, h, hashcode):
    if group not in GROUPS or not all(
        len(k) == 64 and all(a in "0123456789abcdef" for a in k) for k in (h, hashcode)
    ):
        raise ValueError("Malformed artifact")
    return BASE / h / group / hashcode[:2] / (hashcode + (".json" if group == "cer" else ".npz"))


def embed(file, group):
    if group == "cer":
        d = st.read(file)
        if (
            set(d) != {"prediction", "backend", "sha256"}
            or d["sha256"] != file.stem
            or tuple(d["backend"]) != BACKEND
            or not isinstance(d["prediction"], str)
        ):
            raise ValueError("Invalid transcript")
        return d["prediction"]
    with np.load(file, allow_pickle=False) as f:
        if set(f.files) != set(CATEGORIES[group]):
            raise ValueError("Missing features")
        arr = {k: f[k] for k in CATEGORIES[group]}
    for k, v in arr.items():
        if (
            v.dtype != np.float64
            or v.ndim != 1
            or not (64 <= len(v) <= 1024)
            or not np.isfinite(v).all()
            or abs(np.linalg.norm(v) - 1.0) > 1.0e-6
        ):
            raise ValueError("Invalid verifier output")
    return arr


def judge(group):
    import torch

    torch.manual_seed(8500)
    torch.set_num_threads(TORCH_THREADS)
    if group == "wavlm":
        net = wavlm.model()

        def large(p):
            x, sr = sf.read(p, dtype="float32")
            return dict(wavlm=wavlm.encode(net, x, sr))

        return large
    from tools.judge.judge_cli import JudgeModels, load_audio_16k_mono

    model = JudgeModels(load_asr=group == "cer", sv2="campplus")

    def standard(p):
        y = load_audio_16k_mono(p)
        if group == "pair":
            return dict(ecapa=model.embed(y), campp=model.embed_sv2(y))
        if (model.whisper_device, model.whisper_compute_type) != BACKEND:
            raise ValueError("Wrong transcription device")
        result = model.transcribe(y, "zh")
        if (model.whisper_device, model.whisper_compute_type) != BACKEND:
            raise ValueError("Transcription device changed")
        return result

    return standard


def write(file, v, group):
    if group == "cer":
        st.save(file, dict(prediction=v, backend=BACKEND, sha256=file.stem))
    else:
        buf = io.BytesIO()
        np.savez(buf, **v)
        st.store(file, buf.getvalue())


def run(panel, group, h, slot=0, count=1, limit=None, check=False):
    rows = reg.inputs(panel)
    # Reject any change, including a duplicate with an earlier identical hash.
    for r in rows:
        reg.verify(r)
    items = expected(rows, group)
    selected = [d for d in items if int(d["sha256"][:16], 16) % count == slot]
    start = time.perf_counter()
    scorer = None
    done = 0
    for i, r in enumerate(selected, 1):
        code = r["sha256"]
        path = packet(group, h, code)
        if not check and not path.exists():
            if limit is not None and done >= limit:
                break
            if scorer is None:
                scorer = judge(group)
                insulate()
            output = scorer(reg.verify(r))
            insulate()
            write(path, output, group)
            done += 1
        embed(path, group)
        if i == 1 or not i % 100 or i == len(selected):
            print(
                panel,
                group,
                slot,
                i,
                len(selected),
                "new",
                done,
                round(time.perf_counter() - start, 1),
                flush=True,
            )
    if check or (count == 1 and limit is None):
        if count != 1 or limit is not None:
            raise ValueError("Check the entire set")
        seal(panel, group, h)


def receipt(panel, group):
    return st.DOCS / (panel + "-" + group + "-checks.json")


def seal(panel, group, h):
    items = expected(reg.inputs(panel), group)
    hashes = {r["sha256"]: st.sha(packet(group, h, r["sha256"])) for r in items}
    st.save(
        receipt(panel, group), dict(version=h, source=st.sha(reg.path(panel)), results=hashes)
    )
    print("Sealed", panel, group, len(hashes), flush=True)


def start():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "verify", "test"))
    p.add_argument("--panels", nargs="+", choices=reg.PANELS, default=("main",))
    p.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    p.add_argument("--slot", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if a.task == "test":
        insulate()
        print("imports", flush=True)
        for name in a.groups:
            net = judge(name)
            insulate()
            del net
            print("loaded", name, flush=True)
        return
    if not 0 <= a.slot < a.count <= 6 or a.limit is not None and a.limit <= 0:
        raise ValueError("Invalid batch")
    h = tag(a.task == "record")
    print(h, flush=True)
    if a.task == "record":
        return
    for g in a.groups:
        for panel in a.panels:
            run(panel, g, h, a.slot, a.count, a.limit, a.task == "verify")
    if tag() != h:
        raise ValueError("Evaluators changed")


if __name__ == "__main__":
    start()
