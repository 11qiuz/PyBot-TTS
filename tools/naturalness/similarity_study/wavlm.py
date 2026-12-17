"""Pinned F5-TTS speaker verification only. No generator or remote code loader."""

from __future__ import annotations
import argparse
from pathlib import Path
from types import SimpleNamespace
import sys
import tarfile
from unittest.mock import patch
import zipfile
import numpy as np
from . import study as st

ROOT = st.CACHE / "wavlm"
LIB = ROOT / "verification_only"
PTH = ROOT / "mirror.pth"
TGZ = ROOT / "complete-s3prl-0.4.18.tar.gz"
WHEEL = ROOT / "f5_tts-1.2.0-py3-none-any.whl"
HEADER = ROOT / "config_header.bin"
FILES = {
    PTH: "51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b",
    TGZ: "b59dcb12c434edc969b0b0290d4059c3a5c661adecc31db81ed9c510cd7f405e",
    WHEEL: "214f7f8c3c71ea440eefda0f68d9a2dcaca87026e00e8f9da1e4c6c327ed26f6",
    HEADER: "38ec1b6f0be4e14065874489d212296944c17853889a5ef1d60ce4cab957f4d4",
}
# Hand-transcribed configuration. HEADER is hash checked but never unpickled.
CONFIG = dict(
    extractor_mode="layer_norm",
    encoder_layers=24,
    encoder_embed_dim=1024,
    encoder_ffn_embed_dim=4096,
    encoder_attention_heads=16,
    activation_fn="gelu",
    dropout=0.0,
    attention_dropout=0.0,
    activation_dropout=0.0,
    encoder_layerdrop=0.0,
    dropout_input=0.0,
    dropout_features=0.0,
    layer_norm_first=True,
    conv_feature_layers="[(512,10,5)] + [(512,3,2)] * 4 + [(512,2,2)] * 2",
    conv_bias=False,
    feature_grad_mult=1.0,
    mask_length=10,
    mask_prob=0.8,
    mask_selection="static",
    mask_other=0.0,
    no_mask_overlap=False,
    mask_min_space=1,
    mask_channel_length=10,
    mask_channel_prob=0.0,
    mask_channel_selection="static",
    mask_channel_other=0.0,
    no_mask_channel_overlap=False,
    mask_channel_min_space=1,
    conv_pos=128,
    conv_pos_groups=16,
    relative_position_embedding=True,
    num_buckets=320,
    max_distance=800,
    gru_rel_pos=True,
    normalize=True,
)


def provision():
    # Select only the modules required by speaker verification. Never unpack arbitrary paths.
    for p, h in FILES.items():
        if st.sha(p) != h:
            raise ValueError("Verifier fingerprint " + p.name)
    payload = {
        k + "__init__.py": b""
        for k in ("s3prl/", "s3prl/upstream/", "s3prl/upstream/wavlm/", "s3prl/utility/")
    }
    with tarfile.open(TGZ, "r:gz") as src:
        for key in (
            "utility/helper",
            "upstream/interfaces",
            "upstream/wavlm/modules",
            "upstream/wavlm/WavLM",
            "upstream/wavlm/expert",
        ):
            rel = "s3prl/" + key + ".py"
            member = src.getmember("s3prl-0.4.18/" + rel)
            if not member.isfile() or member.size > 100000:
                raise ValueError("Unexpected speaker verifier source")
            payload[rel] = src.extractfile(member).read()
    with zipfile.ZipFile(WHEEL) as wheel:
        payload["ecapa_tdnn.py"] = wheel.read("f5_tts/eval/ecapa_tdnn.py")
        payload["LICENSE-f5-tts"] = wheel.read("f5_tts-1.2.0.dist-info/licenses/LICENSE")
    for rel, blob in payload.items():
        st.store(st.checked(LIB, rel), blob)
    if {q.relative_to(LIB).as_posix() for q in LIB.rglob("*") if q.is_file()} != set(payload):
        raise ValueError("Unknown verification source file")
    return {name: st.sha(LIB / name) for name in payload}


class View:
    def __init__(self, module, **local):
        self.original = module
        vars(self).update(local)

    def __getattr__(self, item):
        return getattr(self.original, item)


def model():
    import torch

    if not sys.dont_write_bytecode:
        raise ValueError("Run the isolated scorer with -B")
    provision()
    sys.path.insert(0, str(LIB))
    try:
        from s3prl.upstream.wavlm import expert
        import ecapa_tdnn
    finally:
        sys.path.pop(0)
    for name, m in list(sys.modules.items()):
        if name in ("ecapa_tdnn", "s3prl") or name.startswith("s3prl."):
            if not Path(m.__file__).resolve().is_relative_to(LIB):
                raise ValueError("Conflicting verification software")
    state = torch.load(PTH, weights_only=True, map_location="cpu", mmap=True)["model"]
    if (
        len(state) != 711
        or tuple(state["feature_weight"].shape) != (25,)
        or sum(v.numel() for v in state.values()) != 325414454
    ):
        raise ValueError("Unexpected checkpoint layout")
    prefix = "feature_extract.model."
    front = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
    marker = object()

    def local_data(key):
        if key is not marker:
            raise ValueError("Only the verifier's feature weights are available")
        return {"cfg": CONFIG.copy(), "model": front}

    # The S3PRL frontend and the verification head are both in the verified
    # state dict. Supply only these through scoped module bindings, no hub I/O.
    with patch.object(expert, "torch", View(torch, load=local_data)):
        feature = expert.UpstreamExpert(marker)

    def local_model(_repo, type_name, **kwargs):
        if type_name != "wavlm_large" or kwargs.get("source") != "local":
            raise ValueError("Offline execution required")
        return feature

    with patch.object(ecapa_tdnn, "torch", View(torch, hub=SimpleNamespace(load=local_model))):
        net = ecapa_tdnn.ECAPA_TDNN_SMALL(
            feat_dim=1024, feat_type="wavlm_large", config_path=None
        )
    # A 5994-class training-only projection has no node in the SV embedding network.
    # Reject every other difference, including omitted running statistics.
    expected = set(net.state_dict())
    loss = "loss_calculator.projection.weight"
    if set(state) != expected | {loss} or tuple(state[loss].shape) != (5994, 256):
        raise ValueError(f"Key difference: {set(state)^expected}")
    loaded = net.load_state_dict({k: v for k, v in state.items() if k != loss}, strict=True)
    if loaded.missing_keys or loaded.unexpected_keys or net.feat_num != 25:
        raise ValueError("Incomplete model")
    net.eval()
    return net


def convert(x, sr):
    import torch
    import torchaudio

    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(0)
    if sr != 16000:
        t = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)(t)
    if t.ndim != 2 or t.shape[0] != 1:
        raise ValueError("Expected mono audio")
    return t


def encode(net, x, sr):
    import torch

    with torch.no_grad():
        v = net(convert(x, sr))[0].cpu().numpy().astype(np.float64)
    if v.shape != (256,) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-8:
        raise ValueError(("Invalid WavLM features", v.shape))
    return v / np.linalg.norm(v)


def probe(threads):
    import time
    import torch

    torch.manual_seed(8500)
    torch.set_num_threads(threads)
    start = time.perf_counter()
    net = model()
    print(
        "Verified",
        len(net.state_dict()),
        "keys,",
        net.feat_num,
        "layers,",
        round(time.perf_counter() - start, 3),
        "s",
        flush=True,
    )
    sr = 24000
    t = np.arange(3 * sr) / sr
    x = np.sin(2 * np.pi * (143 * t + 9 * t**2)) * 0.1
    y = np.sin(2 * np.pi * (261 * t + 15 * t**2)) * 0.08
    vec = []
    for q in (x, y, x):
        start = time.perf_counter()
        v = encode(net, q, sr)
        vec.append(v)
        print(v.shape, round(time.perf_counter() - start, 4), np.round(v[:4], 7), flush=True)
    if not np.array_equal(vec[0], vec[2]) or np.dot(vec[0], vec[1]) > 0.9999:
        raise ValueError("Verification probe failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=2)
    probe(parser.parse_args().threads)
