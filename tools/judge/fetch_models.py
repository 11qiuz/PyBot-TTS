"""Pre-download ECAPA-TDNN, faster-whisper, and optional CAM++ ONNX models to D:\\ZaWu\\PyBotTTS\\.cache."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil

CACHE_ROOT = Path(r"D:\ZaWu\PyBotTTS\.cache")
os.environ.setdefault("HF_HOME", str(CACHE_ROOT / "hf"))
os.environ.setdefault("TORCH_HOME", str(CACHE_ROOT / "torch"))

CAMPPLUS_REPO = "csukuangfj/speaker-embedding-models"
CAMPPLUS_FILENAME = "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
CAMPPLUS_PATH = CACHE_ROOT / "campplus" / CAMPPLUS_FILENAME


def fetch_campplus_onnx(dst: Path = CAMPPLUS_PATH) -> tuple[Path, str]:
    """Download 3D-Speaker CAM++ Chinese ONNX model from HuggingFace and return `(path, sha256)`."""
    from huggingface_hub import hf_hub_download

    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.is_file() or dst.stat().st_size == 0:
        cached = Path(
            hf_hub_download(
                repo_id=CAMPPLUS_REPO,
                filename=CAMPPLUS_FILENAME,
                cache_dir=str(CACHE_ROOT / "hf" / "hub"),
            )
        )
        shutil.copy2(cached, dst)
    if not dst.is_file() or dst.stat().st_size < 1_000_000:
        raise RuntimeError(f"CAM++ ONNX file invalid or too small: {dst}")
    sha = hashlib.sha256(dst.read_bytes()).hexdigest()
    return dst, sha


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pre-download offline evaluation models.")
    parser.add_argument("--campplus", action="store_true", help="Only fetch 3D-Speaker CAM++ Chinese ONNX")
    parser.add_argument("--all", action="store_true", help="Fetch ECAPA, faster-whisper, and CAM++")
    args = parser.parse_args(argv)

    if args.campplus and not args.all:
        print(f"[fetch_models] HF_HOME={os.environ['HF_HOME']}")
        print(f"[fetch_models] Downloading CAM++ ONNX ({CAMPPLUS_REPO}/{CAMPPLUS_FILENAME}) -> {CAMPPLUS_PATH}")
        path, sha = fetch_campplus_onnx()
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"[fetch_models] CAM++ ready: {path} ({size_mb:.2f} MB, sha256={sha})")
        return

    from faster_whisper import WhisperModel
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy

    ecapa_dir = CACHE_ROOT / "speechbrain" / "ecapa"
    whisper_dir = CACHE_ROOT / "whisper"
    ecapa_dir.mkdir(parents=True, exist_ok=True)
    whisper_dir.mkdir(parents=True, exist_ok=True)

    print(f"[fetch_models] HF_HOME={os.environ['HF_HOME']}")
    print(f"[fetch_models] Downloading ECAPA-TDNN -> {ecapa_dir}")
    EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(ecapa_dir),
        local_strategy=LocalStrategy.COPY,
        run_opts={"device": "cpu"},
    )
    print("[fetch_models] ECAPA-TDNN ready.")

    print(f"[fetch_models] Downloading faster-whisper large-v3-turbo (int8) -> {whisper_dir}")
    WhisperModel(
        "large-v3-turbo",
        device="cpu",
        compute_type="int8",
        download_root=str(whisper_dir),
    )
    print("[fetch_models] faster-whisper ready.")

    if args.all:
        path, sha = fetch_campplus_onnx()
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"[fetch_models] CAM++ ready: {path} ({size_mb:.2f} MB, sha256={sha})")


if __name__ == "__main__":
    main()
