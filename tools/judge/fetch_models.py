"""Pre-download ECAPA-TDNN and faster-whisper models to D:\\ZaWu\\PyBotTTS\\.cache."""
from __future__ import annotations

import os
from pathlib import Path

CACHE_ROOT = Path(r"D:\ZaWu\PyBotTTS\.cache")
os.environ.setdefault("HF_HOME", str(CACHE_ROOT / "hf"))
os.environ.setdefault("TORCH_HOME", str(CACHE_ROOT / "torch"))

from faster_whisper import WhisperModel
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy


def main() -> None:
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


if __name__ == "__main__":
    main()
