"""Zero-ML reference sample voice cloning package for PyBot-Larynx Stage 5."""
from exp_20_pybot_larynx.clone.adapter import apply_clone_to_control, estimate_clone_vtln
from exp_20_pybot_larynx.clone.audio_io import decode_wav_bytes_to_24k_mono, load_wav_file_to_24k_mono
from exp_20_pybot_larynx.clone.profile import (
    BASE_SPEAKER_PROFILE_PATH,
    EN_SOURCE_PROFILE_PATH,
    VoiceCloneProfile,
    build_base_speaker_profile,
    build_en_source_profile,
    decode_manifold_codebook_b64,
    decode_manifold_codebook_with_format_b64,
    encode_manifold_codebook_b64,
    extract_clone_profile,
    extract_clone_profile_from_wavs,
    extract_trueharm_f14_hz,
    load_base_speaker_profile,
    load_en_source_profile,
    log_env_to_mel_dct,
    mel_dct_to_log_env,
)

__all__ = [
    "BASE_SPEAKER_PROFILE_PATH",
    "EN_SOURCE_PROFILE_PATH",
    "VoiceCloneProfile",
    "apply_clone_to_control",
    "build_base_speaker_profile",
    "build_en_source_profile",
    "decode_manifold_codebook_b64",
    "decode_manifold_codebook_with_format_b64",
    "decode_wav_bytes_to_24k_mono",
    "encode_manifold_codebook_b64",
    "estimate_clone_vtln",
    "extract_clone_profile",
    "extract_clone_profile_from_wavs",
    "extract_trueharm_f14_hz",
    "load_base_speaker_profile",
    "load_en_source_profile",
    "load_wav_file_to_24k_mono",
    "log_env_to_mel_dct",
    "mel_dct_to_log_env",
]
