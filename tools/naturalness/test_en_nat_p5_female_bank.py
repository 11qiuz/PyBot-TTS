"""Unit tests for Stage P5 pure-English single-female bank pipeline."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx.multilingual.build_male_multilingual_kb import normalize_en_text
from tools.naturalness import en_nat_p5_female_bank as p5
from tools.naturalness.m15_lj_data import read_json, write_json


def _wav_bytes(dur_s: float = 4.5, sr: int = 16000) -> bytes:
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = 0.2 * np.sin(2.0 * np.pi * 240.0 * t)
    buf = io.BytesIO()
    sf.write(buf, sig, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_prepare_p5_inputs_zero_leakage_and_female_enroll_excluded(tmp_path: Path, monkeypatch) -> None:
    w_enr = _wav_bytes(3.8, 16000)
    w_ref = _wav_bytes(5.4, 16000)

    fake_clb = []
    fake_slt = []
    for i in range(12):
        suf = f"a{i + 1:04d}"
        txt = f"Female enrollment shared clean sentence number {i + 1}."
        fake_clb.append({"file": f"clb-{suf}.wav", "text": txt, "audio": {"bytes": w_enr}})
        fake_slt.append({"file": f"slt-{suf}.wav", "text": txt, "audio": {"bytes": w_enr}})

    fake_lnh = [
        {"file": "lnh-a0001.wav", "text": "Female enrollment shared clean sentence number 1.", "audio": {"bytes": w_ref}},
        {"file": "lnh-dup.wav", "text": "Clean lnh training sentence zero.", "audio": {"bytes": w_ref}},
        {"file": "lnh-dup2.wav", "text": "Clean lnh training sentence zero.", "audio": {"bytes": w_ref}},
    ]
    for i in range(1, 65):
        fake_lnh.append({
            "file": f"lnh-b{i:04d}.wav",
            "text": f"Clean lnh training sentence number {i}.",
            "audio": {"bytes": w_ref},
        })

    def _fake_rows(sp: str):
        return {"clb": fake_clb, "slt": fake_slt, "lnh": fake_lnh}[sp]

    monkeypatch.setattr(p5, "_load_arctic_speaker_rows", _fake_rows)
    out_root = tmp_path / "p5_out"
    up_dir = tmp_path / "p5_up"

    audit = p5.prepare_p5_inputs(n_utts=4, upload_dir=up_dir, out_root=out_root)
    assert audit["zero_overlap_verified"] is True
    assert audit["n_lnh_500"] == 4
    assert audit["n_clb_enroll"] == 6
    assert audit["n_slt_enroll"] == 6
    assert (up_dir / "ref_lnh.wav").is_file()

    prompts = read_json(up_dir / "prompts_p5_female.json")
    train_norms = {normalize_en_text(x["text"]) for x in prompts["subsets"]["f5_lnh_500"]}
    ref_norm = normalize_en_text(prompts["ref_text"])
    excl = p5.collect_p5_excluded_texts(out_root=out_root)

    assert len(train_norms) == 4
    assert ref_norm not in train_norms
    assert not (train_norms & excl)
    assert ref_norm not in excl


def test_load_f5_lnh_ignores_stale_sanity_flag_and_validates_audio(tmp_path: Path) -> None:
    up_dir = tmp_path / "up"
    f5_dir = tmp_path / "f5"
    (f5_dir / "f5_lnh_500").mkdir(parents=True)
    write_json(up_dir / "prompts_p5_female.json", {"subsets": {"f5_lnh_500": []}})

    valid_flac = f5_dir / "f5_lnh_500" / "u1.flac"
    silent_flac = f5_dir / "f5_lnh_500" / "u2.flac"
    t = np.arange(24000, dtype=np.float32) / 24000.0
    sf.write(valid_flac, 0.2 * np.sin(2.0 * np.pi * 200.0 * t), 24000, format="FLAC", subtype="PCM_16")
    sf.write(silent_flac, np.zeros(24000, dtype=np.float32), 24000, format="FLAC", subtype="PCM_16")

    write_json(
        f5_dir / "manifest.json",
        {
            "records": [
                {"subset": "f5_lnh_500", "id": f"u{i}", "text": f"Sentence {i}.", "wav": "f5_lnh_500/u1.flac", "sanity_ok": False}
                for i in range(50)
            ]
            + [{"subset": "f5_lnh_500", "id": "bad", "text": "Silent.", "wav": "f5_lnh_500/u2.flac", "sanity_ok": True}]
        },
    )

    tasks = p5._load_p5_bank_tasks("f5_lnh_500", upload_dir=up_dir, f5_dir=f5_dir)
    assert len(tasks) == 50
    assert all(t[0] != "bad" for t in tasks)


def test_xling_cfg_for_mode_profiles() -> None:
    assert p5._xling_cfg_for_mode("raw_sf") is None
    c_src = p5._xling_cfg_for_mode("src_only")
    assert c_src is not None and c_src.use_synth_source_for_xling is True and c_src.mel_coral_d0 == 4
    c_par = p5._xling_cfg_for_mode("male_parity")
    assert c_par is not None
    assert c_par.use_synth_source_for_xling is True
    assert c_par.strength_scale == 0.86
    assert c_par.mel_coral_d0 == 8
    assert c_par.mel_coral_split_k == 12
    assert c_par.mel_coral_alpha_lo == 0.05
    assert c_par.mel_coral_alpha_hi == 0.72
