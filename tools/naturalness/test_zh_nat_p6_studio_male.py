"""Unit tests for Stage P6 zero-accent studio Mandarin male selection & s/sh audit."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import N_BINS, N_CEP, N_FFT, SR
from exp_20_pybot_larynx.larynx.synth import log_env_to_cep
from tools.naturalness import zh_nat_p6_studio_male as sm
from tools.naturalness.m15_lj_data import write_json


def _write_tone(path: Path, dur_s: float = 3.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(round(dur_s * SR)), dtype=np.float32) / float(SR)
    sf.write(str(path), 0.2 * np.sin(2.0 * np.pi * 130.0 * t), SR, subtype="PCM_16")


def test_select_studio_male_utts_zero_leakage_and_coverage(tmp_path: Path) -> None:
    wav_ok = tmp_path / "ok.wav"
    _write_tone(wav_ok, dur_s=3.2)

    utts = [
        {
            "id": "u_excl",
            "punct_text": "这个句子被锁定在测试集中绝对不能选入。",
            "path": str(wav_ok),
            "dur_s": 3.2,
            "sec_per_syl": 0.16,
            "pinyin": ["zhe4", "ge4"],
        },
        {
            "id": "u_digits",
            "punct_text": "这里包含1234数字不应该入选训练。",
            "path": str(wav_ok),
            "dur_s": 3.2,
            "sec_per_syl": 0.16,
            "pinyin": ["zhe4"],
        },
    ]
    chars = list("山水云风月花鸟树石桥路灯书画茶酒琴棋诗")
    for idx in range(18):
        c0 = chars[idx % len(chars)]
        c1 = chars[(idx * 3 + 1) % len(chars)]
        pin = ["san1", "shan1", "shi4", "si4"] if idx % 3 == 0 else ["feng1", "shui3", "yue4", "yun2", "hua1", "niao3"]
        utts.append(
            {
                "id": f"u_{idx:03d}",
                "punct_text": f"{c0}{c1}风吹山河水声清亮月色真好听。",
                "path": str(wav_ok),
                "dur_s": 3.0,
                "sec_per_syl": 0.17,
                "pinyin": pin,
            }
        )
    mf = tmp_path / "manifest_neu.json"
    write_json(mf, {"utterances": utts})

    excl = {"这个句子被锁定在测试集中绝对不能选入"}
    picked, audit = sm.select_studio_male_utts(n_utts=8, manifest_path=mf, excluded=excl)
    assert len(picked) == 8
    assert audit["zero_overlap_verified"] is True
    assert audit["n_overlaps_skipped"] == 1
    assert all(x["id"] not in ("u_excl", "u_digits") for x in picked)
    assert audit["ini_s_count"] > 0 and audit["ini_sh_count"] > 0


def test_audit_s_sh_separation_detects_accent_vs_clean(monkeypatch) -> None:
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / SR)

    def _fric_cep(center_hz: float, bw_hz: float) -> np.ndarray:
        env = -6.0 + 5.5 * np.exp(-0.5 * ((freqs - center_hz) / bw_hz) ** 2)
        cep = log_env_to_cep(np.tile(env[None, :], (6, 1)), n_cep=N_CEP)
        return cep.astype(np.float32)

    class _MG:
        def __init__(self, c_hz: float) -> None:
            self.cep = np.stack([_fric_cep(c_hz, 850.0)], axis=0)

    clean_kb = SimpleNamespace(ctx_base={"zh:s": _MG(7400.0), "zh:ʂ": _MG(4200.0), "zh:ts": _MG(7200.0)}, ipa_shared={})
    accent_kb = SimpleNamespace(ctx_base={"zh:s": _MG(6600.0), "zh:ʂ": _MG(6750.0), "zh:ts": _MG(5000.0)}, ipa_shared={})

    monkeypatch.setattr(sm.MultilingualIPAKnowledge, "load", lambda p: clean_kb if "clean" in str(p) else accent_kb)

    r_clean = sm.audit_s_sh_separation("clean.npz", min_delta_hz=1800.0)
    assert r_clean["passed"] is True
    assert r_clean["delta_s_minus_sh_hz"] > 2200.0

    r_acc = sm.audit_s_sh_separation("accent.npz", min_delta_hz=1800.0)
    assert r_acc["passed"] is False
    assert r_acc["delta_s_minus_sh_hz"] < 0.0
