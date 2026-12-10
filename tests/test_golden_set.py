"""Deterministic 20-sentence golden regression set (Rust-rewrite & cross-refactor lock)."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
import wave

import numpy as np
from scipy.fft import rfft, rfftfreq

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
LEGACY_DIR = REPO_ROOT / "legacy"
if str(LEGACY_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_DIR))

from exp_20_pybot_larynx import SR  # noqa: E402
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env  # noqa: E402
from pybot_webui.engine import LarynxStudioEngine  # noqa: E402

GOLDEN_JSON_PATH = Path(__file__).resolve().with_name("golden.json")
_REF_TEXT = "今天天气真不错，欢迎使用赛博声带测试零权重语音克隆系统。"
_BAND_EDGES_HZ: tuple[tuple[float, float], ...] = (
    (80.0, 400.0),
    (400.0, 1000.0),
    (1000.0, 2000.0),
    (2000.0, 4000.0),
    (4000.0, 6500.0),
    (6500.0, 11500.0),
)

GOLDEN_CASE_SPECS: list[dict[str, object]] = [
    # 4 pure ZH sentences
    {
        "id": "zh_sf_01",
        "text": "今天天气真不错，适合去公园散步。",
        "clone_ref": False,
        "kwargs": {"engine_mode": "multilingual_s13", "base_voice_policy": "female_sf", "quality_tier": "realtime", "seed": 1001},
    },
    {
        "id": "zh_male_02",
        "text": "声学参数建模不依赖任何神经网络权重。",
        "clone_ref": False,
        "kwargs": {"engine_mode": "multilingual_s13", "base_voice_policy": "male_s16", "quality_tier": "realtime", "seed": 1002},
    },
    {
        "id": "zh_emo_03",
        "text": "[warm]晚上好，祝你今天有个愉快的夜晚。",
        "clone_ref": False,
        "kwargs": {"engine_mode": "multilingual_s13", "base_voice_policy": "female_sf", "quality_tier": "realtime", "seed": 1003},
    },
    {
        "id": "zh_num_04",
        "text": "测试编号 2026，准确率提升 12.5%！",
        "clone_ref": False,
        "kwargs": {"engine_mode": "multilingual_s13", "base_voice_policy": "male_s16", "quality_tier": "realtime", "seed": 1004},
    },
    # 4 pure EN sentences
    {
        "id": "en_sf_05",
        "text": "Good morning everyone, please proceed with the test.",
        "clone_ref": False,
        "kwargs": {"engine_mode": "multilingual_s13", "primary_lang": "en", "base_voice_policy": "female_sf", "quality_tier": "realtime", "seed": 1005},
    },
    {
        "id": "en_male_06",
        "text": "Zero neural weights keep every synthesis step explainable.",
        "clone_ref": False,
        "kwargs": {"engine_mode": "multilingual_s13", "primary_lang": "en", "base_voice_policy": "male_s16", "quality_tier": "realtime", "seed": 1006},
    },
    {
        "id": "en_dec_07",
        "text": "Version 3.14 reduces latency to 12.5 ms via API.",
        "clone_ref": False,
        "kwargs": {"engine_mode": "multilingual_s13", "primary_lang": "en", "base_voice_policy": "female_sf", "quality_tier": "realtime", "seed": 1007},
    },
    {
        "id": "en_clause_08",
        "text": "Before deploying the release, verify pitch, timbre, and duration.",
        "clone_ref": False,
        "kwargs": {"engine_mode": "multilingual_s13", "primary_lang": "en", "base_voice_policy": "male_s16", "quality_tier": "realtime", "seed": 1008},
    },
    # 4 ZH+EN code-switching sentences
    {
        "id": "mix_sf_09",
        "text": "我今天用 PyBot 测试 welcome to Shanghai。",
        "clone_ref": False,
        "kwargs": {"engine_mode": "multilingual_s13", "base_voice_policy": "female_sf", "quality_tier": "realtime", "seed": 1009},
    },
    {
        "id": "mix_male_10",
        "text": "这个 API 的 latency 比昨天低了不少。",
        "clone_ref": False,
        "kwargs": {"engine_mode": "multilingual_s13", "base_voice_policy": "male_s16", "quality_tier": "realtime", "seed": 1010},
    },
    {
        "id": "mix_tech_11",
        "text": "先运行 pytest 检查 zero-ML pipeline 是否通过。",
        "clone_ref": False,
        "kwargs": {"engine_mode": "multilingual_s13", "base_voice_policy": "female_sf", "quality_tier": "realtime", "seed": 1011},
    },
    {
        "id": "mix_punct_12",
        "text": "请注意 config.json 的 SHA-256 校验值！",
        "clone_ref": False,
        "kwargs": {"engine_mode": "multilingual_s13", "base_voice_policy": "male_s16", "quality_tier": "realtime", "seed": 1012},
    },
    # 2 KO sentences (pure rule-based frontend)
    {
        "id": "ko_sf_13",
        "text": "안녕하세요, 오늘 날씨가 정말 좋네요.",
        "clone_ref": False,
        "kwargs": {"engine_mode": "multilingual_s13", "primary_lang": "ko", "base_voice_policy": "female_sf", "quality_tier": "realtime", "seed": 1013},
    },
    {
        "id": "ko_male_14",
        "text": "음성 합성 테스트를 시작합니다.",
        "clone_ref": False,
        "kwargs": {"engine_mode": "multilingual_s13", "primary_lang": "ko", "base_voice_policy": "male_s16", "quality_tier": "realtime", "seed": 1014},
    },
    # 6 cloned cases (synthetic male ref, fixed seed 2026)
    {
        "id": "clone_zh_clean_15",
        "text": "今天天气真不错，测试零权重语音克隆。",
        "clone_ref": True,
        "kwargs": {
            "engine_mode": "multilingual_s13",
            "quality_tier": "realtime",
            "imitation_strength": 0.90,
            "clone_f0": True,
            "clone_rate": False,
            "clone_preset": "clean_traj",
            "seed": 1015,
        },
    },
    {
        "id": "clone_zh_clean_rate_16",
        "text": "春风吹过湖面，空气格外清新。",
        "clone_ref": True,
        "kwargs": {
            "engine_mode": "multilingual_s13",
            "quality_tier": "realtime",
            "imitation_strength": 0.90,
            "clone_f0": True,
            "clone_rate": True,
            "clone_preset": "clean_traj",
            "seed": 1016,
        },
    },
    {
        "id": "clone_zh_p8_17",
        "text": "今天天气真不错，测试第八阶段全栈增强。",
        "clone_ref": True,
        "kwargs": {
            "engine_mode": "multilingual_s13",
            "quality_tier": "realtime",
            "imitation_strength": 0.90,
            "clone_f0": True,
            "clone_rate": False,
            "clone_preset": "p8_full",
            "seed": 1017,
        },
    },
    {
        "id": "clone_zh_p8_18",
        "text": "晚风轻拂树梢，声学轨迹保持稳定。",
        "clone_ref": True,
        "kwargs": {
            "engine_mode": "multilingual_s13",
            "quality_tier": "realtime",
            "imitation_strength": 0.90,
            "clone_f0": True,
            "clone_rate": False,
            "clone_preset": "p8_full",
            "seed": 1018,
        },
    },
    {
        "id": "clone_zh_off_19",
        "text": "关闭增强模块，对比传统克隆基线。",
        "clone_ref": True,
        "kwargs": {
            "engine_mode": "multilingual_s13",
            "quality_tier": "realtime",
            "imitation_strength": 0.90,
            "clone_f0": True,
            "clone_rate": False,
            "clone_preset": "off",
            "seed": 1019,
        },
    },
    {
        "id": "clone_mix_p8_20",
        "text": "我今天用 PyBot 测试 welcome to Beijing，音色一致。",
        "clone_ref": True,
        "kwargs": {
            "engine_mode": "multilingual_s13",
            "quality_tier": "realtime",
            "imitation_strength": 0.90,
            "clone_f0": True,
            "clone_rate": False,
            "clone_preset": "p8_full",
            "seed": 1020,
        },
    },
]


def _pcm_sha256_and_frames(wav_bytes: bytes) -> tuple[str, int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        n_frames = wf.getnframes()
        pcm = wf.readframes(n_frames)
    return hashlib.sha256(pcm).hexdigest(), int(n_frames)


def _compute_metrics(samples: np.ndarray) -> dict[str, object]:
    arr = np.asarray(samples, dtype=np.float64).ravel()
    pk = float(np.max(np.abs(arr))) if arr.size else 0.0
    if pk <= 1e-9:
        rms_db = -120.0
    else:
        act = arr[np.abs(arr) > 0.02 * pk]
        rms = float(np.sqrt(np.mean(act * act))) if act.size else float(np.sqrt(np.mean(arr * arr)))
        rms_db = 20.0 * math.log10(max(rms, 1e-12))

    _, f0, v, _ = analyze_true_harmonic_env(arr, sr=SR)
    vm = np.asarray(v, dtype=bool) & (np.asarray(f0, dtype=np.float64) > 40.0)
    f0_med = float(np.median(f0[vm])) if np.any(vm) else 0.0

    spec_p = np.abs(rfft(arr)) ** 2
    freqs = rfftfreq(len(arr), 1.0 / SR)
    total_p = max(float(np.sum(spec_p)), 1e-18)
    bands: list[float] = []
    for f_lo, f_hi in _BAND_EDGES_HZ:
        m = (freqs >= f_lo) & (freqs < f_hi)
        bp = float(np.sum(spec_p[m])) if np.any(m) else 0.0
        bands.append(round(10.0 * math.log10(max(bp / total_p, 1e-12)), 4))

    return {
        "rms_db": round(rms_db, 4),
        "f0_median_hz": round(f0_med, 3),
        "band_energy_db": bands,
    }


def _build_engine_with_ref(tmp_dir: Path) -> tuple[LarynxStudioEngine, str]:
    eng = LarynxStudioEngine(default_save_dir=tmp_dir / "out", clone_dir=tmp_dir / "clones")
    eng.ensure_ready()
    ref_rec = eng.synthesize_segment(
        _REF_TEXT,
        {"preset_id": "male_mature", "speed": 0.92, "seed": 2026},
    )
    prof = eng.extract_and_save_clone_profile(
        "GoldenMaleRef",
        [ref_rec.wav_bytes],
        save_to_disk=False,
        profile_id="golden_male_ref",
    )
    return eng, prof.profile_id


def generate_golden_manifest(out_path: Path = GOLDEN_JSON_PATH) -> dict[str, object]:
    """Generate deterministic `tests/golden.json` from the 20 fixed-seed cases."""
    with tempfile.TemporaryDirectory() as tmpdir:
        eng, ref_pid = _build_engine_with_ref(Path(tmpdir))
        cases: list[dict[str, object]] = []
        for spec in GOLDEN_CASE_SPECS:
            kw = dict(spec["kwargs"])  # type: ignore[arg-type]
            if spec["clone_ref"]:
                kw["clone_profile_id"] = ref_pid
            rec = eng.synthesize_segment(str(spec["text"]), kw)
            sha, n_samp = _pcm_sha256_and_frames(rec.wav_bytes)
            met = _compute_metrics(rec.samples)
            clone_flag = bool(spec["clone_ref"])
            cases.append(
                {
                    "id": spec["id"],
                    "text": spec["text"],
                    "clone_ref": clone_flag,
                    "cross_platform_exact_sha256": not clone_flag,
                    "kwargs": dict(spec["kwargs"]),  # type: ignore[arg-type]
                    "n_samples": n_samp,
                    "wav_sha256": sha,
                    "wav_sha256_by_platform": {sys.platform: sha},
                    "rms_db": met["rms_db"],
                    "f0_median_hz": met["f0_median_hz"],
                    "band_energy_db": met["band_energy_db"],
                }
            )
    payload = {
        "version": 2,
        "generated_platform": sys.platform,
        "sample_rate": SR,
        "reference_synth": {"text": _REF_TEXT, "preset_id": "male_mature", "speed": 0.92, "seed": 2026},
        "band_edges_hz": [list(pair) for pair in _BAND_EDGES_HZ],
        "cases": cases,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


class TestGoldenSet(unittest.TestCase):
    """Verify deterministic regression across 20 fixed-seed sentences.

    All 14 uncloned sentences check bit-exact `wav_sha256` on every OS. The 6 cloned
    sentences (which invoke `eigh`/Monge-OT linear algebra across BLAS backends)
    enforce bit-exact `wav_sha256` per registered platform alongside tight acoustic
    invariants (`n_samples` exact, `|ΔRMS| <= 0.05 dB`, `|ΔF0| <= 0.5 Hz`, 6-band
    spectral error `<= 0.08 dB`) across Windows MKL and Ubuntu OpenBLAS.
    """

    def test_golden_20_sentences_match(self) -> None:
        self.assertTrue(GOLDEN_JSON_PATH.is_file(), f"Missing golden baseline: {GOLDEN_JSON_PATH}")
        manifest = json.loads(GOLDEN_JSON_PATH.read_text(encoding="utf-8"))
        cases = manifest.get("cases", [])
        self.assertEqual(len(cases), 20)

        failures: list[str] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            eng, ref_pid = _build_engine_with_ref(Path(tmpdir))
            for case in cases:
                cid = str(case["id"])
                kw = dict(case["kwargs"])
                if case.get("clone_ref"):
                    kw["clone_profile_id"] = ref_pid
                rec = eng.synthesize_segment(str(case["text"]), kw)
                sha, n_samp = _pcm_sha256_and_frames(rec.wav_bytes)
                met = _compute_metrics(rec.samples)

                if n_samp != int(case["n_samples"]):
                    failures.append(f"{cid}: n_samples {n_samp} != {case['n_samples']}")

                exact_cross_os = bool(case.get("cross_platform_exact_sha256", not case.get("clone_ref", False)))
                if exact_cross_os:
                    if sha != str(case["wav_sha256"]):
                        failures.append(f"{cid}: sha256 {sha} != {case['wav_sha256']} (metrics={met})")
                else:
                    plat_map = case.get("wav_sha256_by_platform") or {}
                    expected_plat_sha = plat_map.get(sys.platform)
                    if expected_plat_sha and sha != str(expected_plat_sha):
                        failures.append(f"{cid} ({sys.platform}): sha256 {sha} != {expected_plat_sha}")

                rms_diff = abs(float(met["rms_db"]) - float(case["rms_db"]))
                if rms_diff > 0.05:
                    failures.append(f"{cid}: |ΔRMS|={rms_diff:.4f} dB > 0.05 dB ({met['rms_db']} vs {case['rms_db']})")

                f0_diff = abs(float(met["f0_median_hz"]) - float(case["f0_median_hz"]))
                if f0_diff > 0.5:
                    failures.append(
                        f"{cid}: |ΔF0|={f0_diff:.3f} Hz > 0.5 Hz ({met['f0_median_hz']} vs {case['f0_median_hz']})"
                    )

                got_bands = list(met["band_energy_db"])  # type: ignore[arg-type]
                ref_bands = list(case["band_energy_db"])
                max_band_diff = max(abs(float(a) - float(b)) for a, b in zip(got_bands, ref_bands))
                if max_band_diff > 0.08:
                    failures.append(f"{cid}: max |Δband|={max_band_diff:.4f} dB > 0.08 dB ({got_bands} vs {ref_bands})")

        self.assertEqual(failures, [], "Golden regression drift:\n" + "\n".join(failures))


if __name__ == "__main__":
    if os.environ.get("UPDATE_GOLDEN") == "1" or "--update" in sys.argv:
        if "--update" in sys.argv:
            sys.argv.remove("--update")
        doc = generate_golden_manifest()
        print(f"Wrote {len(doc['cases'])} golden cases to {GOLDEN_JSON_PATH}")
    else:
        unittest.main()
