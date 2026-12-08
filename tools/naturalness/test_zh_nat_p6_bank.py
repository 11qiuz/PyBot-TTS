"""Unit tests for Stage P6 pure-Mandarin F5 bank input preparation & zero-leakage auditing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from tools.naturalness import zh_nat_p6_bank as p6
from tools.naturalness.m15_lj_data import read_json, write_json


def _write_tone(path: Path, dur_s: float = 4.6, sr: int = 24000, freq: float = 160.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = 0.2 * np.sin(2.0 * np.pi * freq * t)
    sf.write(str(path), sig, sr, subtype="PCM_16")


def test_strip_and_normalize_zh_cjk() -> None:
    assert p6.strip_bznsyp_prosody("卡尔普#2陪外孙#1玩滑梯#4。") == "卡尔普陪外孙玩滑梯。"
    assert p6.normalize_zh_cjk("你好，PyBot123！这是中文。") == "你好这是中文"


def test_prepare_p6_inputs_zero_leakage(tmp_path: Path, monkeypatch) -> None:
    bz_root = tmp_path / "BZNSYP"
    pros_p = bz_root / "ProsodyLabeling" / "000001-010000.txt"
    pros_p.parent.mkdir(parents=True)

    # Create mock SSB0139 male manifest
    m139_p = tmp_path / "manifest_ssb0139.json"
    male_wav = tmp_path / "ssb0139_ref.wav"
    _write_tone(male_wav, dur_s=4.5, sr=24000, freq=125.0)
    write_json(
        m139_p,
        {
            "utterances": [
                {"id": "SSB0139_EXCL", "text": "这个句子应该被排除在外不要当参考", "path": str(male_wav)},
                {"id": "SSB0139_OK", "text": "今天阳光明媚，适合安静地散步和阅读。", "path": str(male_wav)},
            ]
        },
    )

    lines = [
        "000001\t这个#1句子#2应该被#1排除在外不要#4当参考。",
        "\tzhe4 ge4 ...",
        "000002\t今#1天包含#1英文ABC#4字样。",
        "\tjin1 ...",
        "000003\t那条#1河边的#2老梧桐树#1正迎着微风#3轻轻摇晃#4。",
        "\tna4 ...",
    ]
    _write_tone(bz_root / "Wave" / "000001.wav", dur_s=4.6, freq=220.0)
    _write_tone(bz_root / "Wave" / "000002.wav", dur_s=4.6, freq=220.0)
    _write_tone(bz_root / "Wave" / "000003.wav", dur_s=4.6, freq=220.0)

    chars = list("山川湖海天地日月星辰风雨雷电春秋冬夏梅兰竹菊松柏")
    for idx in range(10, 30):
        uid = f"{idx:06d}"
        c0 = chars[(idx - 10) % len(chars)]
        c1 = chars[((idx - 10) * 3 + 1) % len(chars)]
        c2 = chars[((idx - 10) * 5 + 2) % len(chars)]
        txt = f"{c0}{c1}清风#2拂过{c2}长街#1带来温暖#3新希望#4。"
        lines.append(f"{uid}\t{txt}")
        lines.append("\tpinyin")
        _write_tone(bz_root / "Wave" / f"{uid}.wav", dur_s=4.5, freq=215.0)
    pros_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    monkeypatch.setattr(
        p6,
        "collect_p6_zh_excluded_texts",
        lambda **kw: {p6.normalize_zh_cjk("这个句子应该被排除在外不要当参考")},
    )

    up_dir = tmp_path / "up"
    out_root = tmp_path / "out"
    audit = p6.prepare_p6_inputs(
        n_utts=8,
        upload_dir=up_dir,
        out_root=out_root,
        bznsyp_root=bz_root,
        ssb0139_manifest=m139_p,
    )
    assert audit["zero_overlap_verified"] is True
    assert audit["n_utts_per_gender"] == 8
    assert audit["male_ref"]["id"] == "SSB0139_OK"
    assert audit["female_ref"]["id"] == "bznsyp_000003"
    assert (up_dir / "ref_zh_male.wav").is_file()
    assert (up_dir / "ref_zh_female.wav").is_file()

    prompts = read_json(up_dir / "prompts_p6_zh.json")
    male_sub = prompts["subsets"]["f5_zh_male_500"]
    fem_sub = prompts["subsets"]["f5_zh_female_500"]
    assert len(male_sub["items"]) == 8 and len(fem_sub["items"]) == 8
    assert [x["text"] for x in male_sub["items"]] == [x["text"] for x in fem_sub["items"]]
    ref_norms = {p6.normalize_zh_cjk(male_sub["ref_text"]), p6.normalize_zh_cjk(fem_sub["ref_text"])}
    train_norms = {p6.normalize_zh_cjk(x["text"]) for x in male_sub["items"]}
    assert not (ref_norms & train_norms)
    assert p6.normalize_zh_cjk("这个句子应该被排除在外不要当参考") not in (ref_norms | train_norms)


def test_load_p6_f5_tasks_validates_flacs_on_disk(tmp_path: Path) -> None:
    f5_dir = tmp_path / "f5_zh"
    (f5_dir / "f5_zh_male_500").mkdir(parents=True)
    ok_p = f5_dir / "f5_zh_male_500" / "u1.flac"
    bad_p = f5_dir / "f5_zh_male_500" / "u2.flac"
    t = np.arange(24000, dtype=np.float32) / 24000.0
    sf.write(ok_p, 0.2 * np.sin(2.0 * np.pi * 130.0 * t), 24000, format="FLAC", subtype="PCM_16")
    sf.write(bad_p, np.zeros(24000, dtype=np.float32), 24000, format="FLAC", subtype="PCM_16")

    write_json(
        f5_dir / "manifest.json",
        {
            "records": [
                {"subset": "f5_zh_male_500", "id": f"m{i}", "text": f"中文测试句{i}。", "wav": "f5_zh_male_500/u1.flac", "sanity_ok": False}
                for i in range(50)
            ]
            + [
                {"subset": "f5_zh_male_500", "id": "bad", "text": "静音测试。", "wav": "f5_zh_male_500/u2.flac", "sanity_ok": True},
                {"subset": "f5_zh_female_500", "id": "other", "text": "女声。", "wav": "f5_zh_male_500/u1.flac", "sanity_ok": True},
            ]
        },
    )
    tasks = p6._load_p6_f5_tasks("f5_zh_male_500", f5_dir=f5_dir)
    assert len(tasks) == 50
    assert all(x[0] not in ("bad", "other") for x in tasks)


def test_zh_numeral_cer_normalization() -> None:
    from tools.judge.judge_cli import _edit_distance

    ref = p6.normalize_zh_cer_text("九百九十三万三千七百，八十三。")
    assert ref == list("9933783")
    assert _edit_distance(ref, p6.normalize_zh_cer_text("9933783")) == 0
    assert _edit_distance(ref, p6.normalize_zh_cer_text("993万3783")) == 0
    assert p6.normalize_zh_cer_text("三百零五") == list("305")
    assert p6.normalize_zh_cer_text("二十三") == list("23")
    assert p6.normalize_zh_cer_text("两千五百") == list("2500")
    assert p6.normalize_zh_cer_text("二零二六") == list("2026")
    assert p6.normalize_zh_cer_text("今天天气真好，我们一起出去散散步吧。") == list("今天天气真好我们一起出去散散步吧")
    assert p6.normalize_zh_cer_text("万一千万百姓一起来了。") == list("万一千万百姓一起来了")


def test_ablation_patch_helpers(monkeypatch) -> None:
    from exp_20_pybot_larynx.clone import xling_profile as _xp
    from exp_20_pybot_larynx.multilingual import renderer as _mr

    seen_xling: list[dict] = []
    seen_dp: list[dict] = []

    def fake_xling(*args, **kwargs):
        seen_xling.append(dict(kwargs))
        return "ok_xling"

    def fake_dp(*args, **kwargs):
        seen_dp.append(dict(kwargs))
        return "ok_dp"

    monkeypatch.setattr(_xp, "apply_xling_clone_to_control", fake_xling)
    monkeypatch.setattr(_mr, "build_multilingual_native_utterance", fake_dp)

    with p6._xling_override_patch(quality_tier="realtime", timbre_field=False, cfg="c1"):
        assert _xp.apply_xling_clone_to_control(quality_tier="hq", timbre_field="orig", cfg="orig") == "ok_xling"
    assert _xp.apply_xling_clone_to_control(quality_tier="hq") == "ok_xling"

    assert seen_xling[0] == {"quality_tier": "realtime", "timbre_field": False, "cfg": "c1"}
    assert seen_xling[1] == {"quality_tier": "hq"}

    with p6._dp_prior_patch(0.0):
        assert _mr.build_multilingual_native_utterance(prior_weight=0.5) == "ok_dp"
    assert _mr.build_multilingual_native_utterance(prior_weight=0.5) == "ok_dp"

    assert seen_dp[0] == {"prior_weight": 0.0}
    assert seen_dp[1] == {"prior_weight": 0.5}

