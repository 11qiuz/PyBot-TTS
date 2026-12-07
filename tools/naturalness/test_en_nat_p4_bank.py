"""Unit tests for Stage P4 pure-English real vs offline F5-TTS bank pipeline."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import N_BAP, N_CEP
from exp_20_pybot_larynx.multilingual.build_male_multilingual_kb import normalize_en_text
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import MultilingualIPAKnowledge, N_BINS_M, N_COARSE_CEP_M
from tools.naturalness import en_nat_p4_bank as p4
from tools.naturalness.en_nat_step1 import RULER_MANIFEST
from tools.naturalness.en_nat_step3_gate20 import load_ruler_r1_cases
from tools.naturalness.m15_lj_data import read_json, write_json


def _wav_bytes(dur_s: float = 5.0, sr: int = 16000) -> bytes:
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = 0.2 * np.sin(2.0 * np.pi * 140.0 * t)
    buf = io.BytesIO()
    sf.write(buf, sig, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_collect_p4_excluded_texts_contains_dev_and_ruler() -> None:
    excl = p4.collect_p4_excluded_texts()
    assert len(excl) >= 50
    mf = read_json(RULER_MANIFEST)
    for t in mf["trials"]:
        nt = normalize_en_text(t["text"])
        if nt:
            assert nt in excl
    short_c, long_c = load_ruler_r1_cases(speaker="bdl")
    for c in short_c + long_c:
        assert normalize_en_text(c["text"]) in excl


def test_prepare_p4_inputs_zero_leakage_and_independent_ref(tmp_path: Path, monkeypatch) -> None:
    sample_leaked = load_ruler_r1_cases(speaker="bdl")[0][0]["text"]

    wav_5s = _wav_bytes(5.2, 16000)
    fake_aew = [{"file": "aew_leak.wav", "text": sample_leaked, "audio": {"bytes": wav_5s}}]
    # Duplicate text should also be deduplicated
    fake_aew.append({"file": "aew_0000.wav", "text": "Synthetic clean arctic sentence zero.", "audio": {"bytes": wav_5s}})
    fake_aew.append({"file": "aew_dup.wav", "text": "Synthetic clean arctic sentence zero.", "audio": {"bytes": wav_5s}})
    for i in range(1, 65):
        fake_aew.append({
            "file": f"aew_{i:04d}.wav",
            "text": f"Synthetic clean arctic sentence number {i}.",
            "audio": {"bytes": wav_5s},
        })

    ljs_meta = tmp_path / "metadata.csv"
    lines = [f"LJ000-0001|{sample_leaked}|{sample_leaked}"]
    fit_ids: list[str] = ["LJ000-0001"]
    words = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet")
    for i in range(10):
        uid = f"LJ001-{i+1:04d}"
        fit_ids.append(uid)
        w1, w2 = words[i], words[(i + 3) % 10]
        sent = f"The {w1} and {w2} walked across the quiet valley."
        lines.append(f"{uid}|{sent}|{sent}")
    ljs_meta.write_text("\n".join(lines) + "\n", encoding="utf-8")

    m15_sp = tmp_path / "split.json"
    write_json(m15_sp, {"fit_ids": fit_ids, "dev": [], "heldout": []})

    monkeypatch.setattr(p4, "_load_aew_parquet_rows", lambda: fake_aew)
    monkeypatch.setattr(p4, "LJS_META_PATH", ljs_meta)
    monkeypatch.setattr(p4, "M15_SPLIT_PATH", m15_sp)
    excl = p4.collect_p4_excluded_texts()

    up_dir = tmp_path / "upload"
    out_root = tmp_path / "out"
    audit = p4.prepare_p4_inputs(n_utts=4, upload_dir=up_dir, out_root=out_root)

    assert audit["zero_overlap_verified"] is True
    assert audit["n_aew_500"] == 4
    assert audit["n_ljs_500"] == 4
    assert (up_dir / "ref_aew.wav").is_file()
    prompts = read_json(up_dir / "prompts_p4.json")
    aew_ids = {x["id"] for x in prompts["subsets"]["f5_aew_500"]}
    ljs_ids = {x["id"] for x in prompts["subsets"]["f5_ljs_500"]}
    aew_norms = {normalize_en_text(x["text"]) for x in prompts["subsets"]["f5_aew_500"]}
    ljs_norms = {normalize_en_text(x["text"]) for x in prompts["subsets"]["f5_ljs_500"]}
    ref_norm = normalize_en_text(prompts["ref_text"])

    assert prompts["ref_id"] not in aew_ids
    assert ref_norm not in aew_norms
    assert ref_norm not in ljs_norms
    assert not (aew_norms & excl)
    assert not (ljs_norms & excl)
    assert not (aew_norms & ljs_norms)
    assert not (aew_ids & ljs_ids)


def test_pack_english_only_kb_zero_neural_weights_and_loadable(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    phones = [("æ", 1, False), ("iː", 1, False), ("t", 0, True), ("s", 0, False), ("n", 0, True)]
    tokens: list[dict] = []
    for i in range(30):
        ipa, stress, is_coda = phones[i % len(phones)]
        allo = f"{ipa}_coda" if is_coda else ipa
        cep = rng.normal(0.0, 1.5, size=(N_BINS_M, N_CEP)).astype(np.float16)
        cep[:, 0] = -2.0
        bap = rng.uniform(-12.0, -2.0, size=(N_BINS_M, N_BAP)).astype(np.float16)
        vp = rng.uniform(0.2, 0.9, size=(N_BINS_M,)).astype(np.float16)
        f0_5 = rng.normal(0.0, 0.8, size=(5,)).astype(np.float32)
        tokens.append({
            "ipa": ipa,
            "allophone": allo,
            "stress": stress,
            "is_func": (i % 4 == 0),
            "is_coda": is_coda,
            "word_n_phones": 2,
            "is_word_initial": (i % 2 == 0),
            "is_word_final": (i % 2 == 1),
            "same_word_prev": (i % 2 == 1),
            "same_word_next": (i % 2 == 0),
            "dur_ms": float(55.0 + (i % 5) * 8.0),
            "f0_med_st": float(f0_5[2]),
            "f0_st_5": f0_5,
            "purity_ok": True,
            "cep_5": cep,
            "bap_5": bap,
            "vp_5": vp,
            "_prebuilt_prev_pk": "sil" if i % 3 == 0 else "en:t",
            "_prebuilt_next_pk": "sil" if i % 3 == 2 else "en:s",
            "_prebuilt_pause_prev_ms": 120.0 if i % 3 == 0 else 0.0,
            "_prebuilt_pause_after_ms": 120.0 if i % 3 == 2 else 0.0,
            "_prebuilt_prev_cls": 0 if i % 3 == 0 else 4,
            "_prebuilt_next_cls": 0 if i % 3 == 2 else 5,
            "_prebuilt_pos_id": 0 if i % 3 == 0 else (2 if i % 3 == 2 else 1),
        })

    out_npz = tmp_path / "p4_test_bank.npz"
    meta = p4._pack_english_only_kb(
        en_picked=tokens,
        speaker_f0_med_hz=124.0,
        ref_log_amp=-2.1,
        n_train_utts=10,
        out_path=out_npz,
        k_max=4,
        c_dim=N_COARSE_CEP_M,
    )
    assert out_npz.is_file()
    assert meta["n_tokens_used"] == 30
    assert meta["medoid_counts"]["ctx_p"] > 0

    with np.load(str(out_npz), allow_pickle=False) as d:
        assert int(d["n_train_utts"][0]) == 10
        for key in d.files:
            arr = d[key]
            if np.issubdtype(arr.dtype, np.floating):
                assert np.all(np.isfinite(arr)), f"Non-finite values in {key}"

    kb = MultilingualIPAKnowledge.load(out_npz)
    assert kb.n_train_utts == 10
    assert len(kb.ctx_p) > 0
    assert all(k.startswith("en:") for k in kb.ctx_p.keys())
    assert np.all(np.isfinite(kb.gv_glob))
    assert len(kb.p_start_proto) > 0
