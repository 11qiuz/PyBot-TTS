"""M9a tests: Stage-2 100+ speaker corpus zero-leakage filter, `hq_packs/` build/load, and zero-ML."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from exp_20_pybot_larynx import EXP_DIR
from exp_20_pybot_larynx.clone.scaled_timbre_field import (
    ScaledTimbreConfig,
    ScaledTimbreField,
    ScaledTrainingUtterance,
)
from exp_20_pybot_larynx.multilingual.fetch_multispk_scaling_corpora import (
    AdmittedSpeaker,
    SCALING_CORPUS_SPECS,
    ZEROTH_TEST_SPEAKERS,
    assert_zero_leakage_admitted,
    build_hq_timbre_field_from_training_pairs,
    check_local_status,
    discover_corpus_dir_speakers,
    discover_local_nonlocked_speakers,
    download_and_extract_corpus,
    is_locked_speaker,
    is_locked_utterance,
    load_locked_exclusions,
)

FORBIDDEN_TOP_LEVEL = frozenset({
    "torch",
    "torchaudio",
    "speechbrain",
    "faster_whisper",
    "whisper",
    "ctranslate2",
    "transformers",
    "onnxruntime",
    "tensorflow",
    "tools",
    "datasets",
    "huggingface_hub",
})


class TestM9HQPacks(unittest.TestCase):
    def test_ast_zero_neural_imports(self) -> None:
        targets = [
            EXP_DIR / "multilingual" / "fetch_multispk_scaling_corpora.py",
            Path(__file__),
        ]
        for path in targets:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            found: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        found.add(alias.name.split(".", 1)[0])
                elif isinstance(node, ast.ImportFrom) and node.module:
                    found.add(node.module.split(".", 1)[0])
            bad = found & FORBIDDEN_TOP_LEVEL
            self.assertFalse(bad, f"Forbidden neural/tool import in {path}: {sorted(bad)}")

    def test_zero_leakage_locked_exclusions_and_directory_filter(self) -> None:
        excl = load_locked_exclusions()
        for spk in (
            "ascend_17",
            "ascend_2",
            "bdl",
            "rms",
            "sparkle",
            "f1",
            "f2",
            "m1",
            "m2",
            "jvnv_f1",
            "jvnv_m1",
            "ssb0502",
            *ZEROTH_TEST_SPEAKERS,
        ):
            self.assertTrue(is_locked_speaker(spk, excl), f"Failed to block locked speaker {spk!r}")

        self.assertTrue(is_locked_speaker("2", excl, corpus="ascend"))
        self.assertTrue(is_locked_speaker("17", excl, corpus="ascend"))
        self.assertFalse(is_locked_speaker("1", excl, corpus="ascend"))
        self.assertTrue(is_locked_utterance("BASIC5000_4901", "テスト", excl, lang="ja"))
        self.assertTrue(is_locked_utterance("BASIC5000_5000", "テスト", excl, lang="ja"))
        self.assertFalse(is_locked_utterance("BASIC5000_4900", "テスト", excl, lang="ja"))

        xling_doc = json.loads((EXP_DIR / "eval_sets" / "xling_v1.json").read_text(encoding="utf-8"))
        self.assertTrue(is_locked_utterance("u_tmp", xling_doc["fixed_texts_zh"][0], excl, lang="zh"))
        self.assertTrue(is_locked_utterance("u_tmp", xling_doc["fixed_texts_en"][0], excl, lang="en"))

        ko_doc = json.loads((EXP_DIR / "eval_sets" / "ko_v1.json").read_text(encoding="utf-8"))
        self.assertTrue(is_locked_utterance(ko_doc["excluded_train_ids"][0], "안녕", excl, lang="ko"))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Fake JVS dir with locked M1/F1 and non-locked jvs001/jvs002
            for spk in ("M1", "F1", "jvs001", "jvs002"):
                d = root / "jvs" / spk / "parallel100" / "wav24kHz16bit"
                d.mkdir(parents=True, exist_ok=True)
                (d / "VOICEACTRESS100_001.wav").write_bytes(b"RIFF0000")
            jvs_adm = discover_corpus_dir_speakers("jvs", root / "jvs", excl)
            self.assertEqual([s.canonical_id for s in jvs_adm], ["jvs001", "jvs002"])

            # Fake Zeroth dir with train locked speaker 104, test_data_01, and clean train speaker 201
            for sub, spk in (("train_data_01", "104"), ("train_data_01", "201"), ("test_data_01", "202")):
                d = root / "zeroth_korean" / sub / "003" / spk
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{spk}_003_0001.flac").write_bytes(b"fLaC")
            ko_adm = discover_corpus_dir_speakers("zeroth_korean", root / "zeroth_korean", excl)
            self.assertEqual([s.speaker_id for s in ko_adm], ["201"])

            # Fake AISHELL-3 dir with SSB0502 (locked) and SSB0011 (admitted)
            for spk in ("SSB0502", "SSB0011"):
                d = root / "aishell3" / "train" / "wav" / spk
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{spk}0001.wav").write_bytes(b"RIFF0000")
            zh_adm = discover_corpus_dir_speakers("aishell3", root / "aishell3", excl)
            self.assertEqual([s.speaker_id for s in zh_adm], ["SSB0011"])

        # Hard assertion rejects injected locked speaker
        bad_spk = AdmittedSpeaker(
            speaker_id="bdl",
            canonical_id="bdl",
            lang="en",
            corpus="synthetic",
            gender_hint="male",
            texts=["hello world"],
        )
        with self.assertRaises(AssertionError):
            assert_zero_leakage_admitted([bad_spk], excl)

    def test_synthetic_hq_pack_build_and_allow_pickle_false_reload(self) -> None:
        excl = load_locked_exclusions()
        rng = np.random.default_rng(202609)

        n_spk = 8
        n_fr = 48
        enrollments: dict[str, np.ndarray] = {}
        utterances: list[ScaledTrainingUtterance] = []
        base_f0 = np.linspace(120.0, 220.0, n_spk)

        for si in range(n_spk):
            spk = f"syn_spk_{si:03d}"
            bias = rng.normal(0.0, 0.35, size=48)
            bias[0] = 0.0
            enr = rng.normal(0.0, 0.6, size=(96, 48)) + bias[None, :]
            enr[:, 0] = 28.0 + rng.normal(0.0, 1.0, size=96)
            enrollments[spk] = enr

            for _ui in range(3):
                base_mel = rng.normal(0.0, 0.7, size=(n_fr, 48))
                base_mel[:, 0] = 28.0
                tgt_mel = base_mel + bias[None, :] * 0.85
                tgt_mel[:, 0] = 28.0
                mask = np.ones(n_fr, dtype=bool)
                mask[:4] = False
                f0 = np.where(mask, base_f0[si], 0.0)
                utterances.append(
                    ScaledTrainingUtterance(
                        speaker=spk,
                        baseline=base_mel,
                        target=tgt_mel,
                        mask=mask,
                        f0_hz=f0,
                    )
                )

        with tempfile.TemporaryDirectory() as td:
            hq_dir = Path(td) / "hq_packs"
            out_npz = hq_dir / "scaled_timbre_field_hq.npz"
            out_man = hq_dir / "hq_pack_manifest.json"
            manifest = build_hq_timbre_field_from_training_pairs(
                enrollments,
                utterances,
                out_path=out_npz,
                manifest_path=out_man,
                excl=excl,
                cfg=ScaledTimbreConfig(
                    n_states=16,
                    rff_dim=16,
                    k_donors=4,
                    donor_contrast_weight=0.75,
                    gain_lo=0.15,
                    gain_mid=0.75,
                ),
            )
            self.assertTrue(out_npz.is_file())
            self.assertTrue(out_man.is_file())
            self.assertEqual(manifest["ml_weights_mb"], 0.0)
            self.assertFalse(manifest["allow_pickle"])
            self.assertTrue(manifest["zero_leakage_verified"])
            self.assertEqual(manifest["n_donors"], n_spk)

            with np.load(out_npz, allow_pickle=False) as d:
                self.assertIn("coefficients", d)
                self.assertIn("donor_ids", d)

            reloaded = ScaledTimbreField.load_npz(out_npz)
            self.assertEqual(len(reloaded.donor_ids), n_spk)

            probe_desc = reloaded.describe(enrollments["syn_spk_000"])
            probe_base = utterances[0].baseline
            pred = reloaded.predict_contrastive(probe_base, probe_desc, mask=utterances[0].mask, f0_hz=utterances[0].f0_hz)
            self.assertTrue(np.all(np.isfinite(pred)))
            # Unmasked frames and Mel[0] must stay bit-exact
            self.assertTrue(np.array_equal(pred[:4], probe_base[:4]))
            self.assertTrue(np.array_equal(pred[:, 0], probe_base[:, 0]))
            # Mel[1..7] clarity clamp enforced
            lo_diff = pred[4:, 1:8] - probe_base[4:, 1:8]
            self.assertLessEqual(float(np.max(np.abs(lo_diff))), reloaded.cfg.cap_lo_inf + 1e-6)

        # Locked speaker injection into build_hq_timbre_field_from_training_pairs must hard-fail
        bad_enr = dict(enrollments)
        bad_enr["bdl"] = enrollments["syn_spk_000"]
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(AssertionError):
                build_hq_timbre_field_from_training_pairs(
                    bad_enr,
                    utterances,
                    out_path=Path(td) / "bad.npz",
                    manifest_path=None,
                    excl=excl,
                )

    def test_local_discovery_status_and_offline_fetch_graceful(self) -> None:
        self.assertEqual(set(SCALING_CORPUS_SPECS.keys()), {"vctk", "aishell3", "jvs", "zeroth_korean"})
        excl = load_locked_exclusions()
        local_spks = discover_local_nonlocked_speakers(excl, max_per_speaker=4)
        self.assertGreater(len(local_spks), 0)
        assert_zero_leakage_admitted(local_spks, excl)

        status = check_local_status(probe_network=False)
        self.assertEqual(status["ml_weights_mb"], 0.0)
        self.assertFalse(status["allow_pickle"])
        self.assertGreater(status["local_nonlocked_speakers"], 0)
        self.assertIn("--build-hq-pack", status["recommended_outside_sandbox_command"])

        with tempfile.TemporaryDirectory() as td:
            # Closed port triggers clean non-blocking failure without spinning
            res = download_and_extract_corpus(
                "vctk",
                cache_root=Path(td),
                proxy_url="http://127.0.0.1:59999",
                timeout_s=1.0,
            )
            self.assertEqual(res["status"], "network_blocked_no_proxy")


if __name__ == "__main__":
    unittest.main()
