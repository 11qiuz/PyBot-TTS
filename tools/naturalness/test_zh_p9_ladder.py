"""Unit tests for Stage P9 Phase 0 ceiling ladder, heldout manifest invariants, CAM++, and Colab builder."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from exp_20_pybot_larynx import N_BINS
from tools.cloud.build_p9_f5_notebook import build_parallel_notebook_template, build_targets_notebook
from tools.judge.judge_cli import CAMPPLUS_ONNX_PATH, JudgeModels, load_audio_16k_mono
from tools.naturalness.zh_p9_ceiling_ladder import (
    _dtw_align_voiced_indices,
    _swap_mel_shape_groups,
    bootstrap_ci,
    compute_gap_closure,
    paired_bootstrap_gap_closure,
)
from tools.naturalness.zh_p9_heldout import (
    MANIFEST_PATH,
    _build_nested_ref_tiers,
    verify_heldout_manifest,
)


class TestZhP9Ladder(unittest.TestCase):
    def test_gap_closure_and_bootstrap_ci_determinism(self) -> None:
        self.assertAlmostEqual(compute_gap_closure(0.65, 0.48, 0.80) or 0.0, (0.65 - 0.48) / (0.80 - 0.48), places=6)
        self.assertIsNone(compute_gap_closure(0.5, 0.5, 0.5))
        self.assertIsNone(compute_gap_closure(float("nan"), 0.48, 0.80))

        vals = [0.60, 0.65, 0.70, 0.72, 0.68, 0.64]
        ci1 = bootstrap_ci(vals, n_boot=500, seed=2026)
        ci2 = bootstrap_ci(vals, n_boot=500, seed=2026)
        self.assertIsNotNone(ci1)
        self.assertEqual(ci1, ci2)
        assert ci1 is not None
        self.assertLess(ci1[0], float(np.mean(vals)))
        self.assertGreater(ci1[1], float(np.mean(vals)))

        gc = paired_bootstrap_gap_closure([0.64, 0.66, 0.68], [0.48, 0.48, 0.48], 0.80, n_boot=500, seed=2026)
        self.assertAlmostEqual(gc["gap_closure"], (0.66 - 0.48) / (0.80 - 0.48), places=3)
        self.assertIsNotNone(gc["ci95"])

    def test_nested_ref_tiers_invariant(self) -> None:
        clips = [
            {"id": f"c{i}", "mat_wav": f"c{i}.wav", "dur_s": 5.5, "text": f"句{i}", "sha256": f"h{i}"}
            for i in range(15)
        ]
        tiers, used = _build_nested_ref_tiers(clips, tiers_s=(10, 30, 60))
        ids10 = [c["id"] for c in tiers["10s"]["clips"]]
        ids30 = [c["id"] for c in tiers["30s"]["clips"]]
        ids60 = [c["id"] for c in tiers["60s"]["clips"]]
        self.assertTrue(set(ids10) <= set(ids30) <= set(ids60))
        self.assertGreaterEqual(tiers["10s"]["actual_dur_s"], 10.0)
        self.assertGreaterEqual(tiers["30s"]["actual_dur_s"], 30.0)
        self.assertGreaterEqual(tiers["60s"]["actual_dur_s"], 60.0)
        self.assertEqual(set(ids60), used)

    def test_mel_shape_group_additivity_and_dtw(self) -> None:
        rng = np.random.default_rng(7)
        pred = rng.normal(loc=-4.0, scale=0.8, size=(20, N_BINS))
        c0 = pred + rng.normal(loc=0.1, scale=0.4, size=(20, N_BINS))
        e_1_7 = _swap_mel_shape_groups(pred, c0, "mel1_7") - pred
        e_8_23 = _swap_mel_shape_groups(pred, c0, "mel8_23") - pred
        e_24p = _swap_mel_shape_groups(pred, c0, "mel24p") - pred
        e_1_23 = _swap_mel_shape_groups(pred, c0, "mel1_23") - pred
        np.testing.assert_allclose(e_1_23, e_1_7 + e_8_23, atol=1e-10, rtol=0.0)
        # Total shape change preserves DC mean approximately except DC removal
        self.assertEqual(e_24p.shape, pred.shape)

        src = rng.normal(size=(12, 6))
        tgt = rng.normal(size=(15, 6))
        idx = _dtw_align_voiced_indices(src, tgt)
        self.assertEqual(idx.shape, (15,))
        self.assertTrue(np.all(np.diff(idx) >= 0))

    def test_parallel_notebook_template_ast_valid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_nb = Path(tmp) / "p9_parallel.ipynb"
            out_p = Path(tmp) / "prompts.json"
            build_parallel_notebook_template(out_nb=out_nb, out_prompts=out_p)
            self.assertLess(out_nb.stat().st_size, 50_000)
            self.assertTrue(out_p.is_file())
            nb = json.loads(out_nb.read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(nb["cells"]), 2)
            for cell in nb["cells"]:
                if cell["cell_type"] == "code":
                    ast.parse("".join(cell["source"]))

    def test_targets_notebook_ast_valid_when_present(self) -> None:
        if not MANIFEST_PATH.is_file():
            self.skipTest("heldout_manifest.json not frozen yet")
        with tempfile.TemporaryDirectory() as tmp:
            out_nb = Path(tmp) / "p9_targets.ipynb"
            out_bnd = Path(tmp) / "p9_bundle.zip"
            build_targets_notebook(
                heldout_manifest_path=MANIFEST_PATH,
                out_nb=out_nb,
                out_bundle=out_bnd,
                pre_transcribe=False,
            )
            self.assertLess(out_nb.stat().st_size, 50_000)
            self.assertTrue(out_bnd.is_file())
            nb = json.loads(out_nb.read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(nb["cells"]), 4)
            for cell in nb["cells"]:
                if cell["cell_type"] == "code":
                    ast.parse("".join(cell["source"]))
            with zipfile.ZipFile(out_bnd, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("meta.json", names)
                meta = json.loads(zf.read("meta.json").decode("utf-8"))
                self.assertEqual(len(meta["targets"]), 10)
                for spec in meta["targets"].values():
                    self.assertIn(spec["ref_wav"], names)

    def test_frozen_heldout_manifest_when_present(self) -> None:
        if not MANIFEST_PATH.is_file():
            self.skipTest("heldout_manifest.json not frozen yet")
        res = verify_heldout_manifest(MANIFEST_PATH)
        self.assertTrue(res["ok"], f"Manifest verification errors: {res['errors']}")
        self.assertEqual(res["n_targets"], 10)

    def test_campplus_embedder_sanity_when_present(self) -> None:
        if not CAMPPLUS_ONNX_PATH.is_file():
            self.skipTest("CAM++ ONNX model not downloaded")
        p73_dir = Path(r"D:\ZaWu\PyBotTTS\PyBot-TTS\exp_20_pybot_larynx\crossling_data\zh_male_ssb0073\wav")
        p05_dir = Path(r"D:\ZaWu\PyBotTTS\PyBot-TTS\legacy\exp_v8_data\corpus\zh\SSB0005")
        if not p73_dir.is_dir() or not p05_dir.is_dir():
            self.skipTest("Local sanity audio missing")
        jm = JudgeModels(load_asr=False, sv2="campplus")
        w73a = load_audio_16k_mono(sorted(p73_dir.glob("*.wav"))[0])
        w73b = load_audio_16k_mono(sorted(p73_dir.glob("*.wav"))[1])
        w05a = load_audio_16k_mono(sorted(p05_dir.glob("*.wav"))[0])
        e73a = jm.embed_sv2(w73a)
        e73b = jm.embed_sv2(w73b)
        e05a = jm.embed_sv2(w05a)
        self.assertEqual(e73a.shape, (192,))
        self.assertAlmostEqual(float(np.linalg.norm(e73a)), 1.0, places=4)
        self.assertGreater(float(np.dot(e73a, e73b)), 0.55)
        self.assertLess(float(np.dot(e73a, e05a)), 0.25)


if __name__ == "__main__":
    unittest.main()
