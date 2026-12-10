"""AST guard ensuring runtime PyBot-TTS packages never import neural deps or tools/judge."""
from __future__ import annotations

import ast
from collections import deque
import dataclasses
from pathlib import Path
import pickle
import sys
import unittest
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "legacy") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "legacy"))
FORBIDDEN_TOP_LEVEL = frozenset(
    {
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
    }
)
SKIP_PARTS = {".git", "__pycache__", "crossling_data"}


def _should_skip(rel: Path) -> bool:
    return any(p in SKIP_PARTS or p.startswith("samples") for p in rel.parts)


def _build_module_index() -> tuple[dict[str, Path], dict[Path, str]]:
    mod_to_file: dict[str, Path] = {}
    file_to_mod: dict[Path, str] = {}
    for py in REPO_ROOT.rglob("*.py"):
        rel = py.relative_to(REPO_ROOT)
        if _should_skip(rel):
            continue
        sub = rel.relative_to("legacy") if rel.parts[0] == "legacy" else rel
        parts = list(sub.parts)
        mod = ".".join(parts[:-1]) if parts[-1] == "__init__.py" else ".".join(parts[:-1] + [parts[-1][:-3]])
        if mod:
            mod_to_file[mod] = py
            file_to_mod[py] = mod
    return mod_to_file, file_to_mod


def _resolve_rel(curr_mod: str, is_pkg: bool, level: int, module: str | None) -> str | None:
    if level > 0:
        parts = curr_mod.split(".")
        base = parts if is_pkg else parts[:-1]
        up = level - 1
        prefix = base[: len(base) - up] if up <= len(base) else []
        return ".".join(prefix + ([module] if module else [])) or None
    return module


def _inspect_file(py: Path, curr_mod: str, mod_to_file: dict[str, Path]) -> tuple[set[str], list[str]]:
    is_pkg = py.name == "__init__.py"
    tree = ast.parse(py.read_text(encoding="utf-8", errors="replace"), filename=str(py))
    local_deps: set[str] = set()
    external_tops: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in FORBIDDEN_TOP_LEVEL:
                    external_tops.append(alias.name)
                parts = alias.name.split(".")
                for i in range(len(parts), 0, -1):
                    cand = ".".join(parts[:i])
                    if cand in mod_to_file:
                        local_deps.add(cand)
                        break
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_rel(curr_mod, is_pkg, node.level, node.module)
            if base:
                top = base.split(".", 1)[0]
                if node.level == 0 and top in FORBIDDEN_TOP_LEVEL:
                    external_tops.append(base)
                if base in mod_to_file:
                    local_deps.add(base)
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    sub = f"{base}.{alias.name}"
                    if sub in mod_to_file:
                        local_deps.add(sub)
                    else:
                        parts = base.split(".")
                        for i in range(len(parts), 0, -1):
                            cand = ".".join(parts[:i])
                            if cand in mod_to_file:
                                local_deps.add(cand)
                                break

    expanded = set(local_deps)
    for d in local_deps:
        parts = d.split(".")
        for i in range(1, len(parts)):
            anc = ".".join(parts[:i])
            if anc in mod_to_file:
                expanded.add(anc)
    return expanded, external_tops


class TestRuntimeHasNoNeuralImports(unittest.TestCase):
    def test_runtime_closure_is_pure_dsp(self) -> None:
        mod_to_file, file_to_mod = _build_module_index()
        seeds = [
            "webui",
            "english_voice",
            "exp_20_pybot_larynx.multilingual",
        ] + sorted(
            file_to_mod[p]
            for p in (REPO_ROOT / "pybot_webui").glob("*.py")
            if p.name != "test_webui.py" and p in file_to_mod
        )

        seen = set(seeds)
        q = deque(seeds)
        violations: list[str] = []
        while q:
            m = q.popleft()
            py = mod_to_file.get(m)
            if py is None:
                continue
            deps, bad = _inspect_file(py, m, mod_to_file)
            for b in bad:
                violations.append(f"{py.relative_to(REPO_ROOT)} imports {b}")
            for d in deps:
                if d not in seen:
                    seen.add(d)
                    q.append(d)

        self.assertEqual(violations, [], f"Forbidden neural/judge imports found: {violations}")

    def test_active_runtime_has_no_pickle_dependency(self) -> None:
        from exp_v15_bznsyp_tts import SPEAKER_ASSETS_V15
        from exp_v15_bznsyp_tts.index_bznsyp_v15 import SPEAKER_ASSETS_V15_NPZ, load_speaker_assets_v15

        runtime_files: list[Path] = [
            REPO_ROOT / "webui.py",
            REPO_ROOT / "english_voice.py",
        ]
        runtime_files.extend(
            p for p in sorted((REPO_ROOT / "pybot_webui").glob("*.py")) if not p.name.startswith("test_")
        )
        runtime_files.extend(sorted((REPO_ROOT / "exp_20_pybot_larynx" / "larynx").glob("*.py")))
        runtime_files.extend(
            p
            for p in sorted((REPO_ROOT / "exp_20_pybot_larynx" / "multilingual").glob("*.py"))
            if not p.name.startswith("build_")
        )
        offline_prefixes = ("probe_", "verify_", "diag_", "audit_", "build_", "check_", "arctic_", "score_")
        runtime_files.extend(
            p
            for p in sorted((REPO_ROOT / "exp_20_pybot_larynx" / "clone").glob("*.py"))
            if not p.name.startswith(offline_prefixes) and p.name != "lj_context_templates.py"
        )

        pickle_violations: list[str] = []
        for py in runtime_files:
            if not py.is_file():
                continue
            tree = ast.parse(py.read_text(encoding="utf-8", errors="replace"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import) and any(a.name.split(".", 1)[0] == "pickle" for a in node.names):
                    pickle_violations.append(f"{py.relative_to(REPO_ROOT)} imports pickle")
                elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".", 1)[0] == "pickle":
                    pickle_violations.append(f"{py.relative_to(REPO_ROOT)} imports from pickle")
                elif isinstance(node, ast.Call):
                    for kw in node.keywords:
                        if kw.arg == "allow_pickle" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                            pickle_violations.append(f"{py.relative_to(REPO_ROOT)} passes allow_pickle=True")
        self.assertEqual(pickle_violations, [], f"Active runtime pickle usages found: {pickle_violations}")

        npz_paths = [SPEAKER_ASSETS_V15_NPZ] + sorted(
            p
            for p in (REPO_ROOT / "exp_20_pybot_larynx").rglob("*.npz")
            if not any(part.startswith("samples") or part == "crossling_data" for part in p.relative_to(REPO_ROOT).parts)
        )
        for npz_p in npz_paths:
            self.assertTrue(npz_p.is_file(), f"Missing expected .npz asset: {npz_p}")
            with np.load(npz_p, allow_pickle=False) as d:
                obj_keys = [k for k in d.files if str(d[k].dtype) == "object"]
                self.assertEqual(obj_keys, [], f"Object dtype found in {npz_p}: {obj_keys}")

        def _forbid_pickle(*_args, **_kwargs):
            raise AssertionError("pickle must not be invoked when loading runtime speaker assets")

        with (
            patch.object(pickle, "load", side_effect=_forbid_pickle),
            patch.object(pickle, "loads", side_effect=_forbid_pickle),
            patch.object(pickle, "Unpickler", side_effect=_forbid_pickle),
        ):
            assets_default = load_speaker_assets_v15()
            assets_legacy_arg = load_speaker_assets_v15(SPEAKER_ASSETS_V15)
        self.assertIn("glottal_bank", assets_default)
        self.assertIn("glottal_bank", assets_legacy_arg)

    def test_bznsyp_speaker_assets_npz_matches_pkl(self) -> None:
        from exp_v15_bznsyp_tts import SPEAKER_ASSETS_V15
        from exp_v15_bznsyp_tts.index_bznsyp_v15 import SPEAKER_ASSETS_V15_NPZ, load_speaker_assets_v15

        self.assertTrue(SPEAKER_ASSETS_V15_NPZ.is_file(), f"Missing {SPEAKER_ASSETS_V15_NPZ}")
        if not SPEAKER_ASSETS_V15.is_file():
            self.skipTest(f"Legacy pickle not present on disk: {SPEAKER_ASSETS_V15}")

        npz_assets = load_speaker_assets_v15(SPEAKER_ASSETS_V15_NPZ)
        pkl_assets = pickle.loads(SPEAKER_ASSETS_V15.read_bytes())
        self.assertEqual(set(npz_assets.keys()), set(pkl_assets.keys()))
        self.assertEqual(npz_assets["asset_train_ids"], pkl_assets["asset_train_ids"])

        def _assert_dc_eq(a, b, prefix: str) -> None:
            for f in dataclasses.fields(b):
                va = getattr(a, f.name)
                vb = getattr(b, f.name)
                if isinstance(vb, np.ndarray):
                    np.testing.assert_array_equal(va, vb, err_msg=f"{prefix}.{f.name}")
                elif dataclasses.is_dataclass(vb):
                    _assert_dc_eq(va, vb, f"{prefix}.{f.name}")
                elif isinstance(vb, float):
                    self.assertAlmostEqual(va, vb, places=12, msg=f"{prefix}.{f.name}")
                else:
                    self.assertEqual(va, vb, msg=f"{prefix}.{f.name}")

        _assert_dc_eq(npz_assets["profile_v2"], pkl_assets["profile_v2"], "profile_v2")
        _assert_dc_eq(npz_assets["profile_v5"], pkl_assets["profile_v5"], "profile_v5")
        _assert_dc_eq(npz_assets["glottal_bank"], pkl_assets["glottal_bank"], "glottal_bank")

        ub_n = npz_assets["fallback_unit_bank"]
        ub_p = pkl_assets["fallback_unit_bank"]
        self.assertEqual(ub_n.included_ids, ub_p.included_ids)
        self.assertEqual(ub_n.excluded_ids, ub_p.excluded_ids)
        self.assertEqual((ub_n.sr, ub_n.hop_samples, ub_n.n_fft), (ub_p.sr, ub_p.hop_samples, ub_p.n_fft))
        _assert_dc_eq(ub_n.canonical_profile, ub_p.canonical_profile, "fallback_unit_bank.canonical_profile")
        for grp in ("syllables", "onsets", "finals", "ipa_phones"):
            gn = getattr(ub_n, grp)
            gp = getattr(ub_p, grp)
            self.assertEqual(set(gn.keys()), set(gp.keys()), msg=grp)
            for k in gp:
                _assert_dc_eq(gn[k], gp[k], f"{grp}[{k}]")


if __name__ == "__main__":
    unittest.main()
