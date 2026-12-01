"""AST guard ensuring runtime PyBot-TTS packages never import neural deps or tools/judge."""
from __future__ import annotations

import ast
from collections import deque
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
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


if __name__ == "__main__":
    unittest.main()
