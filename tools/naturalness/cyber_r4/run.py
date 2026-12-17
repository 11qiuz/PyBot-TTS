"""Rebuild the DEV-only R4 evidence using the existing local R3 inputs and model cache."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from tools.naturalness.cyber_r3.common import CACHE, REPO, WORKSPACE
from .corpus import SETS, OUT, R3
from .release_data import NATIVE

PYTHON_MODULE = "tools.naturalness.cyber_r4"
STAGES = ("render", "score", "extended", "release")


def environment(kind):
    paths = [REPO, REPO / "legacy", WORKSPACE]
    libraries = WORKSPACE / ".venvs"
    if kind == "check":
        paths.append(libraries / "pybot-eval-site")
    elif kind == "quality":
        paths.extend(libraries / f"pybot-{app}-site" for app in ("ruler", "eval", "tools"))
    elif kind != "runtime":
        raise ValueError(kind)
    return dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(map(str, paths)),
        PYTHONIOENCODING="utf-8",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONHASHSEED="2026",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        KMP_BLOCKTIME="0",
        OMP_WAIT_POLICY="PASSIVE",
        HF_HOME=str(CACHE / "hf"),
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TRANSFORMERS_OFFLINE="1",
        TORCH_HOME=str(CACHE / "torch"),
        NUMBA_CACHE_DIR=str(R3 / "numba_cache"),
        PYBOT_WHISPER_DEVICE="cuda",
    )


def invoke(kind, module, *args):
    cmd = [sys.executable, "-B", "-u", "-m", f"{PYTHON_MODULE}.{module}", *map(str, args)]
    print(f"[{kind}] {subprocess.list2cmdline(cmd)}", flush=True)
    subprocess.run(cmd, cwd=REPO, env=environment(kind), check=True)


def run(action: str, out: Path = OUT, prior: Path = R3):
    stages = STAGES if action == "all" else (action,)
    if any(s not in STAGES for s in stages):
        raise ValueError(f"Unknown phase {action}")
    names = (*SETS, "scenes")
    single = [f"{name}_{v}" for name in names for v in NATIVE]
    clones = [f"{name}_Clear" for name in names] + ["room24_Rebuilt", "scenes_Rebuilt"]
    loc = ("--out", out, "--prior", prior)
    if "render" in stages:
        invoke("runtime", "native", "--styles", "conversation", "neutral", "low", *loc)
        invoke("runtime", "clones", *loc)
    if "score" in stages:
        for grids in (single, clones):
            invoke("check", "evaluate", "checks", *grids, "--out", out)
        for stage in ("quality", "w2v"):
            invoke("quality", "evaluate", stage, *single, *clones, "--out", out)
        invoke("runtime", "report", "--quick", *loc)
    if "extended" in stages:
        more = [g for g in (*single, *clones) if g.startswith(("dev10_", "room24_"))]
        for stage in ("physics", "mos"):
            invoke("quality", "evaluate", stage, "dev10_Rebuilt", "--out", prior, "--prior-dev")
            invoke("quality", "evaluate", stage, *more, "--out", out)
    if "release" in stages:
        invoke("runtime", "report", *loc)
        invoke("runtime", "listening", *loc)
        invoke("runtime", "duets")
        invoke("runtime", "bundle")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=(*STAGES, "all"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--prior", type=Path, default=R3)
    params = parser.parse_args()
    run(params.phase, params.out.resolve(), params.prior.resolve())
