"""Offline diagnostics for the independent Mandarin performance engine.

Use python -B -m tools.expressive_research.<experiment> from the repository root.
"""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp_20_pybot_larynx" / "samples" / "expressive_research"
OUT.mkdir(exist_ok=True)
for key in ("TEMP", "TMP", "TMPDIR"):
    os.environ[key] = str(OUT)
