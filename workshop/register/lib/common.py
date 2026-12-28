"""Read only the submitted clips and shared tables, build controls in a scratch folder."""
import hashlib
import json
import math
import os
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

ROOT = Path.cwd()
HERE = ROOT
CACHE = ROOT / 'analysis'
LAB = Path(__file__).resolve().parent
PRIORS = LAB.parent / 'priors'
ASSETS = LAB.parents[1] / 'assets'
SR, HOP = 24000, 120


def clean():
    prohibited = {'torch', 'onnxruntime', 'tensorflow', 'transformers', 'whisper'}
    if prohibited & sys.modules.keys():
        raise RuntimeError('请从单独的 CPU 进程登记声音。')


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False,
                               default=lambda x: x.tolist() if isinstance(x, (np.ndarray, np.generic))
                               else str(x)), encoding='utf-8')


def read(path):
    return json.loads(Path(path).read_bytes())


def load(path):
    x, sr = sf.read(path, always_2d=True)
    x = x.mean(1)
    if sr != SR:
        g = math.gcd(sr, SR)
        x = signal.resample_poly(x, SR // g, sr // g, window=('kaiser', 8.6))
    if len(x) < SR or not np.isfinite(x).all() or np.ptp(x) < 1e-6:
        raise ValueError("请提供至少一秒且包含清晰人声的 WAV。")
    return x
