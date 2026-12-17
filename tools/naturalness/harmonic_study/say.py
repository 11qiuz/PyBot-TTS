"""普通话纯文字研究入口。需要本机 R5.2 文字底座和已冻结的数值模型。"""

from __future__ import annotations
from functools import lru_cache
import argparse
import hashlib
import io
import json
from pathlib import Path
import wave
import numpy as np
from ..c0_dynamics.control import SR, clean
from ..c0_dynamics.public import pcm_hash
from ..register_study import scripts, pulse_form
from . import study as st, mixture as m, flow, calibration as cal, energy_clock as clock

STYLES = ("plan", "moving", "heal", "diction", "broad")


@lru_cache(maxsize=1)
def planner():
    from ..cyber_r52.render import Voices

    return Voices()


def generate(text, seed=6391, style="moving"):
    """Generate from a new text. Takes no corpus ID, alignment, goal waveform or reference."""
    if style not in STYLES:
        raise ValueError("未知读法")
    clean()
    ctrl, words, t = scripts.from_text(text, seed, planner())
    state = m.setup(ctrl, seed, words, t)
    if style == "plan":
        source = state.plan
    elif style == "moving":
        source = flow.voice(state, "moving")
    elif style == "heal":
        source = cal.text(state, "heal")
    else:
        source = clock.read(state, style).src
    y = pulse_form.render(pulse_form.build(source, "bands"))
    clean()
    return y


def encode(y):
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or not y.size or not np.isfinite(y).all() or not 0.0 < np.max(abs(y)) < 1.0:
        raise ValueError("合成输出无效")
    q = np.rint(y * (1 << 23)).clip(-(1 << 23), (1 << 23) - 1).astype("<i4")
    data = io.BytesIO()
    with wave.open(data, "wb") as f:
        f.setparams((1, 3, SR, 0, "NONE", "not compressed"))
        f.writeframes(q.view(np.uint8).reshape(-1, 4)[:, :3].tobytes())
    out = data.getvalue()
    if hashlib.sha256(out).hexdigest() != pcm_hash(y):
        raise ValueError("编码结果不一致")
    return out


def publish(y, dest):
    p = Path(dest)
    if p.suffix.lower() != ".wav" or p.is_symlink():
        raise ValueError("请给出普通的 .wav 输出路径")
    data = encode(y)
    if p.exists() and p.read_bytes() != data:
        raise FileExistsError("已存在不同内容，保留原文件 " + str(p))
    st.write(p, data)
    return {"file": str(p.resolve()), "seconds": len(y) / SR, "sha256": pcm_hash(y)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("text", help="普通话句子")
    p.add_argument("--style", choices=STYLES, default="moving")
    p.add_argument("--seed", type=int, default=6391)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    y = generate(args.text, args.seed, args.style)
    out = args.out or st.DEST / "renders" / (args.style + "-" + pcm_hash(y)[:12] + ".wav")
    print(json.dumps(publish(y, out), ensure_ascii=False))


if __name__ == "__main__":
    main()
