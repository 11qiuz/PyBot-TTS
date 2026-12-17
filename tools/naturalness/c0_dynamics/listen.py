"""Produce only newly synthesized, phase-free controlled comparisons. No microphone input."""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

from tools.naturalness.cyber_r4.say import write_wave
from .control import clean, load, select, SR
from .coordinates import levels, move
from .corpus import WORKSPACE, save, read, fingerprint
from .decoding import final, make
from .encoding import read as extended
from .intervention import pad
from .inverse import Rule
from .lattice import approximate
from .lesion import lesion
from .moment_fit import calculate, predict
from .public import load_public, pcm_hash, examples
from .recovery import blind, fixed
from .render import speech
from .timing import recover

DEST = WORKSPACE / "Downloads" / "PyBotTTS-C0-Dynamics"
PILOT = ("003467", "SSB03940325")
TEXT = (
    ("06-Reader", "studio", "f_105", "雨停了，树叶上还在往下滴水。"),
    ("07-Question", "welt", "SSB02730124", "这世上还有什么不可能呢。"),
    ("08-Try", "sparkle", "SSB03940005", "你现在想试试吗。"),
    ("09-After", "ssb0005", "f_107", "哎，你昨天说的那件事，后来怎么样了？"),
    ("10-Keys", "ssb0073", "f_100", "等一下，我好像把钥匙落在车里了。"),
)
GAP = 13200


def publish(dest, name, labels, waves, *, uid, sp, text, kind, check):
    if len(labels) != len(waves) or len(set(labels)) != len(labels):
        raise ValueError("Invalid comparison")
    if len({len(y) for y in waves}) != 1:
        raise ValueError("Mismatched durations")
    rms = [np.sqrt(np.mean(np.square(y.astype(float)))) for y in waves]
    target = min(rms)
    if not target > 0.004:
        raise ValueError("Silent stimulus")
    takes = []
    out = []
    for k, (label, y, s) in enumerate(zip(labels, waves, rms, strict=True)):
        if y.ndim != 1 or not np.isfinite(y).all() or np.max(abs(y)) >= 1.0:
            raise ValueError("Bad audio")
        if k:
            out.append(np.zeros(GAP))
        takes.append(
            dict(
                label=label,
                start=sum(map(len, out)),
                frames=len(y),
                input_sha256=pcm_hash(y),
                gain=float(target / s),
            )
        )
        out.append(y.astype(float) * (target / s))
    wave = np.concatenate(out)
    path = dest / (name + ".wav")
    if not check and not path.exists():
        write_wave(path, wave, SR)
    if fingerprint(path) != pcm_hash(wave):
        raise ValueError(f"Existing WAV does not match the experiment {path}")
    return dict(
        file=path.name,
        uid=uid,
        sp=sp,
        text=text,
        kind=kind,
        sr=SR,
        sha256=fingerprint(path),
        frames=len(wave),
        takes=takes,
    )


def comparisons():
    pilot = {r["uid"]: r for r in select(["pilot"])}
    r = pilot[PILOT[0]]
    info = dict(uid=r["uid"], sp=r["sp"], text="此种要求只能用荒唐来形容", kind="C0")
    c = load(r)
    seed = r["seed"]

    def synth(ctrl):
        return speech(pad(ctrl), seed)

    x = levels(c.log_env)[:, 0]
    shifted = move(c, x, np.arange(len(x)) + 6)
    repair, k = recover(shifted, r["sp"], local=False)
    if not (k == -6).all():
        raise ValueError("Unexpected global detection")
    yield "01-Clock", info, ["同步", "强度提前 30 ms", "盲恢复"], [
        synth(z) for z in (c, shifted, repair)
    ]
    local = lesion(c, seed + 40285)
    failed = local.broken
    k = blind(levels(failed.log_env), failed.voiced, r["sp"])
    yield "02-Local", info, ["共同变速", "局部相对错位", "盲恢复"], [
        synth(z) for z in (local.clean, failed, fixed(failed, k))
    ]
    engine = make(c, seed)
    pred = final(engine, predict(calculate(c), r["sp"]))[0]
    m = extended(r)[1]
    joint = final(engine, m)[0]
    yield "03-Moments", info, ["原 C0", "只给旧参数，估计新量", "新量来自同次发音"], [
        engine.initial.normalized,
        pred,
        joint,
    ]
    u = approximate(c, 64)
    old = final(make(u, seed), predict(calculate(u), r["sp"], keep="h64"))[0]
    new = final(make(approximate(c, 40), seed), m)[0]
    yield "04-Capacity", info, ["64 个谱参数，估计新量", "40 个谱参数加 24 个实测量"], [old, new]
    r = pilot[PILOT[1]]
    info = dict(uid=r["uid"], sp=r["sp"], text="七八四三零二零一", kind="C0")
    c, m = extended(r)
    alt, b = extended(r, alternate=True)
    engine = make(c, r["seed"])
    full = final(engine, m)[0]
    adjusted = final(make(alt, r["seed"]), b)[0]
    yield "05-Period", info, ["原 C0", "新量，保留原周期", "新量，联合重分析周期和谱"], [
        engine.initial.normalized,
        full,
        adjusted,
    ]
    public = {(ex.sp, ex.uid): ex for ex in examples()}
    for name, sp, uid, script in TEXT:
        ex = public[(sp, uid)]
        c = load_public(ex)
        engine = make(c, ex.seed, guard=0)
        base = engine.initial.normalized
        if pcm_hash(base) != ex.digest:
            raise ValueError("Unexpected text baseline")
        target = predict(calculate(c), "BZ" if sp == "studio" else "transfer")
        p = final(engine, target, rule=Rule(correlation=False))[0]
        joint = final(engine, target)[0]
        info = dict(uid=uid, sp=sp, text=script, kind="R5.2 DEV22")
        yield name, info, ["R5.2", "只调分带功率", "联合调节，全部从旧参数估计"], [base, p, joint]


def main(dest, check):
    from .recovery import verify
    from .moment_study import version

    header = {"restore": verify(), "joint": version(), "gap": GAP}
    rows = []
    for name, info, labels, waves in comparisons():
        item = publish(dest, name, labels, waves, check=check, **info)
        rows.append(item)
        print(
            item["file"],
            round(item["frames"] / SR, 3),
            round(min(t["gain"] for t in item["takes"]), 3),
            flush=True,
        )
    path = dest / "manifest.json"
    data = dict(header=header, items=rows)
    if not check and not path.exists():
        save(path, data)
    if read(path) != data:
        raise ValueError("Existing comparison metadata differs")
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--dest", type=Path, default=DEST)
    a = p.parse_args()
    main(a.dest, a.check)
