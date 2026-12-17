"""Content-independent listening subset. Only audition copies are level matched."""

from __future__ import annotations
from pathlib import Path
import argparse
import hashlib
import io
import wave
import numpy as np
import soundfile as sf
from . import study as st, registry as reg

SAMPLE = 24000
DIR = st.OUT / "Blind"
DOC = st.DOCS / "answer-key.json"
LABEL = {"welt": "Welt", "huo": "Huo", "zhuang": "Zhuang"}
PROTOCOL = st.DOCS / "synthesis-protocol.md"


def design():
    prompts = list(reg.published())
    dev = [r for r in prompts if r["corpus"] == "dev10"]
    fresh = [r for r in prompts if r["corpus"] == "fresh12"]
    n = 135
    for r in (dev[0], dev[9], fresh[0], fresh[5]):
        for sp in st.SP:
            if r["corpus"] == "dev10":
                arms = ("r52", "read", "f5") if sp == "welt" else ("r52", "read")
            else:
                arms = ("stage", "contained", "call")
            yield n, r, sp, arms
            n += 1
    yield 147, dev[2], "one", ("r52", "read", "f5")


def pack(y):
    if y.ndim != 1 or not np.isfinite(y).all() or np.max(abs(y)) > 0.84:
        raise ValueError("Unsafe peak")
    v = np.rint(y * 8388608).astype("<i4")
    stream = io.BytesIO()
    with wave.open(stream, "wb") as w:
        w.setparams((1, 3, SAMPLE, 0, "NONE", "not compressed"))
        w.writeframes(v.view(np.uint8).reshape(-1, 4)[:, :3].tobytes())
    return stream.getvalue()


def order(n, arm):
    return hashlib.sha256(f"85001|{n}|{arm}".encode("ascii")).hexdigest()


def prepare(item):
    path = reg.verify(item)
    x, sr = sf.read(path)
    if sr != SAMPLE or x.ndim != 1:
        raise ValueError("Unsupported media")
    step = sr // 100
    energy = np.mean(np.pad(x, (0, -len(x) % step)).reshape(-1, step) ** 2, axis=1)
    level = np.quantile(energy, 0.95)
    if level <= 0:
        raise ValueError("No signal")
    # Keep a 100 ms margin. No internal mute edits or dynamic compression.
    ii = np.flatnonzero(energy > level * 1.0e-4)
    a = max(0, (int(ii[0]) - 10) * step)
    b = min(len(x), (int(ii[-1]) + 11) * step)
    pressure = float(np.sqrt(np.mean(energy[energy > level * 1.0e-3])))
    return x[a:b] / pressure, dict(crop=[a, b], active_rms=pressure)


def make(n, speaker, data):
    names = sorted(data, key=lambda m: order(n, m))
    bits = [prepare(data[m]) for m in names]
    gain = min(10 ** (-23 / 20), 0.82 / max(np.max(abs(x)) for x, _ in bits))
    combined = [np.zeros(int(0.22 * SAMPLE))]
    parts = []
    for m, (x, d) in zip(names, bits, strict=True):
        if parts:
            combined.append(np.zeros(int(0.82 * SAMPLE)))
        a = sum(map(len, combined))
        combined.append(gain * x)
        row = data[m]
        parts.append(
            dict(
                name=m,
                start=a,
                end=a + len(x),
                id=row["id"],
                sha256=row["sha256"],
                gain_db=20 * np.log10(gain / d["active_rms"]),
                **d,
            )
        )
    combined.append(np.zeros(int(0.28 * SAMPLE)))
    y = np.concatenate(combined)
    path = DIR / (str(n) + "-" + LABEL[speaker] + ".wav")
    st.store(path, pack(y))
    z, sr = sf.read(path)
    if sr != SAMPLE or len(y) != len(z) or np.max(abs(y - z)) > 1.0 / 2**24:
        raise ValueError("Wrong encoded samples")
    return dict(
        number=n,
        sp=speaker,
        file=path.name,
        frames=len(y),
        sha256=st.sha(path),
        text=data[names[0]]["text"],
        takes=parts,
    )


def guide():
    return """# 身份与读法试听

这批由已经生成的单句组成。已按每组有效语音的平均电平调音量，组内顺序打乱。每遍之间留 0.82 秒。可以分几次听。同一组的几遍都说同一句话。无需猜引擎或情绪标签。

第一轮建议只听 135、138，再从两条女声里选一对。记录第一耳听成什么，哪一遍最像你熟悉的角色，哪一遍说得最自然。这两项可以选不同的遍，也允许写听不出差异。再记一下同一角色换台词时有没有突然换人的感觉。

| 角色 | 第一组 | 第二组 | 换表演的两组 |
|---|---|---|---|
| Welt | 135，三遍 | 138，三遍 | 141、144，各三遍 |
| 藿藿 | 136，两遍 | 139，两遍 | 142、145，各三遍 |
| 庄方怡 | 137，两遍 | 140，两遍 | 143、146，各三遍 |

换表演时留意哪一遍开始失去角色、是谁在说是否还能听出来，以及有没有电流感、挤压或突变。若能指出字或大概秒数就更好。147 是另一个 Welt 对照，共三遍。没有放入任何真人参考片段。

这些编号仅隐藏版本。旧听过的台词、不同的时长或音质都可能提示来源。这是一人可做的探索性盲听。答案另存，建议听完再看。
"""


def publish(task):
    frozen = st.read(st.DOCS / "synthesis-lock.json")
    if frozen["inputs"]["files"][st.rel(PROTOCOL)] != st.sha(PROTOCOL):
        raise ValueError("Hearing plan changed")
    older = {r["uid"]: r for r in reg.historical()}
    items = []
    for n, r, target, arms in design():
        if n == 147 and task == "first":
            continue
        sp = "welt" if target == "one" else target
        cell = st.CACHE / "synthesis" / target / r["uid"] / "record.json"
        if st.read(cell)["version"] != frozen["sha256"]:
            raise ValueError("Changed generation")
        data = {a["arm"]: a for a in reg.case(target, reg.field(r)) if a["arm"] in arms}
        if "f5" in arms:
            data["f5"] = older[r["uid"]]
        if set(data) != set(arms) or any(
            z.get("text") != r["text"] or z["sp"] != sp for z in data.values()
        ):
            raise ValueError("Missing listening group")
        items.append(make(n, sp, data))
    if len(items) != (12 if task == "first" else 13):
        raise ValueError("Listening count")
    print(
        len(items),
        sum(len(z["takes"]) for z in items),
        round(sum(z["frames"] for z in items) / SAMPLE, 1),
        flush=True,
    )
    if task == "first":
        return
    if task == "verify":
        inputs = {z["id"]: z["sha256"] for z in reg.inputs("main")}
        if not all(inputs[t["id"]] == t["sha256"] for z in items for t in z["takes"]):
            raise ValueError("Listening take not in scoring manifest")
        if not DOC.exists():
            raise FileNotFoundError(DOC)
    st.store(DIR / "试听说明.md", guide().encode())
    st.save(
        DOC, dict(plan=st.sha(PROTOCOL), renderer=st.sha(Path(__file__).resolve()), items=items)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("first", "publish", "verify"))
    publish(parser.parse_args().task)
