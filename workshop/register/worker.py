"""One-shot, offline, five-WAV analysis. Run only through register.enroll."""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE / "lib"), str(HERE.parent / "phrase/lib")]


def step(label):
    print(json.dumps({"step": label}, ensure_ascii=False), flush=True, file=sys.__stdout__)


def train_level(name, items, prompt, bank):
    import numpy as np
    from common import digest, dump
    import speaker
    import surrogate

    store = surrogate.location("rich")
    store.mkdir(exist_ok=True, parents=True)
    profile = store / (name + "-profile.npz")
    speaker.enrol(prompt).save(profile)
    fitted = speaker.Profile.load(profile)
    examples = [surrogate.train_one(row, fitted) for row in items]
    columns, origins = zip(*examples)
    power = store / (name + "-power.npz")
    np.savez(power, x2=np.concatenate(columns), length=list(map(len, columns)))
    dump(store / (name + ".json"),
         dict(source=digest(bank), profile=digest(profile), prompt=items[0]["sha256"],
              pair=origins, uid=[r["uid"] for r in items], sha=digest(power)))


def build(rows, key, label):
    import numpy as np
    from common import load, dump, digest, clean, ROOT
    import corpus, atlas, legacy, profiles, canonical, pairspace, multicca
    import behavior, clock_model, pressure_map, phone_reader, reading
    from context_voice import ContextVoice
    from lexical_path import Protected
    from equivalence import Correct
    from joint_moves import Boundary
    from reader2 import Compact
    from halfclock import joint_power
    import midpoints, segments, reader2, junction, pack, capsule, words

    clean()
    if len(rows) != 5:
        raise ValueError("需要五段录音。")
    name = 'local_' + key
    job = (name, 'rich')
    clips, texts, items = [], [], []
    for i, row in enumerate(rows):
        step(f"分析第 {i+1} 段录音")
        file = ROOT / f"{i+1}.wav"
        sha = digest(file)
        if sha != row["sha256"]:
            raise ValueError("登记期间录音发生变化。")
        text = row["text"]
        clips.append(load(file))
        texts.append(text)
        info = dict(uid=f"{name}-{i:05d}-{sha[:10]}", file=file, text=text,
                    sha256=sha, part="ref" if i else "prompt")
        encoded = corpus.encode((name, info))
        if 'error' in encoded or not np.isfinite(encoded.get('hz', np.nan)):
            raise ValueError(f"第 {i+1} 段无法对齐，请检查录音、字数和读法。")
        items.append(encoded)
    bank = corpus.STORE / ('rich-' + name + '.json')
    dump(bank, dict(rows=items, rejected=[], sp=name, mode='rich',
                    seconds=sum(r['n'] for r in items) * .005,
                    tokens=sum(len(r['spans']) for r in items)))
    offsets = np.cumsum([0] + [len(c) + 4320 for c in clips]).tolist()

    step("生成发音和读字档案")
    planner = legacy.enroll_many(clips, texts)
    a = profiles.pack(planner, np.zeros(72), np.zeros((1, 1)), 'small')
    step("对齐发音时标")
    atlas.Atlas(name)
    pairs = [canonical.one(r) for r in items]
    dump(canonical.PAIR / (name + '.json'), dict(source=digest(bank), pairs=pairs))
    pairspace.learn(name)
    multicca.calibrate(job)
    behavior.train(job)
    clock_model.train(job)
    step("计算音高、声压和音节衔接")
    train_level(name, items, clips[0], bank)
    pressure_map.learn(job)
    phone_reader.train(job)
    midpoints.compile_one(name)
    segments.fit_target(job)
    reader2.train(job)
    junction.train(name)
    step("生成频带控制")
    pack.compile_for(name)
    track = ContextVoice(name)
    maker = Protected(track)
    v = SimpleNamespace(a=track, maker=maker, model=clock_model.load_forest(track),
                        correct=Correct(maker, "relative"), midpoints=joint_power(track),
                        phase=Compact(track), boundary=Boundary(track),
                        curvature=pack.prepared(track.sp, track.digest))
    reading.pauses(track, words.predict("请稍等。"))
    b = capsule.pack(v)
    fields = capsule.unpack(b)
    if not np.array_equal(fields['tracks'], np.concatenate(track.tracks)):
        raise ValueError('登记校验失败。')
    folder = ROOT / "new"
    folder.mkdir()
    (folder / 'a.voice').write_bytes(a)
    (folder / 'b.voice').write_bytes(b)
    meta = dict(edition=1, method='A+vlx', key=key, label=label, offsets=offsets,
                low_coverage=bool(track.limited), bytes=dict(a=len(a), b=len(b)),
                a_sha=digest(folder / 'a.voice'), b_sha=digest(folder / 'b.voice'))
    dump(folder / 'voice.json', meta)
    clean()
    step("校验完成")


def main():
    if not __debug__:
        raise ValueError("请勿使用优化模式。")
    config = json.load(sys.stdin.buffer)
    with contextlib.redirect_stdout(sys.stderr):
        build(config["rows"], config["key"], config["label"])


if __name__ == "__main__":
    main()
