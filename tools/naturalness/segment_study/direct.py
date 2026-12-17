"""文字直出，复现 127–131 单段未经合辑音量匹配的原音。表演和指定停顿请用同目录 speak。"""

from __future__ import annotations
from dataclasses import asdict
import argparse
import json
from pathlib import Path
from ..c0_dynamics.corpus import digest
from ..c0_dynamics.control import HOP, SR
from ..c0_dynamics.public import pcm_hash
from ..harmonic_study import examples as ex
from ..source_study import perform, articulation as durations
from ..articulation_study import reading
from . import study as st, speak, diction as dc


def lengthen(item, ids, factor):
    if not 0.65 <= factor <= 1.65:
        raise ValueError("有声段倍率范围为 0.65 至 1.65")
    if factor == 1.0:
        return item
    requests = []
    for k in ids:
        _, b, e = item.spans[k]
        n = int(item.src.control.voiced[b:e].sum())
        if n < 4:
            raise ValueError("有声段太短，无法应用倍率")
        length = round(factor * n)
        if n != length:
            requests.append(durations.Length(k, k + 1, int(e - b + length - n), True))
    if not requests:
        return item
    grid = durations.plan(item, requests)
    out = durations.warp(item, grid)
    durations.verify(item, out, grid)
    return out


def render(plan, *, diction=speak.Diction(), factor=1.0, identity, changes=()):
    ids = diction.indices(plan.plan.words)
    s = diction.settings
    cost = speak.cost(plan.plan) if ids and s.support else None
    item, details = dc.perform(
        plan.current, plan.plan.words, ids, s, center=plan.center, delta=plan.motion, cost=cost
    )
    item = lengthen(item, ids, factor)
    y = ex.render(item.src)
    units = [
        dict(
            char=w["hanzi"],
            pronunciation=w["pinyin"],
            start=int(a) * HOP,
            rime=int(m) * HOP,
            end=int(b) * HOP,
        )
        for w, (a, m, b) in zip(plan.plan.words, item.spans, strict=True)
    ]
    doc = dict(
        version="W79",
        path="direct",
        source="text",
        voice=identity,
        seed=int(item.src.seed),
        sr=SR,
        frames=len(y),
        sha256=pcm_hash(y),
        units=units,
        target=[k + 1 for k in ids],
        articulation=details,
        readings=list(changes),
        factor=factor,
        diction=asdict(diction.settings),
        rests=[],
        inserted_breaks=[],
        notice=[],
    )
    return perform.Performance(y, doc, None)


class Actor(speak.Actor):
    def speak(self, text, *, diction=speak.Diction(), factor=1.0, seed=st.SEED):
        clean, overrides = reading.extract(text)
        if any(token in clean for token in ("[", "]", "**")):
            raise ValueError("直出接受普通文字和读音标记。表演、停顿、字调和指定时长请用 speak。")
        p, _ = speak.compile_line(clean, timing="native")
        plan, changes = self.prepare(p, overrides, seed)
        out = render(
            plan, diction=diction, factor=factor, identity=self.identity, changes=changes
        )
        out.receipt.update(text=p.speech.text, original_script=text)
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--seed", type=int, default=st.SEED)
    parser.add_argument("--reference", type=Path, action="append", default=[])
    parser.add_argument("--clarity", choices=tuple(speak.PRESETS), default="off")
    parser.add_argument(
        "--unit",
        type=int,
        action="append",
        default=[],
        help="指定字序号，从 1 开始。默认 t/d 加 ian/ie",
    )
    parser.add_argument(
        "--factor", type=float, default=1.0, help="仅对指定字有声韵母应用的时长倍率"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    try:
        q = Actor(args.reference).speak(
            args.text,
            diction=speak.preset(args.clarity, args.unit),
            seed=args.seed,
            factor=args.factor,
        )
        if args.out is None:
            key = digest(json.dumps(q.receipt, sort_keys=True))[:8]
            args.out = (
                st.DEST / "renders" / ("direct-" + q.receipt["sha256"][:14] + "-" + key + ".wav")
            )
            args.out.parent.mkdir(parents=True, exist_ok=True)
            if args.receipt is None:
                args.receipt = args.out.with_suffix(".json")
        print(json.dumps(q.save(args.out, args.receipt), ensure_ascii=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
