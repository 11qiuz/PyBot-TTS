"""W61. 从文字发声，修改指定字词的时长时保留前后发声段的随机驱动。"""

from __future__ import annotations
import json
from ..c0_dynamics.control import HOP, SR, clean
from ..c0_dynamics.public import pcm_hash
from . import articulation as ar, timed, rests, room, local_engine, perform, direct


def units(table, length, events):
    """Map language-independent articulation boundaries to output samples."""
    points = []
    for i, span in enumerate(table):
        offset = sum(
            (q.stop - q.start) - (q.old_stop - q.old_start) for q in events if q.after <= i
        )
        lo, mid, hi = (min(length, int(j) * HOP + offset) for j in span)
        if not 0 <= lo <= mid <= hi <= length or (points and points[-1]["end"] > lo):
            raise ValueError("输出时钟不一致")
        points.append(dict(start=lo, rime=mid, end=hi))
    return points


def shift(base, a, req):
    g = ar.plan(base, req)
    out = timed.transport(a, base, ar.warp(base, g), g)
    ar.verify(base, out, g)
    return out, g


def emit(base, item, grid, pauses, *, strict=True):
    engine = local_engine.build(base, item, "both")
    y = room.render(base, item, engine, grid)
    return rests._write(y, rests._locate(item, y, pauses), strict)


def lengths(words, req, logs):
    out = []
    for r, info in zip(req, logs, strict=True):
        a = words[r.first]["rime" if r.nucleus else "start"]
        b = words[r.end - 1]["end"]
        if b - a != r.frames * HOP:
            raise ValueError("发音时间超出成品范围")
        out.append(dict(**info, start=a, end=b))
    return out


def perform_line(
    a,
    script,
    req,
    *,
    text,
    identity,
    amount=1.0,
    state=None,
    accent="full",
    strict=False,
    mode="auto",
    timing="shared",
    address="event",
):
    if address not in ("event", "serial") or not 0.0 <= amount <= 1.5:
        raise ValueError("无效随机地址方式或表演强度")
    base, after, _ = timed.perform(a, script, amount=amount, state=state, accent=accent)
    item, g = shift(base, a, req)
    seed = int(a.plan.seed)
    if address == "serial":
        return direct.finish(
            item,
            a,
            script,
            req,
            g.logs,
            text=text,
            accent=accent,
            strict=strict,
            seed=seed,
            amount=amount,
            mode=mode,
            timing=timing,
            identity=identity,
            state=after,
        )
    # No requested time change means the standard W56/W59 engine can be
    # used directly. W61a and W61b check exact equivalence on this path.
    result = (
        emit(base, item, g, script.rests, strict=strict)
        if g.touched.any()
        else rests.render(item, script.rests, strict=strict)
    )
    points = units(item.spans, len(result.y), result.events)
    words = [
        dict(**z, char=w["hanzi"], pronunciation=w["pinyin"])
        for w, z in zip(a.words, points, strict=True)
    ]
    notice = ["无标点处加入了逗号，重新规划发音。"] if script.inserted else []
    for e in result.events:
        if e.stop - e.start != e.requested:
            notice.append(
                f"第 {e.after} 个发音单元后有受保护的弱音，实际间隔 {(e.stop-e.start)*1000/SR:g} 毫秒。"
            )
    receipt = dict(
        version="W61",
        source="text",
        text=script.text,
        script=script.annotated,
        original_script=text,
        voice=identity,
        seed=seed,
        amount=amount,
        mode=mode,
        timing=timing,
        accent=accent,
        address=address,
        sample_rate=SR,
        frames=len(result.y),
        units=words,
        rests=[v.log() for v in result.events],
        lengths=lengths(words, req, g.logs),
        inserted_breaks=list(script.inserted),
        explicit=list(script.explicit),
        sha256=pcm_hash(result.y),
        notice=notice,
    )
    clean()
    return perform.Performance(result.y, receipt, after)


class Actor(perform.Actor):
    def speak(
        self,
        text,
        *,
        seed=6391,
        amount=1.0,
        mode="auto",
        timing="shared",
        strict=False,
        state=None,
        accent="full",
        address="event",
    ):
        p, req = timed.parse(text, mode, timing)
        a = self.base(p.text, seed)
        return perform_line(
            a,
            p,
            req,
            text=text,
            identity=self.identity,
            amount=amount,
            state=state,
            accent=accent,
            strict=strict,
            mode=mode,
            timing=timing,
            address=address,
        )


def main():
    p = perform.options()
    p.description = __doc__
    p.epilog = "例句『我还以为，[停顿 415ms][时长 470ms]**再也**[/时长]见不到你了。』。字词时长为 5ms 的整数倍。"
    p.add_argument(
        "--accent",
        choices=("full", "protected"),
        default="full",
        help="full 沿用 W56，protected 限制额外高音并补给时长和力度",
    )
    p.add_argument(
        "--address",
        choices=("event", "serial"),
        default="event",
        help="event 稳定改时后的随机驱动，serial 复现 W60",
    )
    a = p.parse_args()
    try:
        q = Actor(a.reference).speak(
            a.text,
            seed=a.seed,
            amount=a.amount,
            mode=a.mode,
            timing=a.timing,
            strict=a.strict,
            accent=a.accent,
            address=a.address,
        )
        result = q.save(a.out, a.receipt)
        print(
            json.dumps(
                dict(**result, lengths=q.receipt["lengths"], address=a.address),
                ensure_ascii=False,
            )
        )
    except (OSError, ValueError) as err:
        p.error(str(err))


if __name__ == "__main__":
    main()
