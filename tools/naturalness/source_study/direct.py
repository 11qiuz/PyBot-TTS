"""按句指挥普通话台词。支持情绪、重音、停顿、字长、韵长和短语时长。"""

from __future__ import annotations
from dataclasses import replace
import json
from ..c0_dynamics.control import HOP
from . import perform, timed


def finish(item, a, script, req, log, *, text, accent, **kwargs):
    take = perform.finish(item, a, script, version="W60", **kwargs)
    units = take.receipt["units"]
    records = []
    for r, data in zip(req, log, strict=True):
        start = units[r.first]["rime" if r.nucleus else "start"]
        end = units[r.end - 1]["end"]
        if end - start != r.frames * HOP:
            raise ValueError("目标触及发声边界，实际长度与要求不符")
        records.append(dict(**data, start=start, end=end))
    return replace(
        take, receipt=dict(**take.receipt, accent=accent, original_script=text, lengths=records)
    )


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
    ):
        plan, req = timed.parse(text, mode, timing)
        a = self.base(plan.text, seed)
        item, after, log = timed.perform(a, plan, req, amount=amount, state=state, accent=accent)
        return finish(
            item,
            a,
            plan,
            req,
            log,
            text=text,
            accent=accent,
            strict=strict,
            seed=seed,
            amount=amount,
            mode=mode,
            timing=timing,
            identity=self.identity,
            state=after,
        )


def main():
    p = perform.options()
    p.description = __doc__
    p.epilog = "例如『我还以为，[停顿 415ms][时长 465ms]**再也**[/时长]见不到你了。』。发音时长按 5ms 一帧设置。"
    p.add_argument(
        "--accent",
        choices=("full", "protected"),
        default="full",
        help="full 保留 W56，protected 重分配显式重音并保护过短的轻声",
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
        )
        out = q.save(a.out, a.receipt)
        print(json.dumps(dict(**out, lengths=q.receipt["lengths"]), ensure_ascii=False))
    except (ValueError, OSError) as err:
        p.error(str(err))


if __name__ == "__main__":
    main()
