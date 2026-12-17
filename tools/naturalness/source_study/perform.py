"""可重复的普通话表演。参考音只用于本地建立音色。"""

from __future__ import annotations
from dataclasses import dataclass
import argparse
import json
from pathlib import Path
from ..c0_dynamics.control import SR, HOP, clean
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import fingerprint
from ..register_study import scripts
from ..harmonic_study import say, mixture
from . import study as st, pause_plan, rests, speakers, acting


@dataclass(frozen=True)
class Performance:
    audio: object
    receipt: dict
    state: object

    def save(self, path=None, receipt=None):
        dest = (
            Path(path)
            if path is not None
            else st.DEST / "renders" / ("take-" + self.receipt["sha256"][:16] + ".wav")
        )
        if receipt is not None:
            p = Path(receipt)
            if p.suffix.lower() != ".json" or p.is_symlink():
                raise ValueError("请使用普通 JSON 文件保存时间表")
            if p.exists() and json.loads(p.read_text(encoding="utf-8")) != self.receipt:
                raise FileExistsError("已有不同时间表 " + str(p))
        result = say.publish(self.audio, dest)
        if receipt is not None:
            st.preserve(p, self.receipt)
            result["receipt"] = str(p.resolve())
        result.update({k: self.receipt[k] for k in ("rests", "inserted_breaks", "notice")})
        return result


def finish(
    item, a, script, *, strict, seed, amount, mode, timing, identity, state, version="W57"
):
    result = rests.render(item, script.rests, strict=strict)
    if not len(result.y):
        raise ValueError("没有音频输出")
    notices = []
    if script.inserted:
        notices.append("无标点位置增加停顿，已为发音规划加入逗号。")
    for e in result.events:
        if e.stop - e.start != e.requested:
            notices.append(
                f"保留第 {e.after} 字旁的弱音，实际停顿 {(e.stop-e.start)*1000/SR:g} 毫秒。"
            )
    words = []
    for i, (word, span) in enumerate(zip(a.words, item.spans, strict=True)):
        offset = sum(
            (q.stop - q.start) - (q.old_stop - q.old_start) for q in result.events if q.after <= i
        )
        lo, mid, end = map(lambda x: min(len(result.y), int(x) * HOP + offset), span)
        if not 0 <= lo <= mid <= end <= len(result.y) or (words and words[-1]["end"] > lo):
            raise ValueError("输出时钟不一致")
        words.append(
            dict(char=word["hanzi"], pronunciation=word["pinyin"], start=lo, rime=mid, end=end)
        )
    doc = dict(
        version=version,
        source="text",
        text=script.text,
        script=script.annotated,
        voice=identity,
        seed=seed,
        amount=amount,
        mode=mode,
        timing=timing,
        sample_rate=SR,
        frames=len(result.y),
        units=words,
        rests=[e.log() for e in result.events],
        inserted_breaks=list(script.inserted),
        explicit=list(script.explicit),
        sha256=pcm_hash(result.y),
        notice=notices,
    )
    clean()
    return Performance(result.y, doc, state)


class Actor:
    """A reusable local identity with caller-owned emotional memory."""

    def __init__(self, references=()):
        if isinstance(references, (str, Path)):
            references = (references,)
        paths = tuple(map(Path, references))
        if any(not p.is_file() for p in paths):
            raise FileNotFoundError("参考文件不可用")
        self.identity = dict(
            name="local" if paths else "welt", sources=[fingerprint(p) for p in paths]
        )
        if paths:
            self.cloner = speakers.enrollment()
            self.voice = self.cloner.enroll("local", list(paths))
        else:
            self.cloner = None

    def base(self, text, seed):
        if type(seed) is not int or not 2026 <= seed < 2**31:
            raise ValueError("需要 2026 至 2147483647 之间的整数种子")
        if self.cloner is None:
            c, w, t = scripts.from_text(text, seed, say.planner())
            return mixture.setup(c, seed, w, t)
        info, _ = speakers.native(self.cloner, self.voice, text, seed)
        return speakers.setup(info)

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
    ):
        script = pause_plan.compile_script(text, mode, timing)
        a = self.base(script.text, seed)
        item, after = acting.perform(a, script.annotated, mode=mode, amount=amount, state=state)
        return finish(
            item,
            a,
            script,
            strict=strict,
            seed=seed,
            amount=amount,
            mode=mode,
            timing=timing,
            identity=self.identity,
            state=after,
        )


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("text", help="普通话台词，支持 [轻柔]、**重音**、[停顿 320ms] 等")
    p.add_argument("--seed", type=int, default=6391)
    p.add_argument("--amount", type=float, default=1.0, help="表演强度 0–1.5，0 为 moving 原读法")
    p.add_argument("--mode", default="auto", help="初始语气，例如 轻柔、认真、低落")
    p.add_argument(
        "--timing",
        choices=("native", "shared"),
        default="shared",
        help="共享标点停顿表，或保留原读法中的停顿。手写停顿优先",
    )
    p.add_argument(
        "--strict", action="store_true", help="若指定停顿短于受保护的弱音，停止并说明原因"
    )
    p.add_argument(
        "--reference",
        type=Path,
        action="append",
        default=[],
        help="本地建档 WAV，可重复指定。省略为 Welt",
    )
    p.add_argument("--out", type=Path)
    p.add_argument("--receipt", type=Path, help="保存 JSON 指令回执，位置单位为样本")
    return p


def main():
    p = options()
    a = p.parse_args()
    try:
        take = Actor(a.reference).speak(
            a.text, seed=a.seed, amount=a.amount, mode=a.mode, timing=a.timing, strict=a.strict
        )
        print(json.dumps(take.save(a.out, a.receipt), ensure_ascii=False))
    except (ValueError, OSError) as err:
        p.error(str(err))


if __name__ == "__main__":
    main()
