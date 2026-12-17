"""Two independent speakers taking turns. Retain every generated sample."""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np

from pybot_cyber_larynx.exchange import Reading
from pybot_cyber_larynx.mandarin import MandarinCloner, MandarinReader
from tools.naturalness.cyber_r4.say import DEV_VOICES

_SAMPLES_MS = 24
_END = "”’」』）"


def _parts(script):
    if not isinstance(script, str):
        raise ValueError("请按一行一句填写台词。")
    lines = [line.strip() for line in script.splitlines() if line.strip()]
    if len(lines) < 2 or any(not any(c.isalnum() for c in line) for line in lines):
        raise ValueError("双人对话需要至少两行有效台词，一人一句。")
    if "[" in script or "]" in script:
        raise ValueError("拼音标注只用于原生单人朗读。")
    return lines


def _quiet(x):
    """Estimate leading and trailing quiet in 5 ms blocks. Keep tails intact."""
    size = 5 * _SAMPLES_MS
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("无效的台词音频。")
    frames = np.pad(x.astype(float), (0, -len(x) % size)).reshape(-1, size)
    power = np.mean(frames**2, axis=1)
    spoken = np.flatnonzero(power > max(1.0e-10, np.percentile(power, 94) * 0.001))
    if not len(spoken):
        raise ValueError("台词中没有可辨认的语音。")
    return int(spoken[0] * size), max(0, len(x) - int(spoken[-1] + 1) * size)


def _performance(line, previous, last):
    text = line.rstrip(_END)
    short = sum(c.isalnum() for c in line) <= 6
    question = text.endswith(("?", "？"))
    reply = previous.rstrip(_END).endswith(("?", "？"))
    eager = text.endswith(("!", "！")) or text.startswith(("快", "等等", "别动", "哎"))
    quiet = text.startswith(("嗯", "嘘", "其实", "好吧", "没事", "刚睡", "我想", "没什么"))
    answer = short and reply and not quiet
    gap = 156 if eager or answer else 221 if reply else 304
    speed = 1.045 if eager else 0.951 if quiet or last else 1.0
    if quiet or previous.rstrip(_END).endswith(("…", "...", "——")):
        gap += 170
    if last and not eager:
        gap += 62
    style = "expressive" if (eager or question) and not quiet else "converse"
    return gap, speed, style


class Duet:
    """Alternate the native narrator with a development voice or a local enrollment."""

    def __init__(self, *, reader=None, cloner=None):
        self.reader = reader
        self.cloner = cloner

    def perform(
        self, script, *, partner="welt", seed=2026, rate=1.0, partner_first=False, hushed=False
    ):
        lines = _parts(script)
        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 2026:
            raise ValueError("对话种子须为不小于 2026 的整数。")
        if isinstance(rate, bool) or not isinstance(rate, Real) or not 0.3 <= rate <= 2.6:
            raise ValueError("原生语速须在 0.3 至 2.6 之间。")
        if isinstance(partner, str) and partner not in DEV_VOICES:
            raise ValueError("未知的对话声音。")
        if self.cloner is None:
            self.cloner = MandarinCloner()
        if self.reader is None:
            self.reader = MandarinReader()
        other = self.cloner.enroll_dev(partner) if isinstance(partner, str) else partner
        output, turns = [], []
        cursor = trailing = 0
        for i, line in enumerate(lines):
            target, speed, style = _performance(
                line, lines[i - 1] if i else "", i + 1 == len(lines)
            )
            take_seed = int(seed) + i
            if bool(i % 2) != bool(partner_first):
                preset = "hushed_speech" if hushed else "calibrated_speech"
                clip = self.cloner.speak(
                    line, voice=other, seed_idx=take_seed - 2026, preset=preset
                )
                if clip.meta.get("fallback"):
                    raise ValueError("此段参考音频未能生成新版对话。请换一段清晰的录音。")
            else:
                clip = self.reader.speak(
                    line,
                    style="hushed" if hushed else style,
                    rate=float(np.clip(rate * speed, 0.3, 2.6)),
                    seed=take_seed,
                )
            if clip.sr != 24000:
                raise ValueError("需要 24 kHz 语音。")
            lead, tail = _quiet(clip.wav)
            gap = max(0, target * _SAMPLES_MS - trailing - lead) if i else 0
            if gap:
                output.append(np.zeros(gap, dtype=clip.wav.dtype))
                cursor += gap
            turns.append(
                dict(
                    text=line,
                    offset=cursor,
                    frames=len(clip.wav),
                    gap_frames=gap,
                    audible_gap_ms=(trailing + lead + gap) / _SAMPLES_MS if i else 0.0,
                    **{
                        k: clip.meta[k]
                        for k in ("style", "rate", "speaker", "seed", "engine", "preset")
                        if k in clip.meta
                    },
                )
            )
            output.append(clip.wav)
            cursor += len(clip.wav)
            trailing = tail
        return Reading(np.concatenate(output), dict(engine="duet_r5_2", cloned=True, turns=turns))
