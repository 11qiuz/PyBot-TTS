"""Phrasal emphasis shared by timing, energy and pitch.

Use the text's interrogatives, negation and quantities as cues. Salience
is assigned across a group of words, with smaller contributions from its
neighbors. Reduce the effect for short commands and neutral tones.
"""

from __future__ import annotations
import re
import numpy as np
from scipy.ndimage import gaussian_filter1d as gf
from .phrasing import characters
from .predictors import Context

CONTENT = re.compile(
    "谁|哪儿|哪[个位家本天款件]|几点|什么|怎么|多久|多[少远高大重]|为什么|真的|其实|简直|根本|明明|难道|终于|已经|到底|反而|原来|竟然|特别|居然|果然|偏偏|从来|最[多少好]|千万|千万别|别|小心|慢点|一定|马上|必须|肯定|不可能|绝对|没[有想]|不是|都没|连|才|一(?=[毛百分钱步句口个把首杯张模眼场次点])|[零二三四五六七八九十几两半](?=[百十个件块月天分秒点字人米岁本杯年月日时])|[红蓝绿白黑黄]色|更(?=[好差高低远大快慢美])|还(?=[有在是会能])"
)
LIGHT = re.compile(
    "(?:我|你|他|她|它|咱|您)(?:们)?(?:把|就|想|给|也|会|要|说|在|是)?|这个|那个|一些|的话|那么|好像|怎么说|有点|一下|就是|可以|然后|但是|要是|可能|觉得|比如|因为|这里|这儿"
)


def focus_vector(group):
    text = characters(group)
    n = len(group)
    phase = np.linspace(0.0, 1.0, n)
    idx = np.arange(n)
    X = Context.phrase(group)
    t = X.tone
    cut = X.bg
    light = X.weak * 0.63
    light = np.where(t == 5, 1.0, light)
    for m in LIGHT.finditer(text):
        s = m.start()
        e = m.end()
        light[s:e] = np.maximum(light[s:e], 0.80 if s == 0 and e < n else 0.56)
    important = np.zeros(n)
    for m in CONTENT.finditer(text):
        s = m.start()
        e = m.end()
        important[s:e] = np.maximum(important[s:e], 1.0)
        if e < n and text[s] in "别才连":
            important[s + 1] = 0.83
    for i, w in enumerate(group):
        if w["focus"] and t[i] != 5:
            important[i] = max(important[i], 0.83)
    if n == 1:
        important[0] = 0.35
    if text.endswith("就是我") or text.endswith("是你"):
        important[-1] = 1.12
    # At least one focal word in a small phrase, avoid neighboring peaks.
    loc = np.minimum.accumulate(np.where(cut >= 1, idx, n - 1)[::-1])[::-1]
    heads = np.maximum.accumulate(np.where(X.before_brk >= 1, idx, 0))
    baseline = 0.14 + 0.55 * phase - 0.82 * light
    baseline += 0.32 * (idx == heads) + 0.24 * (idx == loc) - 0.48 * (t == 5) + 0.11 * (t == 1)
    score = baseline + 2.0 * important
    accents = np.zeros(n)
    foot = np.zeros(n)
    start = 0
    for i in range(n):
        if (cut[i] >= 2 and i - start >= 2 and n - i >= 3) or i + 1 == n:
            seg = slice(start, i + 1)
            a = score[seg]
            chosen = int(a.argmax()) + start
            level = np.minimum(1.25, 0.81 + 0.39 * important[chosen]) * (0.76 if i - start <= 1 else 1.0)
            if i + 1 == n and n > 3 and t[chosen] != 5 and important[chosen] < 0.4:
                level += 0.1
            accents[chosen] = level
            for j in range(heads[chosen], loc[chosen] + 1):
                if j != chosen:
                    accents[j] = max(accents[j], 0.56 * level * (1.0 - 0.86 * light[j]))
            if i - start >= 6:
                b = a.copy()
                b[max(0, heads[chosen] - start - 1) : loc[chosen] - start + 2] = -5.0
                pick = int(b.argmax()) + start
                if score[pick] > 0.15 and abs(pick - chosen) >= 3:
                    accents[pick] = max(accents[pick], 0.73 + 0.21 * important[pick])
            foot[seg] = np.linspace(1.0, -0.7, i - start + 1)
            start = i + 1
    strength = accents + 0.18 * important - 0.51 * light * (accents < 0.35)
    smooth = gf(strength, 0.85)
    center = strength.mean()
    accent = (strength - 0.56 * center) * 0.81 + smooth * 0.31
    accent -= 0.27
    if n < 4:
        accent *= 0.72
    if n == 1:
        accent[:] = 0.0
    move = gf(accents, 0.85) * 1.65
    move -= move.mean()
    # Each accent licenses quicker, less articulated function words before
    # it, as well as a longer and stronger focal syllable.
    lead = (idx < np.argmax(accents)) & (idx <= 1) & (n >= 5)
    stretch = accent * 0.244 - 0.063 * lead + 0.035 * (cut == 2) - 0.012 * (n > 6)
    stretch += np.where((t == 5) & (idx == n - 1), 0.025, 0.0)
    strongest = accents.argmax()
    # De-emphasize the trailing material in a question after its focus.
    post = np.maximum(0.0, idx - strongest).clip(0.0, 3.0) / 3.0
    pressure = accent * 2.90 + 0.85 * move - 0.55 * post + 0.20 * foot
    level = 1.14 * move + 0.52 * foot - 0.66 * post + 0.25 * np.maximum(strength, 0)
    off = level - 0.35 * level.mean()
    return np.column_stack([accent, stretch, pressure, off, post])


def apply(group, amount):
    for w, vector in zip(group, focus_vector(group), strict=True):
        w["prominence"] = amount * vector
        accent, stretch, pressure, offset, _ = w["prominence"]
        onset = w["onset_ms"]
        rime = w["duration_ms"] - onset
        w["onset_ms"] = float(onset * np.exp(0.61 * stretch))
        w["duration_ms"] = float(w["onset_ms"] + rime * np.exp(stretch))
        w["target_db"] = float(np.clip(w["target_db"] + pressure, -34.0, -10.0))
        w["gain_db"] = w["target_db"] + 21.5
        f = np.array(w["f0_3pt_st"])
        f = f * (1.0 + 0.20 * accent) + offset
        w["f0_3pt_st"] = f.clip(-11.0, 11.0).tolist()


def inflect(u):
    c = u.control
    v = c.voiced
    if not v.any():
        return
    f = c.f0_hz
    x = np.arange(len(f))
    st = np.interp(x, x[v], 12.0 * np.log2(f[v] / 238.0))
    off = np.zeros(len(st))
    mask = np.zeros(len(st))
    peak = np.zeros(len(st))
    for w, (start, s, r) in zip(u.units, u.spans, strict=True):
        a, _, _, h, post = w["prominence"]
        t = w["tone"]
        z = np.clip((np.arange(start, r) - s + 0.5) / (r - s), 0.0, 1.0)
        direction = np.where(
            t == 1,
            1.0,
            np.where(t == 2, -0.2 + 1.6 * z, np.where(t == 3, -1.1, np.where(t == 4, 1.3 - 2.2 * z, 0.0))),
        )
        mask[start:r] = h
        peak[start:r] = a * 0.28 - 0.12 * post
        off[start:r] = 1.46 * a * direction + np.where(
            t == 3, -0.52, np.where(t == 2, 0.74 * (z - 0.25), np.where(t == 4, 0.61 * (0.4 - z), 0.0))
        )
    z = st + gf(mask, 5.0) + gf(off, 2.4) + st * gf(peak, 3.25)
    f[v] = 238.0 * np.exp2(z[v].clip(-11.4, 11.4) / 12.0)
