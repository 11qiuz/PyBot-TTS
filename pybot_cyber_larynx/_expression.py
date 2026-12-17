"""Intonation and relative timing above the lexical tones for R5 native speech."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from tools.naturalness.zh_p9_trajectory_match import DB, rms_db
from pybot_singer.performance.source import predicted_db

from ._contour import at_level, curve, limit, reflow, semitones, shape_voice, suffix_timing

from ._breathing import phrases as _phrases, airflow


@dataclass(frozen=True)
class Delivery:
    hz: float = 207.0
    form: float = 0.958
    pace: float = 0.97
    spread: float = 0.95
    anchor: float = 0.27
    smooth: float = 1.0
    tail: float = 0.78
    timing: float = 0.86
    vol: float = 0.92
    mark: float = 1.0
    intimate: float = 0.85
    correct: float = 0.44
    decl: float = 1.12
    lift: float = 1.0
    flow: float = 1.0
    press: float = 0.84
    response: float = 1.0
    pause: float = 1.0
    lead: float = 1.0
    call: float = 1.0


_DELIVERY = {
    "soft": Delivery(
        hz=202.0,
        form=0.953,
        spread=0.99,
        pace=0.945,
        anchor=0.28,
        decl=1.16,
        mark=1.27,
        intimate=1.13,
        tail=1.16,
        lift=1.21,
        timing=1.14,
        pause=1.27,
        lead=1.28,
    ),
    "lively": Delivery(
        hz=214.0,
        form=0.974,
        spread=1.09,
        pace=1.01,
        anchor=0.41,
        decl=1.19,
        mark=1.32,
        intimate=0.89,
        tail=1.01,
        lift=1.42,
        timing=1.15,
        lead=1.42,
        flow=1.17,
        response=1.28,
        vol=1.13,
    ),
    "low": Delivery(
        hz=126.0,
        form=0.861,
        spread=0.86,
        pace=1.0,
        anchor=0.33,
        decl=0.86,
        mark=1.26,
        intimate=0.67,
        tail=0.72,
        lift=1.28,
        timing=0.94,
        smooth=1.26,
        correct=0.63,
    ),
}


def _smoothstep(x):
    u = np.clip(x, 0, 1)
    return u * u * (3 - 2 * u)


def _tone_shape(tone, x, arch, final):
    if tone == 1:
        return 3.05 - 0.55 * x
    if tone == 2:
        return -1.04 + 3.49 * _smoothstep((x - 0.27) / 0.7) - 0.77 * arch
    if tone == 3:
        return -1.51 - 1.54 * x - 1.63 * arch + (1.8 if final else 0.35) * _smoothstep((x - 0.69) / 0.31)
    if tone == 4:
        return 3.62 - 6.23 * _smoothstep((x - 0.08) / 0.89)
    return -1.38 - 0.76 * x


def _targets(u, c, p):
    """Place one or two accents per breath group, then shape the vowels around them."""
    v = c.voiced
    h = p.hz
    n = len(v)
    t0 = semitones(c, h)
    base_db = rms_db(c.log_env)
    ref = np.percentile(base_db[v], 84)
    # Differentiate a change of topic, a continuation and a change of direction.
    pitch = np.zeros(n)
    vol = np.zeros(n)
    dt = np.ones(n)
    relax = np.zeros(n)
    stress = np.zeros(n)
    pre = np.ones(n)
    idx = np.arange(n)
    flat = np.flatnonzero(v)
    for i, j in _phrases(u):
        chars = [w["hanzi"] for w in u.units[i : j + 1]]
        t = "".join(chars)
        mark = u.units[j]["punct_after"]
        ln = j - i + 1
        sent = j + 1 == len(u.spans) or mark in ("。", "？", "！", "?", "!", ".")
        call = ln == 1 and t in ("喂", "嗯", "唉", "哦", "欸", "哎", "好", "啊", "诶")
        wh = any(
            w in t
            for w in (
                "什么",
                "怎么",
                "谁",
                "几",
                "哪",
                "啥",
                "为啥",
                "多少",
                "为什么",
                "多远",
                "多久",
                "是不是",
                "有没有",
                "能不能",
                "怎么样",
            )
        )
        request = mark in ("？", "?") or t.endswith(("吗", "嘛"))
        alert = mark in ("！", "!")
        tail = t.endswith(("呢", "吗", "吧", "啊", "嘛", "呀", "啦", "哦", "了", "呐", "么"))
        keep = not sent and mark in ("，", ",", "、", ":", "：")
        lead = i == 0 or u.units[i - 1]["punct_after"] in ("。", "！", "？", "?", "!", ".")
        pivot = t.startswith(
            (
                "可是",
                "但是",
                "其实",
                "只是",
                "所以",
                "然后",
                "反而",
                "就",
                "还有",
                "不过",
                "没",
                "不",
                "突然",
                "才",
                "谁",
                "却",
                "你看",
                "我看",
                "好像",
                "我想",
                "还是",
            )
        )
        a = u.spans[i][0]
        b = u.spans[j][2]
        seg = slice(a, b)
        x = (np.arange(b - a) + 0.5) / (b - a)
        k = np.arange(b - a) + 0.5
        promin = np.asarray([w["prominence"][0] for w in u.units[i : j + 1]], dtype=float)
        for m, k0 in enumerate(chars):
            w = u.units[m + i]
            if k0 in "这那我他你她就的们也和了" or w["tone"] == 5:
                promin[m] -= 0.43
            elif k0 in "怎什么谁哪几别先再又还太真好第很等快慢听看想让从最刚要能会才":
                promin[m] += 0.42
            if k0 in "不没" and m < ln - 1:
                promin[m] += 0.13
        peak = np.argmax(promin)
        if wh:
            hit = [m for m, k0 in enumerate(chars) if k0 in "谁怎哪几为什多"]
            if hit:
                peak = hit[0]
        if ln >= 9:
            cand = promin.copy()
            cand[max(0, peak - 2) : peak + 3] = -100.0
            second = np.argmax(cand)
        else:
            second = -1
        peak_pos = 0.5 * (u.spans[i + peak][1] + u.spans[i + peak][2]) - a
        # Short anticipatory rise, main accent, then a gradual lowering of the rest of the phrase.
        promloc = np.exp(-(((k - peak_pos) / min(52.0, (b - a) * 0.61)) ** 2))
        after = _smoothstep((k - peak_pos - 8.0) / np.clip((b - a) * 0.31, 30, 111))
        start = np.exp(-k / 24.0)
        middle = np.sin(np.pi * x)
        ell = np.clip((b - a) * 0.40, 36, 87)
        late = _smoothstep((k - (b - a - ell)) / ell)
        closure = _smoothstep((k - (b - a - 31.0)) / 31.0)
        trailing = _smoothstep((k - (b - a - 12.0)) / 12.0)
        register = (1.0 if lead else 0.26) * p.lead * (1.0 - x) ** 2.3
        if pivot:
            register += 0.81 * (0.52 - x)
        if not lead and t.startswith(("就", "其实", "我", "是", "也", "还")):
            register -= 0.71 * (1.0 - x)
        if sent and not request:
            register -= p.decl * (1.07 * late + 1.14 * closure + 0.66 * x)
        if request:
            register += p.lift * ((1.24 if wh else 2.18) * late + (1.06 if wh else 1.84) * closure)
        if keep:
            register += p.lift * (0.71 * late + 0.29 * closure)
        if alert:
            register += 1.4 - 1.3 * x
        pitch[seg] += register + p.mark * (0.84 * promloc - 0.76 * after + 0.30 * middle)
        vol[seg] += (
            0.82 * promloc
            - 0.7 * after
            - 0.67 * start
            + 0.34 * middle
            - 1.01 * late
            - 1.42 * closure
            - 1.62 * trailing
        )
        if request or alert:
            vol[seg] += 0.74 + 0.83 * late
        if call:
            pitch[seg] += p.call * (-1.85 + x * 1.6 + 1.6 * middle) - 0.47 * closure
            vol[seg] += -2.0 * start - 0.33 - 0.72 * closure
            dt[seg] *= 1.0 + p.call * (0.09 + 0.24 * middle)
        if ln < 4 and not call:
            dt[seg] *= 1.0 + 0.025 * p.timing
        relax[seg] = p.tail * (0.24 * start + 0.25 * x + 0.63 * late + 0.52 * closure)
        for m in range(i, j + 1):
            w = u.units[m]
            a0, r0, b0 = u.spans[m]
            ss = slice(a0, b0)
            c0 = w["hanzi"]
            tone = w["tone"]
            voiced = v[ss]
            weight = promin[m - i].clip(-1.1, 1.0)
            fx = 0.31 * weight + (
                0.74 if m == peak + i else 0.43 if m == second + i and second >= 0 else -0.12
            )
            if ln < 3:
                fx *= 0.47
            weak = tone == 5 or w["is_func_word"]
            if weak and m != j:
                fx -= 0.21
            y = np.clip((np.arange(a0, b0) + 0.5 - r0) / max(1, b0 - r0), 0.0, 1.0)
            z = np.sin(np.pi * y)
            # Anchor selected TRAIN contours near a stylized surface-tone prior,
            # with a lighter constraint for short, reduced syllables.
            target = _tone_shape(tone, y, z, m == j)
            if m == j and tone == 5 and tail:
                target += 1.6 * y if request else -0.4
            # Reject an entire syllable sitting in an improbable register.
            diff = t0[ss] - target
            if voiced.any():
                bias = np.median(diff[voiced])
                fix = np.sign(bias) * max(0.0, abs(bias) - 2.5)
                pitch[ss] -= p.anchor * (0.73 * diff + 1.16 * fix)
            sign = {1: 1.0, 2: 0.19, 3: -0.63, 4: 0.83, 5: 0.12}[tone]
            slope = {1: -0.25, 2: 1.02, 3: -0.22, 4: -1.2, 5: -0.30}[tone]
            pitch[ss] += p.mark * fx * (sign * (0.64 + 0.48 * z) + (y - 0.5) * slope * 1.89)
            vol[ss] += 1.42 * fx
            if ln > 1:
                adjust = 0.105 * fx - (0.128 if weak and m < j else 0.044)
                if m == i:
                    adjust += 0.09
                if m == j:
                    adjust += 0.29 * p.response if tail else (0.065 if sent else 0.055)
                    if not sent and not keep:
                        adjust -= 0.064
                elif m + 1 == j and tail:
                    adjust += 0.064
                if m > peak + i and m < j:
                    adjust -= 0.032
                if m + 1 == peak + i and m != i:
                    adjust -= 0.068
                if m == i and c0 in "你我这那" and not w["is_word_final"]:
                    adjust -= 0.071
                if m == j and c0 in "呢呀吗啊啦吧" and request:
                    pitch[ss] += 0.92 * _smoothstep(y)
                dt[ss] *= 1.0 + p.timing * adjust * (0.22 + 0.64 * z + 0.14 * y)
                if m < j and w["prosodic_break"] >= 2:
                    how = min(16, b0 - a0)
                    dt[b0 - how : b0] += np.linspace(0, 0.32, how) * p.flow
                    vol[b0 - how : b0] -= np.linspace(0, 1.22, how)
            stress[ss] = fx
        if j + 1 < len(u.units):
            gap = slice(b, u.spans[j + 1][0])
            length = 1.0
            if sent:
                length = (1.043 if ln >= 3 else 0.96) * p.pause
            elif keep:
                length = (1.08 if ln >= 3 else 1.31) * np.sqrt(p.pause)
            elif not mark:
                length = 0.71
            if call:
                length = 1.32 * p.pause
            if t in (
                "等一下",
                "等等",
                "别动",
                "听",
                "你听",
                "你看",
                "你猜",
                "真的",
                "是吗",
                "怎么了",
                "然后呢",
                "没什么",
            ):
                length *= 1.24
            pre[gap] = np.clip(length, 0.63, 1.91)
    delta = smooth(pitch, 3.75 * p.smooth)
    pitch = t0 + delta
    pitch = 0.53 * pitch + 0.47 * smooth(pitch, 2.46 * p.smooth)
    pitch = 12.6 * np.tanh(pitch / 12.55)
    # A continuous rhythm over voiced stretches. Clip its slope at front-end gaps.
    x = np.interp(idx, flat, pitch[v])
    x = smooth(x, 2.42 * p.smooth)
    pv = smooth(v.astype(float), 1.27)
    pitch += 0.46 * p.smooth * (x - pitch)
    c.f0_hz[v] = (h * np.exp2(pitch[v] / 12)).clip(63.0, 469.0)
    levels = base_db + limit(p.vol * smooth(vol, 3.0), 5.1)
    effort = smooth(
        np.clip((levels - ref) / 13.0, -1.52, 0.62) * 0.53 + pitch / 16.0 + stress * 0.14, 2.65
    )
    air = smooth(relax + 0.52 - 0.74 * effort, 2.1).clip(0.10, 1.96)
    c.bap[v] = np.clip(
        c.bap[v] + p.intimate * air[v, None] * np.array([0.039, 0.067, 0.142, 0.178, 0.18, 0.09]),
        0.006,
        0.94,
    )
    c.rd[v] = np.clip(c.rd[v] + p.intimate * (0.113 * air[v] - 0.08 * effort[v]), 0.72, 1.71)
    roughness = (relax + 0.076) * np.clip((-pitch - 0.25) / 5.0, 0.0, 1.0)
    c.jitter_frac[v] = np.clip(c.jitter_frac[v] + 0.014 * roughness[v], 0.003, 0.039)
    c.shimmer_frac[v] = np.clip(c.shimmer_frac[v] + 0.054 * roughness[v], 0.016, 0.166)
    warm = curve(
        [0, 160, 270, 420, 720, 1250, 1800, 2600, 3400, 5100, 8100, 12000],
        [0.2, 0.51, 0.74, 0.33, 0.15, 0.04, -0.05, -0.42, -1.19, -1.78, -1.88, -2.12],
    )
    bright = curve(
        [0, 220, 440, 780, 1640, 2450, 3700, 7900], [0.0, -0.19, 0.0, 0.35, 0.72, 1.0, 1.0, 1.0]
    )
    shape = (
        p.intimate * warm * (0.54 + 0.46 * pv[:, None])
        + p.press * (1.07 * effort - 0.81 * relax)[:, None] * bright
    )
    c.log_env[:] = at_level(c.log_env + DB * shape, levels)
    err = levels - predicted_db(c, wide_glottal=True)
    err -= np.median(err[v])
    c.log_env += DB * (p.correct * smooth(np.clip(err, -3.4, 3.4) * pv, 1.23))[:, None]
    dt = smooth(dt, 2.16)
    dt *= pre
    dt += (1.0 / p.pace - 1.0) * (0.32 + 0.68 * pv)
    return c, dt.clip(0.59, 1.95)


def speak_controls(u, style, seed):
    if style == "clear":
        c = shape_voice(u)
        dt = suffix_timing(u, np.ones(len(c.voiced)))
        return reflow(c, dt) if np.any(dt != 1.0) else c
    p = _DELIVERY[style]
    c = shape_voice(
        u, hz=p.hz, form=p.form, depth=0.88 - 0.21 * (p.hz < 160.0), focus=p.spread, release=p.tail
    )
    if not c.voiced.any():
        return c
    c, dt = _targets(u, c, p)
    airflow(u, c, p.form, seed, intake=-37.2 if style == "soft" else None)
    return reflow(c, suffix_timing(u, dt))
