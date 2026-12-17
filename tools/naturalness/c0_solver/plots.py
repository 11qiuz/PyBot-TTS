"""Fixed SVG figures of the validated statistics; each unit gets its own scale."""

from __future__ import annotations

import argparse
import math

from ..c0_dynamics.corpus import read
from ..c0_prediction.charts import Plot, INK, MUTED, TEAL, OCHRE, GRAY, LINE
from .corpus import DOCS


def inverse(numerical, real):
    surface = Plot(
        "同一个求解器，换了目标后能恢复到多准",
        "S1   全部有声位置的 Q 误差，数值越小越好。每行 72 句，六位说话人等权。",
        670,
    )
    cases = [
        ("same", "已知解 · 原种子"),
        ("other", "同目标 · 换种子"),
        ("mix", "Q 实测 · 其余预测"),
        ("full", "全部 37 项实测"),
    ]
    arms = [
        ("plain22", "原方法 22 步", GRAY),
        ("plain66", "原方法 66 步", TEAL),
        ("free66", "去正则 66 步", OCHRE),
    ]

    def value(x, y):
        table = numerical if x in ("same", "other") else real
        return table["scores"][x + "_" + y]["q_raw"]["mean"]

    limit = max(value(x, y) for x, _ in cases for y, _, _ in arms)
    limit = math.ceil(limit / 0.02) * 0.02
    if not 0.0 < limit <= 1.0:
        raise ValueError("Unexpected scale")
    start = 260
    width = 396
    for j in range(5):
        x = start + width * j / 4
        surface.line(x, 178, x, 520, LINE)
        surface.text(x, 161, f"{limit*j/4:.3f}", 17, MUTED, "middle")
    for j, (_, title, color) in enumerate(arms):
        surface.text(762 + 119 * j, 161, title, 17, color, "middle", True)
    surface.text(42, 161, "目标与声源", 18, MUTED)
    surface.line(40, 178, 1060, 178)
    for i, (name, label) in enumerate(cases):
        y = 219 + i * 85
        surface.text(42, y + 6, label, 19, INK, bold=True)
        for j, (arm, _, color) in enumerate(arms):
            v = value(name, arm)
            x = start + width * v / limit
            h = y + 15 * (j - 1)
            surface.rect(start, h - 5, x - start, 10, color)
            surface.text(762 + 119 * j, y + 7, f"{v:.5f}", 18, color, "middle")
        surface.line(40, y + 44, 1060, y + 44)
    surface.rect(40, 548, 1020, 92, "#edf6f5")
    surface.text(
        57, 582, "前两行共用同一批自生成目标。只有第一行给定了确定能实现目标的同一种子。", 18
    )
    surface.text(
        57, 614, "后两行的 Q 目标完全相同，其余控制来源不同。各行变化不能直接折算成听感差异。", 18
    )
    return surface.raw()


def contrast(real):
    p = Plot(
        "只改变频带之间的交叉项，哪些误差会变",
        "S1   联合减逐带，均为 66 步。圆点是平均差，线段是对 20 项主比较校正后的区间。",
        815,
    )
    cols = [("mix", "仅 Q 实测"), ("full", "全部实测"), ("pred", "全部预测")]
    rows = [
        ("q_raw", "Q 目标误差", "千分之一", 1000),
        ("repeat1", "中频一周期误差", "千分之一", 1000),
        ("cm_mismatch", "音高不一致 · cm", "百分点", 100),
        ("ac_mismatch", "音高不一致 · ac", "百分点", 100),
    ]
    for j, (key, title) in enumerate(cols):
        p.text(360 + 274 * j, 164, title, 21, INK, "middle", True)
    p.text(42, 164, "读数与单位", 19, MUTED)
    p.line(40, 181, 1060, 181)
    for j, (metric, title, units, factor) in enumerate(rows):
        y = 233 + j * 132
        values = [real["contrasts"][k + "_rank66-" + k + "_diag66"][metric] for k, _ in cols]
        if any(abs(d["coverage"] - 0.9975) > 1e-10 for d in values):
            raise ValueError("Not adjusted")
        cap = max(0.01, max(max(abs(d["hi"]), abs(d["lo"])) for d in values) * factor * 1.06)
        cap = math.ceil(cap * 10) / 10
        p.text(42, y - 7, title, 19, INK, bold=True)
        p.text(42, y + 23, units, 17, MUTED)
        p.text(42, y + 50, "横轴 ±" + f"{cap:.1f}", 16, MUTED)
        for i, d in enumerate(values):
            x = 360 + i * 274
            lo, avg, hi = [d[k] * factor for k in ("lo", "mean", "hi")]

            def map_x(t):
                return x + 109 * t / cap

            ink = TEAL if hi < 0 else OCHRE if lo > 0 else GRAY
            p.line(x - 109, y, x + 109, y, LINE, 2)
            p.line(x, y - 20, x, y + 20, MUTED, 1.5)
            p.line(map_x(lo), y, map_x(hi), y, ink, 4)
            for v in (lo, hi):
                p.line(map_x(v), y - 6, map_x(v), y + 6, ink, 2)
            p.dot(map_x(avg), y, 4 if j == 0 else 6, ink)
            digits = 3 if factor == 100 else 2
            label = f"{avg:+.{digits}f}   [{lo:+.{digits}f}, {hi:+.{digits}f}]".replace("-", "−")
            p.text(x, y + 50, label, 17, ink, "middle", True)
        p.line(40, y + 80, 1060, y + 80)
    for x, txt, color in [
        (52, "左侧，联合误差较低", TEAL),
        (424, "区间跨零，未分清", GRAY),
        (780, "右侧，逐带误差较低", OCHRE),
    ]:
        p.dot(x, 758, 6, color)
        p.text(x + 18, 765, txt, 18, color)
    return p.raw()


def validate(check=True):
    numerical = read(DOCS / "positive.json")
    real = read(DOCS / "real.json")
    out = []
    for name, body in [("inverse", inverse(numerical, real)), ("contrast", contrast(real))]:
        path = DOCS / (name + ".svg")
        if not check and not path.exists():
            path.write_bytes(body)
        if path.read_bytes() != body:
            raise ValueError("Figure mismatch " + name)
        out.append(path)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    print(validate(p.parse_args().check))
