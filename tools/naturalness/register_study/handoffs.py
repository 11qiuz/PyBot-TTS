"""Data-only plots for the timing diagnosis."""

from __future__ import annotations
import argparse
from ..c0_prediction.charts import Plot, INK, TEAL, OCHRE, MUTED, GRAY, LINE
from ..c0_dynamics.corpus import read
from . import corpus


def clock():
    q = read(corpus.DOCS / "pair_chain.json")["means"]
    labels = [
        ("donor", "底座供体录音", GRAY),
        ("store", "库中参数重合成", GRAY),
        ("store105", "原位置定为 105 Hz", OCHRE),
        ("flat", "拼入新句并定调", OCHRE),
        ("raw105", "加回韵律再定调", OCHRE),
        ("base", "R5.2 文字", INK),
        ("plan", "W28 文字", INK),
        ("mic", "Welt 录音", TEAL),
        ("c0", "Welt 同句重合成", TEAL),
    ]
    p = Plot(
        "在咝音附近，低频谷和高频峰谁先到",
        "W32b    36 句共 325 处连续衔接。每句等权。横轴为高频重心时间减低频谷重心时间，单位毫秒。",
        835,
    )

    def x(v):
        return 461 + v * 34

    for t in range(-6, 15, 2):
        a = x(t)
        p.text(a, 167, str(t).replace("-", "−"), 17, MUTED, "middle")
        p.line(a, 180, a, 664, MUTED if t == 0 else LINE, 1.8 if t == 0 else 1.2)
    p.text(40, 167, "发声阶段", 18, MUTED)
    p.text(1043, 167, "平均差", 18, MUTED, "end")
    p.line(40, 180, 1060, 180)
    for i, (key, label, color) in enumerate(labels):
        y = 207 + 53 * i
        v = q[key]["rate"]
        if not -6 <= v <= 14:
            raise ValueError("Outside figure")
        p.text(42, y + 7, label, 19, INK, bold=key in ("base", "plan", "mic"))
        p.line(x(0), y, x(v), y, color, 5)
        p.dot(x(v), y, 7, color)
        p.text(1043, y + 7, f"{v:+.2f}".replace("-", "−"), 20, color, "end", True)
        if i in (1, 4, 6):
            p.line(40, y + 26, 1060, y + 26)
    p.rect(40, 692, 1020, 111, "#edf6f5")
    p.text(
        58,
        726,
        "负值表示高频重心较早。45–235 Hz 与 3530–5860 Hz 分别采用低谷、高峰的加权重心。",
        18,
    )
    p.text(58, 756, "前三个橙色点只在发声前把有声帧定调。R5.2 与 W28 恢复各自原有的音高。", 18)
    p.text(
        58, 786, "供体录音与 Welt 在相应位置有相同声母，前后语境、说话人和录音条件仍可能不同。", 18
    )
    return p.raw()


def displace():
    p = Plot(
        "把高频气流往前移，平均偏差与局部误差如何变化",
        "W31c    7 句文字探针，1 ms 网格。左图为有符号时差，右图为每处取绝对值后的平均误差。",
        765,
    )
    z = read(corpus.DOCS / "advance_test.json")["means"]
    labels = [
        ("late", "高频后移 5 ms", GRAY),
        ("base", "原读法", INK),
        ("half", "高频半步", GRAY),
        ("early", "高频前移 5 ms", TEAL),
        ("ten", "连续前移两步", GRAY),
        ("low", "低频后移 5 ms", OCHRE),
        ("common", "全频前移 5 ms", GRAY),
        ("equal", "前强后弱", GRAY),
    ]
    goal = z["base"]["arc_goal_rate"]

    def x(v):
        return 411 + v * 24.0

    def r(v):
        return 682 + v * 28.0

    for a in (-8, -4, 0, 4, 8):
        p.text(x(a), 192, str(a).replace("-", "−"), 17, MUTED, "middle")
        p.line(x(a), 200, x(a), 601, LINE if a else GRAY)
    for a in (0, 3, 6, 9, 12):
        p.text(r(a), 192, str(a), 17, MUTED, "middle")
        p.line(r(a), 200, r(a), 601)
    p.text(40, 160, "操作", 19, INK, bold=True)
    p.text(410, 160, "平均时差  ms", 19, INK, "middle", True)
    p.text(854, 160, "逐处绝对误差  ms", 19, INK, "middle", True)
    p.line(x(goal), 200, x(goal), 601, "#88b2b2", 2.6)
    for i, (key, title, col) in enumerate(labels):
        a = z[key]["arc_rate"]
        b = z[key]["arc_err_rate"]
        y = 228 + i * 49
        p.text(41, y + 6, title, 18, INK, bold=key in ("early", "base", "low"))
        p.line(x(0), y, x(a), y, col, 2.2)
        p.dot(x(a), y, 6.5, col)
        p.text(x(a) + 10, y - 8, f"{a:+.2f}".replace("-", "−"), 16, col)
        p.rect(r(0), y - 6, b * 28, 12, col)
        p.text(r(b) + 10, y + 6, f"{b:.2f}", 17, col)
    p.rect(40, 631, 1020, 97, "#edf6f5")
    p.text(
        58,
        668,
        f"左图浅绿竖线是参考读数 −{abs(goal):.2f} ms。操作在合成前改变平方幅度指令，实际声音的移动量更小。",
        18,
    )
    p.text(
        58,
        701,
        "高频前移和低频后移都能改变相对次序。平均时差靠近参考，不能保证每一个字都改善。",
        18,
    )
    return p.raw()


def run(check=False):
    out = []
    for name, fn in (("handoffs", clock), ("advance", displace)):
        p = corpus.DOCS / (name + ".svg")
        data = fn()
        if not check and not p.exists():
            p.write_bytes(data)
        if p.read_bytes() != data:
            raise ValueError("Plot changed")
        out.append(p)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    print(run(p.parse_args().check))
