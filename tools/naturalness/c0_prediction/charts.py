"""Two static numerical plots. All displayed coordinates come from the exported studies."""

from __future__ import annotations
import argparse
from xml.etree import ElementTree as ET
from ..c0_dynamics.corpus import read, SPEAKERS
from .corpus import DOCS

INK = "#182d37"
MUTED = "#48616c"
TEAL = "#007c71"
OCHRE = "#ad4c21"
GRAY = "#536a81"
LINE = "#dce6ea"


class Plot:
    def __init__(self, title, subtitle, height):
        self.root = ET.Element(
            "svg",
            xmlns="http://www.w3.org/2000/svg",
            version="1.1",
            width="1100",
            height=str(height),
            viewBox=f"0 0 1100 {height}",
        )
        ET.SubElement(self.root, "title").text = title
        ET.SubElement(self.root, "desc").text = subtitle
        self.rect(0, 0, 1100, height, "#ffffff")
        self.rect(40, 41, 8, 31, TEAL)
        self.text(65, 68, title, 31, bold=True)
        self.text(40, 108, subtitle, 19, MUTED)

    def add(self, key, **attrs):
        return ET.SubElement(
            self.root, key, {k.replace("_", "-"): str(v) for k, v in attrs.items()}
        )

    def text(self, x, y, content, size=19, color=INK, anchor="start", bold=False):
        self.add(
            "text",
            x=x,
            y=y,
            font_family="'Microsoft YaHei', 'Noto Sans CJK SC', sans-serif",
            font_size=size,
            font_weight="bold" if bold else "normal",
            text_anchor=anchor,
            fill=color,
        ).text = content

    def rect(self, x, y, w, h, color):
        self.add("rect", x=x, y=y, width=w, height=h, fill=color)

    def dot(self, x, y, r, color):
        self.add("circle", cx=x, cy=y, r=r, fill=color)

    def line(self, x, y, xx, yy, color=LINE, width=1.5):
        self.add("line", x1=x, x2=xx, y1=y, y2=yy, stroke=color, stroke_width=width)

    def raw(self):
        ET.indent(self.root)
        return ET.tostring(self.root, encoding="utf-8", xml_declaration=True) + b"\n"


def timing():
    a = read(DOCS / "depth.json")["scores"]
    p = Plot(
        "按发音变化预测，六人的平均误差均降低",
        "P1   高频调制度误差越小越好。每行是一位说话人 12 句的平均值，比较时仅改变调制控制。",
        660,
    )
    keys = [
        ("self", "逐点预测", TEAL),
        ("base", "原 C0", GRAY),
        ("self_reverse", "段内反序", OCHRE),
    ]
    for i, (_, name, color) in enumerate(keys):
        x = 707 + 136 * i
        p.text(x, 160, name, 19, color, "middle", True)

    def loc(v):
        return 188 + (v - 0.09) * 2900

    for k in range(10, 25, 2):
        x = loc(k / 100)
        p.line(x, 185, x, 518)
        p.text(x, 160, f"{k/100:.2f}", 16, MUTED, "middle")
    p.text(40, 160, "说话人", 18, MUTED)
    p.line(40, 177, 1060, 177)
    p.rect(40, 530, 1020, 62, "#edf6f5")
    for j, sp in enumerate((*SPEAKERS, "平均")):
        y = 212 + j * 55 + (19 if j == 6 else 0)
        large = j == 6
        p.text(50, y + 7, sp, 20, INK, bold=large)
        coords = []
        for i, (arm, _, color) in enumerate(keys):
            v = a[arm]["pulse"]
            z = v["mean"] if large else v["by_speaker"][sp]
            coords.append(loc(z))
            p.text(707 + 136 * i, y + 7, f"{z:.4f}", 20, color, "middle", large)
        p.line(min(coords), y, max(coords), y, "#a5bac2", 3)
        for i, (_, _, color) in enumerate(keys):
            if i == 1:
                p.rect(coords[i] - 2, y - 10, 4, 20, color)
            else:
                p.dot(coords[i], y, 7, color)
    p.text(
        40,
        630,
        "反序保留每个有声段的数值集合。与逐点预测相比，72 句的误差全部上升。",
        18,
        MUTED,
    )
    return p.raw()


def disagreement():
    a = read(DOCS / "bridge.json")["scores"]
    p = Plot(
        "音高不一致有两种相反的缺测",
        "P4   累计平均差法。各项都以全部内部帧为分母，先逐句计算，再对六人等权平均。",
        548,
    )
    fields = (
        ("cm_lost", "仅合成缺测", OCHRE),
        ("cm_extra", "仅真人缺测", TEAL),
        ("cm_gross", "都可测，相差超过 7 半音", GRAY),
    )
    for (k, name, color), x in zip(fields, (41, 250, 450), strict=True):
        p.rect(x, 143, 18, 18, color)
        p.text(x + 28, 159, name, 18, INK)
    p.text(1045, 159, "总不一致", 18, MUTED, "end")
    p.line(40, 181, 1060, 181)
    labels = [
        ("anchor", "只校功率和调制"),
        ("joint", "再加两周期约束"),
        ("preserve", "保持加权均值"),
        ("blend", "等幅缩小改动"),
    ]
    for j, (arm, name) in enumerate(labels):
        y = 220 + 66 * j
        p.text(40, y + 7, name, 19, INK, bold=j < 2)
        x = 244
        for k, _, color in fields:
            v = a[arm][k]["mean"]
            w = 6150 * v
            p.rect(x, y - 21, w, 42, color)
            p.text(x + w / 2, y + 7, f"{100*v:.2f}%", 18, "#ffffff", "middle", True)
            x += w
        total = a[arm]["cm_mismatch"]["mean"]
        p.text(1045, y + 7, f"{100*total:.2f}%", 22, INK, "end", True)
    p.line(40, 463, 1060, 463)
    p.text(
        40,
        504,
        "加周期约束后，橙色部分增大，绿色部分缩小。另一种时域法未检出明确的总差。",
        18,
        MUTED,
    )
    return p.raw()


def validate(check=True):
    for name, produce in (("timing", timing), ("pitch", disagreement)):
        p = DOCS / (name + ".svg")
        body = produce()
        if not check:
            p.write_bytes(body)
        if body != p.read_bytes():
            raise ValueError("Unverified plot " + name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    validate(parser.parse_args().check)
