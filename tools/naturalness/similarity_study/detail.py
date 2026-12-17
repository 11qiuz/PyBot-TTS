"""Render descriptive tables directly from sealed aggregate results."""

from __future__ import annotations
from . import study as st, observations as ob, registry as reg

DISPLAY = {
    "soft": "轻柔",
    "relief": "松口气",
    "contained": "压抑愤怒",
    "call": "大喊",
    "tear": "哭腔",
    "urgent": "示警加大喊",
    "serious": "认真",
    "up": "升 2 半音",
    "down": "降 2 半音",
    "seedA": "种子 A",
    "seedB": "种子 B",
}


def pretty(n, precision=3, signed=False):
    if round(n, precision) == 0:
        n = 0.0
    value = f"{n:+.{precision}f}" if signed else f"{n:.{precision}f}"
    return value.replace("-", "−")


def triple(v, key, term="mean"):
    return " / ".join(pretty(v[m][key][term], signed=term == "delta") for m in ob.MODELS)


def delta(d, precision=3):
    v = pretty(d["delta"], precision, True)
    return v + " [" + ", ".join(pretty(f, precision) for f in d["interval"]) + "]"


def table(headers, rows):
    def row(v):
        if len(v) != len(headers):
            raise ValueError("Column count")
        return "| " + " | ".join(str(x) for x in v) + " |"

    return "\n".join([row(headers), row(["---"] * len(headers)), *(row(r) for r in rows)])


def identity(sp):
    return "ind" if sp == "welt" else "prompt"


def comparisons(main):
    columns = ["声线", "量", "ECAPA", "CAM++", "WavLM"]
    rows = []
    for s in st.SP:
        d = main["changes"][s + ".full.read-r52"]
        for key, name in (
            (identity(s), "对独立录音" if s == "welt" else "对提示"),
            ("pairs", "跨句"),
        ):
            rows.append([st.NAMES[s], name, *(delta(d[m][key], 4) for m in ob.MODELS)])
    return table(columns, rows)


def performance(main):
    chg = main["changes"]
    out = [
        "# 表演、音高与种子对照",
        "[返回 162 句主表](main.md) · [全部差值、低分尾部与区间](results/main-changes.csv)",
        "每个角色用相同的 22 句，共 300 个规范化目标字。七个表演条件分别与无标签表演入口比较。升降调和两组换种子分别与当前直出比较。表演只在句首加指令，标签按原有作用域处理，时长和发声可以一起变化。指定移调对全段有声帧施加同一半音差，保持时钟、清浊和预期功率。种子 A 和 B 在原种子上分别加 30100 与 60200，整条重建。",
        "表内三联均按 ECAPA / CAM++ / WavLM 排列。对目标变化是两版分别对同一个真人参照打分再相减，正值为更近。同句两版余弦直接比较两条成品，越小代表变化越大。跨句指条件内 231 个异句对的平均。基频变化取各句实测 F0 中位数之比的半音变化，再对 22 句取中位数。CER 差单位为百分点。",
    ]
    for s in st.SP:
        out.append(
            "## " + st.NAMES[s] + (" · 独立真人中心" if s == "welt" else " · 单条建声提示")
        )
        f = identity(s)
        rows = []
        for scope, ref in (("act", "stage"), ("fixed", "read")):
            v = main["groups"][s + "." + scope + "." + ref]
            rows.append(
                [
                    "表演入口" if ref == "stage" else "当前直出",
                    triple(v, f),
                    triple(v, "pairs"),
                    pretty(v["f50"]["median"], 1),
                    pretty(v["cer"]["rate"], 2) + "%",
                ]
            )
        out.append(table(["基线", "对目标", "跨句", "F0 中位 Hz", "CER"], rows))
        rows = []
        for arm, label in DISPLAY.items():
            act = arm in reg.ACT
            prefix = s + (".act." if act else ".fixed.") + arm
            d = chg[prefix + ("-stage" if act else "-read")]
            g = main["groups"][prefix]
            if d["count"] != 22 or g["cer"]["n"] != 300:
                raise ValueError("Unexpected panel")
            rows.append(
                [
                    label,
                    pretty(d["f0_st"]["median"], 2, True),
                    pretty(d["length_ratio"]["median"], 3),
                    triple(d, f, "delta"),
                    triple(d, "aligned"),
                    triple(g, "pairs"),
                    pretty(d["cer"]["delta"], 2, True),
                ]
            )
        out.append(
            table(["条件", "Δ半音", "时长比", "对目标变化", "同句两版余弦", "跨句", "ΔCER"], rows)
        )
        d = chg[s + ".act.call-contained"]
        out.append(
            "从压抑愤怒换到大喊，同句两版余弦为 "
            + triple(d, "aligned")
            + "，实测 F0 中位变化 "
            + pretty(d["f0_st"]["median"], 2, True)
            + " 半音。"
        )
    out.extend(
        [
            "## 可以解读到哪里",
            "示警加大喊同时改变音区、谱形、时长和发声强度。它的实测音高提升也明显超过 2 个半音，两组的差无法直接估计纯音高以外的因果贡献。换种子时身份均值较稳，单句音频及转写仍可能不同。不能以身份得分替代语气意图、声音自然度、呼吸拟真度或听写。",
        ]
    )
    return "\n\n".join(out) + "\n"


def cohorts(main):
    out = [
        "# 文字分组与低分尾部",
        "[主表](main.md) · [全部配对结果](results/main-changes.csv)",
        "对目标为 Welt 对独立留样，另两人对单条提示。每组均为当前直出减 R5.2。跨句差按删除一整句计算区间。CER 差按相同抽样文本重算两个字符错误总数与分母。不同验证模型不做混合分。单位与口径见[冻结协议](judge-protocol.md)。",
        comparisons(main),
    ]
    for s in st.SP:
        out.append("## " + st.NAMES[s])
        rows = []
        for phase in ("full", *reg.CORPORA):
            d = main["changes"][s + "." + phase + ".read-r52"]
            rows.append(
                [
                    phase,
                    d["count"],
                    triple(d, identity(s), "delta"),
                    triple(d, "pairs", "delta"),
                    delta(d["cer"], 2),
                ]
            )
        out.append(table(["语料", "句数", "对目标变化", "跨句变化", "ΔCER 百分点及区间"], rows))
        rows = []
        for a, label in zip(reg.BASE, ("R5.2", "moving", "当前直出", "表演入口"), strict=True):
            d = main["groups"][s + ".full." + a]
            rows.append(
                [
                    label,
                    triple(d, identity(s), "p05"),
                    triple(d, "pairs", "p05"),
                    pretty(d["seconds"]["median"], 2),
                    pretty(d["f50"]["median"], 1),
                    pretty(d["range_st"]["median"], 2),
                ]
            )
        out.append(
            table(
                [
                    "路径",
                    "对目标第 5 百分位",
                    "跨句第 5 百分位",
                    "时长中位秒",
                    "F0 中位 Hz",
                    "句内 10–90 分位宽度中位半音",
                ],
                rows,
            )
        )
    return "\n\n".join(out) + "\n"


def main():
    report = st.read(ob.DOC / "main-summary.json")
    for file, body in (("performance", performance(report)), ("cohorts", cohorts(report))):
        st.store(st.DOCS / (file + ".md"), body.encode("utf8"))
    print("Exported main tables.")


if __name__ == "__main__":
    main()
