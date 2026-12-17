"""Read-only build of the detailed SV10 tables from sealed measurements."""

import argparse
import numpy as np
from ..similarity_study import study as st
from . import base as b
from .base import check

CARRIERS = (("0", "通用"), ("1", "内置"))
MODELS = ("ecapa", "campp", "wavlm")
NAMES = ["ECAPA", "CAM++", "WavLM"]
TITLES = {
    "000": "原序",
    "001": "仅同区",
    "010": "仅跨区",
    "011": "内部全部",
    "100": "仅边缘",
    "101": "边缘与同区",
    "110": "边缘与跨区",
    "111": "全段倒序",
    "edge": "边缘渐变",
    "inside": "内部渐变",
    "rime": "韵母内部硬置换",
    "smooth": "韵母内部渐变",
    "rim_edge": "匹配 1 · 边缘",
    "rim_inside": "匹配 1 · 内部",
    "core_inside": "匹配 2 · 内部",
    "core_rime": "匹配 2 · 韵母",
}
PRIMARY = {
    "011": "内部全部",
    "inside": "内部渐变",
    "smooth": "单韵母渐变",
    "matched_IE": "内部 − 边缘（匹配 1）",
    "matched_IL": "内部 − 单韵母（匹配 2）",
}


def number(x, d=3):
    return f"{x:+.{d}f}".replace("-", "−")


def interval(row, d=3):
    lo, hi = row["interval"]
    return number(row["delta"], d) + f" [{lo:.{d}f}, {hi:.{d}f}]".replace("-", "−")


def table(head, rows):
    def row(x):
        check(len(x) == len(head), "Column count")
        return "| " + " | ".join(map(str, x)) + " |"

    return "\n".join([row(head), row(["---"] * len(head)), *(row(r) for r in rows)])


def triple(x, field):
    return " / ".join(f'{x[m][field]["mean"]:.3f}' for m in MODELS)


def write_tables(z, u):
    g = z["groups"]
    q = z["terms"]
    c = z["control"]
    a = u["contrasts"]
    tests = z["signs"]
    out = [
        "# SV10　逐条件读数与配对方向",
        "[结论与解释](README.md) · [干预定义](timing-protocol.md) · [统计约定](listening-protocol.md) · [声学核验](signal-protocol.md) · [逐句文字和读数](results/utterances.csv) · [贡献与区间](results/effects.csv) · [逐句分项](results/marginals.csv) · [整体统计](results/summary.json)",
        "Welt，同一批 22 句共 300 字，两个发声背景。身份与跨句三联均按 ECAPA / CAM++ / WavLM-large 排列。身份为合成单句对独立真人中心或建声中心的平均余弦。跨句是每组 231 个不重复异句对均值。CER 是整组转写编辑数除以 300。三种声纹模型独立解读。原序在这里记作 000，全部错置记作 111。",
        "## 主要比较",
        "以下为损失。声纹按原序减错置，字错按错置减原序，单位为百分点。差值为正说明原序占优。两种匹配对先分别算损失，再按行标题相减。按文本配对重抽 10,000 次，括号内为 95% 描述区间。匹配在同一句同一种背景内进行，没有把两种背景当成 44 句。",
    ]

    def line(t, k, text):
        return [
            text,
            *[interval(q[t + "." + m + "_ind"][k], 4) for m in MODELS],
            interval(q[t + ".cer"][k], 2),
        ]

    for t, lab in (*CARRIERS, ("paired", "两载体逐句等权")):
        out += [
            "### " + lab,
            table(
                ["比较", *NAMES, "CER 损失"],
                [line(t, "111", "全倒序"), *(line(t, k, name) for k, name in PRIMARY.items())],
            ),
        ]
    out += [
        "## 三类帧对分别贡献了多少",
        "每项按六种交换次序平均。最先换和最后换指其他两项均保持原序和已置换的情况。三项平均贡献逐句加和等于全倒序损失。另列边缘与内部的四格交互，及边缘固定时内部两类之间的四格交互。交互是联合改变的损失减各自单改的损失。",
    ]
    for t, lab in CARRIERS:
        v = [
            line(t, k + s, name + note)
            for k, name in (("B", "边缘"), ("C", "跨区等"), ("I", "同区"))
            for s, note in (("", "平均"), ("_first", "最先"), ("_last", "最后"))
        ]
        out += [
            "### " + lab,
            table(
                ["操作", *NAMES, "CER 损失"],
                v
                + [
                    line(t, "edge_interaction", "边缘 × 内部"),
                    line(t, "internal_interaction", "跨区 × 同区"),
                ],
            ),
        ]
    out += [
        "## 哪些方向在不同句子中复现",
        "下表的正、负、平按每句的损失方向计。双侧符号检验排除平局，在 30 项内作 Holm 校正。它检验方向出现的频度，不能与均值区间互换。显著性不代表听者有同样偏好，无显著差异也不等于等价。",
        table(
            ["载体", "模型", "比较", "正 / 负 / 平", "原 p", "校正 p"],
            (
                [
                    name,
                    model,
                    label,
                    f'{x["positive"]} / {x["negative"]} / {x["tied"]}',
                    f'{x["p"]:.4g}',
                    f'{x["holm"]:.4g}',
                ]
                for t, name in CARRIERS
                for m, model in zip(MODELS, NAMES, strict=True)
                for k, label in PRIMARY.items()
                for x in [tests[t + "." + m + "_ind." + k]]
            ),
        ),
    ]
    out += [
        "## 对照规模与错置量",
        "下表按全体帧对合计，只统计镜像后位置不同的帧。改变量份额是去均值的对数频谱幅度变化平方乘原帧预计功率，占同背景全部此类变化的比例。先划出段缘，才判断剩余区域是否跨字。份额不会自动等于身份贡献。",
        table(
            [
                "载体",
                "区域",
                "移位帧",
                "改变量占比",
                "其中跨字",
                "同字跨声韵",
                "同一声韵区",
                "涉及未标区",
            ],
            (
                [
                    title,
                    label,
                    int(n.sum()),
                    f"{100*a0.sum()/total:.2f}%",
                    *[f"{100*a0[j]/a0.sum():.2f}%" for j in (1, 2, 3, 0)],
                ]
                for t, title in CARRIERS
                for total in [np.sum(c[t]["budget"])]
                for j, label in enumerate(("边缘", "内部跨区等", "内部同区"))
                for a0, n in [(np.array(c[t]["budget"][j]), np.array(c[t]["moved"][j]))]
            ),
        ),
    ]
    out += [
        "## 同一改变量在成品中的差距",
        "控制量匹配对指令域内预计功率加权的对数谱形均方根。成品按 48 个等宽频带看 Hellinger 距离，局部电平按逐帧全频能量的 dB 差算加权均方根。每种距离都从各自的同文原序开始，再在两个干预间相减。正数表示内部版与原序的距离更大。声学距离没有人耳识别率含义。",
        table(
            ["载体", "分析窗", "匹配后两种干预的距离差", "频谱比例", "全频局部电平 dB"],
            (
                [
                    title,
                    str(ms) + " ms",
                    name,
                    interval(a[t + ".hellinger" + str(ms)][k], 4),
                    interval(a[t + ".level_db" + str(ms)][k], 4),
                ]
                for t, title in CARRIERS
                for ms in (40, 20)
                for k, name in (("IE", "内部 − 边缘"), ("IL", "内部 − 单韵母"))
            ),
        ),
        "[逐帧对构成](results/pairs.csv) · [逐句控制改变量](results/dose.csv) · [成品信号距离](results/waveform.csv) · [信号统计](results/waveform.json)",
    ]
    for t, lab in CARRIERS:
        out += [
            "## " + lab + "逐条件全表",
            table(
                ["处理", "独立中心", "提示中心", "跨句", "CER", "F0 Hz"],
                (
                    [
                        k + " " + TITLES[k],
                        triple(x, "ind"),
                        triple(x, "prompt"),
                        triple(x, "pairs"),
                        f'{x["cer"]["edits"]} · {x["cer"]["rate"]:.2f}%',
                        f'{x["f50"]["median"]:.1f}',
                    ]
                    for k in b.KINDS
                    for x in [g[t + "." + k]]
                ),
            ),
            "第二张表列出控制域每句的加权和不加权改变量均值、清浊边界处相邻帧的附加谱形差、40 ms 成品距离以及非零操作句数。前两项以逐频 dB 计。交界跳变是额外控制变化的一阶差，不能直接当成可听伪影。",
            table(
                [
                    "条件",
                    "加权 dB",
                    "不加权 dB",
                    "交界跳变 dB",
                    "成品频谱",
                    "局部电平 dB",
                    "非零 / 22",
                ],
                (
                    [
                        k + " " + TITLES[k],
                        *[f'{x[m]["mean"]:.4f}' for m in ("gain_db", "uniform_db", "joint_db")],
                        *[
                            f'{u["groups"][t+"."+m][k]["mean"]:.4f}'
                            for m in ("hellinger40", "level_db40")
                        ],
                        x["nonzero"],
                    ]
                    for k in b.KINDS
                    for x in [c[t]["actions"][k]]
                ),
            ),
        ]
    return ("\n\n".join(out) + "\n").encode()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("check", "write", "verify"))
    task = p.parse_args().task
    data = write_tables(st.read(b.DATA / "summary.json"), st.read(b.DATA / "waveform.json"))
    dest = b.DOC / "tables.md"
    if task == "write":
        st.store(dest, data)
    if task != "check":
        check(data == dest.read_bytes(), "Tables changed")
    print(len(data), "bytes")
