"""Generate the SV7 and SV8 numeric tables strictly from their saved summaries."""

from __future__ import annotations
import argparse

from . import report as base, study as st
from .detail import table, pretty, triple, delta
from . import notes

LABELS = {"welt": "内置 12 条", "native12": "通用 12 条", "one": "通用 F5 单条来源"}
MOD = base.MODELS
ARMS = ("r52", "read")
STEPS = {
    "clock": "时间重排",
    "pitch": "完整 F0",
    "power": "逐帧功率",
    "spectrum": "谱形",
    "mix": "周期与气流等",
    "total": "两路总差",
}
FLAGS = {
    "00000": "通用",
    "generic_match": "通用移到内置音区",
    "dedicated_match": "内置移到通用音区",
    "11111": "内置",
}


def value(d, key, field):
    return base.fmt(d[m][key][field] for m in MOD)


def enrollment():
    w = base.load("enrollment-summary")
    grp = w["groups"]
    ch = w["changes"]
    mix = w["individual"]
    out = [
        "# SV7　把同样的 12 条 Welt 录音交给通用入口",
        "[总报告](README.md) · [实验登记](enrollment-protocol.md) · [方法](enroll_check-protocol.md) · [新样本逐句表](results/enrollment-utterances.csv) · [组均值](results/enrollment-groups.csv) · [配对变化](results/enrollment-changes.csv) · [完整统计](results/enrollment-summary.json)",
        notes.INPUT,
        base.ORDER
        + " 内置是原有 Welt 入口，通用采用本地克隆接口。12 条条件共用完全相同的录音与顺序，通用单条用既有 F5 的提示来源。三者共享相同的 12 条独立真人留样。对输入一列使用建立各自声线的录音中心。单条和多条中心的绝对数值不可直接比较。",
        "## 相同文字和相同输入组",
        "三条路径都使用 162 句、每组 2,115 字。同一文本、种子和读法。之前已有 dev10 的两种通用建声处理共 40 条，全部按音频指纹、转写和独立留样相似度复现。首轮的 162 句内置原版直接复用。帧数与 F0 先按句统计再取中位数。",
        table(
            ["路径", "版本", "对独立录音", "对输入", "跨句", "F0 Hz", "秒", "CER"],
            (
                [
                    label,
                    base.LABELS[arm],
                    triple(g, "ind"),
                    triple(g, "input"),
                    triple(g, "pairs"),
                    pretty(g["f50"]["median"], 2),
                    pretty(g["seconds"]["median"], 3),
                    base.pct(g),
                ]
                for k, label in LABELS.items()
                for arm in ARMS
                for g in [grp[f"all.{k}.{arm}"]]
            ),
        ),
        "下表固定真人参考，按文字配对重抽 10,000 次，中央 95% 描述区间。差值均为前者减后者。最后一行是两种 12 条入口各自从 R5.2 到当前的变化相减，保留它们起点可能不同的影响。",
        table(
            ["比较", *base.M, "CER Δ 点"],
            [
                [lab, *base.ptable(c), delta(c["cer"], 2)]
                for k, lab in (
                    ("r52.welt-native12", "R5.2 内置 − 通用 12"),
                    ("read.welt-native12", "直出内置 − 通用 12"),
                    ("read.native12-one", "直出通用 12 − 通用单条"),
                    ("welt.read-r52", "内置直出 − R5.2"),
                    ("native12.read-r52", "通用 12 直出 − R5.2"),
                    ("one.read-r52", "通用单条直出 − R5.2"),
                )
                for c in [ch["all." + k]]
            ]
            + [
                [
                    "内置变化 − 通用 12 变化",
                    *[delta(w["net"]["all"][m], 4) for m in MOD],
                    delta(w["net"]["all"]["cer"], 2),
                ]
            ],
        ),
        "从第二行拆到逐句看，内置直出对独立留样更高的句数依次为 "
        + "、".join(str(ch["all.read.welt-native12"][m]["ind"]["positive"]) for m in MOD)
        + "，分母 162。两路在 R5.2 下字节级相同的有 "
        + str(ch["all.r52.welt-native12"]["identical"])
        + " 句。起点分数接近不能当作所有浮点输入相同。",
        table(
            [
                "范围",
                "内置 − 通用 12",
                "对独立录音 Δ",
                "两版同句互比",
                "时长比",
                "实测半音差",
                "字错 Δ 点",
            ],
            (
                [
                    unit,
                    base.LABELS[arm],
                    triple(c, "ind", "delta"),
                    triple(c, "aligned"),
                    pretty(c["length_ratio"]["median"]),
                    pretty(c["f0_st"]["median"], 2, True),
                    pretty(c["cer"]["delta"], 2, True),
                ]
                for scope, unit in (
                    ("all", "162 句"),
                    ("more", "去 dev10 后 152 句"),
                    ("focus", "表演研究 22 句"),
                )
                for arm in ARMS
                for c in [ch[f"{scope}.{arm}.welt-native12"]]
            ),
        ),
        "152 句列只排除了早前已知这组对比的 dev10。它们在其他评测中用过，不能称为新的保留集。时长比和音高均先在同一句上比较，再取中位数。更多控制分解见[参数互换](components.md)。",
        "## 一次只给同一人的一条录音",
        "对上面 12 条输入逐一建声，每次都读 dev10 和 fresh12 的全部 22 句，共 300 字。每条都保留，两种版本都测。另列同文本的两类 12 条合并路径和单条 F5 来源。每个版本内参考等权，范围反映选择输入的敏感性，不据此推荐某个输入。",
    ]
    ref = st.read(st.DOCS / "ref.json")
    duration = {
        q["uid"]: float(q["frames"] / q["sr"])
        for q in ref
        if q["sp"] == "welt" and q["arm"] == "prompt"
    }
    for arm in ARMS:
        out.extend(
            [
                "### " + base.LABELS[arm],
                table(
                    ["建声条件", "输入秒", "对独立录音", "对输入", "跨句", "F0 Hz", "CER"],
                    (
                        [
                            LABELS.get(k, k),
                            pretty(
                                duration[k] if k in duration else 4.936 if k == "one" else 32.485,
                                3,
                            ),
                            triple(g, "ind"),
                            triple(g, "input"),
                            triple(g, "pairs"),
                            pretty(g["f50"]["median"], 1),
                            base.pct(g),
                        ]
                        for k in (*LABELS, *sorted(duration))
                        for g in [grp[f"focus.{k}.{arm}"]]
                    ),
                ),
            ]
        )
    out.extend(
        [
            "### 参考变动的幅度",
            "每条输入先对其 22 句汇总。表内区间描述合并 12 条的通用版本减去 12 份单独建声的平均。固定独立留样。第一种区间只重抽文字。第二种还重抽 12 个分开的输入，合并组本身不重建。CER 为百分比，差为百分点。",
            table(
                [
                    "版本",
                    "量",
                    "单条均值",
                    "输入间标准差",
                    "范围",
                    "合并 − 单条均值",
                    "双重重抽区间",
                ],
                (
                    [
                        base.LABELS[arm],
                        title,
                        pretty(r["mean"], n),
                        pretty(r["sd"], n),
                        pretty(r["lowest"], n) + " 至 " + pretty(r["highest"], n),
                        delta(d, n),
                        "[" + ", ".join(pretty(x, n) for x in d["both"]) + "]",
                    ]
                    for arm in ARMS
                    for m, title in zip((*MOD, "cer"), (*base.M, "CER"))
                    for n in [2 if m == "cer" else 3]
                    for x in [mix[arm][m]]
                    for r, d in [(x["across"], x["native12"])]
                ),
            ),
            "### 换了参考以后，换句是否仍像同一个人",
            table(
                ["版本", "同一参考换文本", "换参考同文本", "参考与文本都换"],
                (
                    [
                        base.LABELS[arm],
                        value(mix[arm], "within_different", "mean"),
                        value(mix[arm], "between_same", "mean"),
                        value(mix[arm], "between_different", "mean"),
                    ]
                    for arm in ARMS
                ),
            ),
            "同参考换句先平均各自 231 个异句对再在 12 条参考间等权。换参考时遍历 66 个无序参考对，同文本各有 22 对，不同文本各有 462 对。分数是成品之间的相似度，不能当作真人身份正确率。输入片段的时长、内容和表演同样在变化。所有结论只覆盖这一个角色和这组材料。",
        ]
    )
    return out


def signed(x):
    return pretty(x, 3, True)


def components():
    w = base.load("components-summary")
    g = w["groups"]
    c = w["changes"]
    q = w["contributions"]
    out = [
        "# SV8　Welt 的身份变化和字错分别跟着哪一项走",
        "[总报告](README.md) · [实验登记](components-protocol.md) · [统计方案](part_check-protocol.md) · [逐句成品](results/components-utterances.csv) · [分解及区间](results/components-effects.csv) · [逐句分项](results/components-marginals.csv) · [完整统计](results/components-summary.json)",
        notes.MECHANISM,
        "这里比较同一组 12 条录音进入通用和内置两种流程后的 W79d 直出。22 个文本、每组 300 字，同一组种子。通用端来自 SV7，内置端来自 SV1。两端共 44 条按波形指纹、转写和身份结果复现。所有条件在评分前确定。未修改发布默认值或选片。",
        "## 只匹配整体音区",
        base.ORDER + " 本文的身份对照均为 12 条独立留样中心。",
        table(
            ["路径", "实测 F0 Hz", "对独立中心", "跨句", "CER"],
            (
                [
                    label,
                    pretty(r["f50"]["median"], 2),
                    triple(r, "ind"),
                    triple(r, "pairs"),
                    base.pct(r),
                ]
                for k, label in FLAGS.items()
                for r in [g[k]]
            ),
        ),
        table(
            ["比较", *base.M, "CER Δ 点"],
            (
                [
                    FLAGS[a] + " − " + FLAGS[b],
                    *base.ptable(c[a + "-" + b]),
                    delta(c[a + "-" + b]["cer"], 2),
                ]
                for a, b in (
                    ("11111", "00000"),
                    ("generic_match", "00000"),
                    ("dedicated_match", "11111"),
                    ("generic_match", "11111"),
                    ("dedicated_match", "00000"),
                )
            ),
        ),
        "通用移到内置的指令变化中位数为 −0.86 半音，反向为 +0.86。原版间实测绝对差的中位数 0.55 半音，移调后与目标分别差 0.21 和 0.20 半音，没有指令帧触发限幅。发声指令的中位数和检测器实际读出的中位数并不完全相同。保持原端时钟、清浊、相对调形和逐帧预计功率，重新生成语音。",
        "## 32 格完整互换",
        "每句对时间重排、完整基频、预计功率、谱形、周期与气流等五个因素各取通用或内置设置，共 32 个组合，另有两份移调。22 × 34 共 748 条。对每个因素在 120 种替换顺序中计算平均贡献。表中前五行之和在未取整时等于内置减通用。正身份分表示更加接近独立中心，正 CER 表示字错增加。",
        table(
            ["因素", *base.M, "CER Δ 点"],
            (
                [
                    label,
                    *[delta(q[m + "_ind"]["terms"][k]["average"], 4) for m in MOD],
                    delta(q["cer"]["terms"][k]["average"], 2),
                ]
                for k, label in STEPS.items()
            ),
        ),
        "后续处理会对时长变化做出响应，因此时间重排一项包含重新计算的影响。谱形组以周期与气流合成的全频幅度为主，还带着控制对象中的高通设置和生成色散所需的量。它不能等价为低频增益。[SV9](bands.md)进一步锁住这些载体参数。周期与气流一项还含声门形状、抖动、振幅扰动和倾斜。完整 F0 项同时改变音区与调形。预计功率约束无法让成品的所有瞬时能量都不变。",
        "### 换一项和最后才换一项的差别",
        table(
            [
                "因素",
                "先单换 · 对独立中心 Δ",
                "最后才换 · 对独立中心 Δ",
                "先单换 CER Δ",
                "最后才换 CER Δ",
                "平均跨句 Δ",
            ],
            (
                [
                    STEPS[k],
                    *[
                        " / ".join(signed(q[m + "_ind"]["terms"][k][op]["delta"]) for m in MOD)
                        for op in ("first", "last")
                    ],
                    *[
                        pretty(q["cer"]["terms"][k][op]["delta"], 2, True)
                        for op in ("first", "last")
                    ],
                    " / ".join(
                        signed(q[m + "_pairs"]["terms"][k]["average"]["delta"]) for m in MOD
                    ),
                ]
                for k in list(STEPS)[:-1]
            ),
        ),
        "若先单换和最后才换差别大，就要考虑其他操作是否在改变这项的作用。以下表格列出十个双因素混合差，计算两项一起换的效应减去各自单独换的效应，再等权平均另外三项的八种组合。正值表示两项同时改变的增量更正，不能直接解释成更自然。",
        table(
            ["两项操作", *base.M, "CER Δ 点"],
            (
                [
                    " × ".join(STEPS[t] for t in k.split("_")),
                    *[delta(q[m + "_ind"]["mixed"][k], 3) for m in MOD],
                    delta(q["cer"]["mixed"][k], 2),
                ]
                for k in q["cer"]["mixed"]
            ),
        ),
        "身份相似度和编辑数按整句配对重抽 10,000 次，独立留样固定，报告中央 95% 描述区间。跨句使用删除整句的 jackknife。混合差和端点同时报告，没有校正多重比较。样本有限，不能据此优化合成默认值，尤其不能把合成器里的控制分组直接视为人的生理器官。",
        "## 条件全表",
        "五位从左至右分别是时间、基频、功率、谱形、周期与气流。0 为通用，1 为内置。按编码列出，所有格子全部计入。另两项整体移调见首表。CSV 阅读时保留 cell 为文本类型，避免丢失前导零。",
        table(
            ["组合", "对独立中心", "对建声中心", "跨句", "CER"],
            (
                [
                    "`" + k + "`",
                    triple(g[k], "ind"),
                    triple(g[k], "prompt"),
                    triple(g[k], "pairs"),
                    base.pct(g[k]),
                ]
                for k in sorted(g)
                if k.isdigit()
            ),
        ),
        notes.NEXT,
    ]
    return out


def bands():
    w = base.load("bands-summary")
    g = w["groups"]
    c = w["changes"]
    q = w["terms"]
    labels = (("0", "通用"), ("1", "内置"))
    out = [
        "# SV9　低频、共振与随字变化的谱幅度",
        "[总报告](README.md) · [五因素互换](components.md) · [固定载体方案](bands-protocol.md) · [统计方法](band_check-protocol.md) · [逐句输出](results/bands-utterances.csv) · [各贡献及区间](results/bands-effects.csv) · [完整汇总](results/bands-summary.json)",
        notes.BANDS,
        base.ORDER
        + " 22 句、每组 300 个目标字，固定同一组独立留样。每种发声背景各 11 个条件，共 484 条。所有条件计入。",
        "## 哪些控制保持不变",
        "SV8 的谱形组用一方的整套控制作载体，还可能改变自适应高通和用于产生共振色散的控制。本组分别把通用与内置端固定下来。在各自的时钟上重算两组幅度。只给谐波和气流两路施加同一组随频率、时间变化的正实增益，再按逐帧功率归一。声门参数、周期与气流的相对分配、基频轨迹、高通和全部控制对象均保留。新幅度形成的最小相位、噪声处理、脉冲和真实响度仍可能改变。没有导入真人相位。",
        "同句两种口径比较。均按内置减通用计。仅改幅度的表为同一载体内的 111 减 000。原整组的比较从 SV8 固定其余四项的两对角落提取，和先前报告的 120 路顺序平均不同。",
        table(
            ["载体", "改变项", *base.M, "CER Δ 点"],
            (
                [label, who, *base.ptable(x), delta(x["cer"], 2)]
                for t, label in labels
                for step, who in (("sv8", "SV8 谱形及连带控制"), ("111-000", "仅幅度"))
                for x in [c[t + "." + step]]
            ),
        ),
        "## 哪些频段在起作用",
        "在同一功率基准上分解对数幅度差。低中频过渡为 300–450 Hz，中高频为 3,300–4,020 Hz，半余弦权重平滑交叠，相加为 1。各带均按所有六种替换顺序的边际变化平均。逐帧归一化会影响其他频带的实际能量，不能读成录音均衡器某个旋钮的增益。",
        table(
            ["载体", "频带", *base.M, "CER Δ 点"],
            (
                [
                    label,
                    who,
                    *[delta(q[t + "." + m + "_ind"][key], 4) for m in MOD],
                    delta(q[t + ".cer"][key], 2),
                ]
                for t, label in labels
                for key, who in (
                    ("low", "低频"),
                    ("mid", "中频"),
                    ("high", "高频"),
                    ("full", "全频总差"),
                )
            ),
        ),
        "## 只保留平均变化，还是保留发生时机",
        "D 为同一文字下两路对数幅度之差。L 为在本句有声和清音两类帧内分别取的逐频均值。只加 L、只加 D−L 和两种完整端点组成四格。时间对照则把每个清浊连续段的差值帧整体倒序，保留帧内各频带的联动以及每段差值集合，原声学轨迹不倒序。",
        table(
            ["载体", "比较", *base.M, "CER Δ 点"],
            (
                [
                    label,
                    who,
                    *[delta(q[t + "." + m + "_ind"][key], 4) for m in MOD],
                    delta(q[t + ".cer"][key], 2),
                ]
                for t, label in labels
                for key, who in (
                    ("static", "清浊均值贡献"),
                    ("variation", "时间变化贡献"),
                    ("joint", "均值与变化混合差"),
                    ("timing", "正确对齐 − 段内倒序"),
                )
            ),
        ),
        "均值和变化两项贡献之和等于完整变化。混合差是四格差。对齐对照是另一项检查，不加入总和。正身份表示目标更近，正 CER 表示编辑更多。按整句配对重抽 10,000 次，95% 描述区间只反映这批文字，未校正多重比较。",
        "## 逐条件结果",
        "三个数字从左到右对应低、中、高频，0 取通用幅度，1 取内置幅度。两套背景的其余操作不变。另列三个专门检查动态关系的条件。",
    ]
    for t, label in labels:
        out.extend(
            [
                "### " + label + "背景",
                table(
                    ["换入的幅度", "对独立中心", "跨句", "实测 F0 Hz", "CER"],
                    (
                        [
                            title,
                            triple(x, "ind"),
                            triple(x, "pairs"),
                            pretty(x["f50"]["median"], 1),
                            base.pct(x),
                        ]
                        for key, title in [
                            *[(f"{n:03b}", "`" + f"{n:03b}" + "`") for n in range(8)],
                            ("static", "只加清浊均值"),
                            ("variation", "只加变化"),
                            ("reverse", "附加差值段内倒序"),
                        ]
                        for x in [g[t + "." + key]]
                    ),
                ),
            ]
        )
    out.extend(
        [
            "## 能推到哪里",
            notes.LIMITS,
            "同句统计同时依赖该句两套已生成的控制，不能当作只用一条参考即可泛化的声线模型。整体幅度变化还带来真实物理响应，倒序会改变某些片段的边缘。这里没有对应朗读的真人真值，也没有听者对这些组合的偏好，不能据此决定产品的默认配置。",
        ]
    )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("check", "write", "verify"))
    p.add_argument("names", nargs="*", default=["enrollment", "components", "bands"])
    args = p.parse_args()
    for name in args.names:
        fn = {"enrollment": enrollment, "components": components, "bands": bands}[name]
        buf = base.body(fn())
        dest = st.DOCS / (name + ".md")
        if args.task == "write":
            st.store(dest, buf)
        if args.task != "check" and dest.read_bytes() != buf:
            raise ValueError("Changed report")
        print(name, len(buf))


if __name__ == "__main__":
    main()
