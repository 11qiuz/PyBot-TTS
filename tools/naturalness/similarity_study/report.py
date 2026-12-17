"""Derive the follow-up tables from immutable scores. No audio or model imports."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict

from . import study as st
from .detail import pretty, triple, table, delta, DISPLAY

B = st.DOCS / "results"
NAMES = dict(st.NAMES, zhuang="庄方宜")
MODELS = ("ecapa", "campp", "wavlm")
M = ["ECAPA", "CAM++", "WavLM"]
LABELS = {"r52": "R5.2", "moving": "moving", "read": "当前直出", "stage": "无标签表演入口"}
ORDER = "三联数据按 **ECAPA / CAM++ / WavLM-large** 排列。身份和跨句均为余弦，数值越大表示在相应模型中越相似。CER 是 Whisper 的规范化字错率，越小越好。"
SOURCES = """藿藿取自[星穹铁道 BWIKI 中文语音](https://wiki.biligame.com/sr/%E8%97%BF%E8%97%BF/%E8%AF%AD%E9%9F%B3)，排除含尾巴分角色对白的 7 条和建声台词「道别」。本地「庄方怡」对应[终末地 BWIKI 的庄方宜](https://wiki.biligame.com/zmd/%E5%BA%84%E6%96%B9%E5%AE%9C)，排除「帝江号闲聊 1」，其余按[Endfield Talos Wiki 中文音轨](https://endfield.wiki.gg/wiki/Zhuang_Fangyi/Dialogue)核对原页位置和双语条目。两人各保留 12 条。"""


def load(key):
    return st.read(B / (key + ".json"))


def pct(g):
    c = g["cer"]
    return f'{c["edits"]}/{c["n"]} · {c["rate"]:.2f}%'


def fmt(seq):
    return " / ".join(pretty(x) for x in seq)


def wins(g):
    return " / ".join(str(round(g[m]["ind_first"]["mean"] * g["count"])) for m in MODELS)


def ptable(after, before=None):
    if before is None:
        return [delta(after[m]["ind"], 4) for m in MODELS]
    return [pretty(after[m]["ind"]["mean"] - before[m]["ind"]["mean"], 4, True) for m in MODELS]


def independent():
    w = load("holdout-main")
    old = load("main-summary")
    g = w["groups"]
    a = old["groups"]
    hr = w["real"]
    docs = [
        "# 谁更像本人，谁更能保持同一声线",
        "[总报告](README.md) · [首轮及提示对照](main.md) · [独立留样逐句分](results/holdout-main.csv) · [配对结果](results/holdout-main-changes.csv) · [统计全表](results/holdout-main.json)",
        "## 162 句，三人各有 12 条独立真人录音",
        "Welt 的进步在换录音后仍成立。两条女声对本人提示和对独立录音都没有出现一致的提升。两人换句时的声纹相对稳定，而且容易彼此区分。这两件事单独看都不足以证明更像本人。",
        ORDER
        + " 每个角色、每个版本使用相同的 162 句。余弦先按句计算再等权平均，CER 的分母是 2,115 个目标字。每个条件使用全部 13,041 个跨句对，排除自比。",
        table(
            [
                "声线",
                "路径",
                "对建声提示中心",
                "对独立录音中心",
                "对 12 条留样逐条取平均",
                "跨句",
                "CER",
            ],
            (
                [
                    NAMES[s],
                    label,
                    triple(q, "prompt"),
                    triple(q, "ind"),
                    triple(q, "individual"),
                    triple(a[k], "pairs"),
                    pct(a[k]),
                ]
                for s in st.SP
                for arm, label in LABELS.items()
                for k in [s + ".full." + arm]
                for q in [g[k]]
            ),
        ),
        "中心由各条单位向量等权平均后再归一化。Welt 的提示组为内置 12 条，两条女声各自只用 1 条。独立组各有 12 条。中心余弦与逐条余弦数值相差取决于组内一致性，不要拿单条提示的绝对值去横比多条中心。",
        "## 换文字与换留样会不会翻转结论",
        "下表均为当前直出减 R5.2。固定参考时只重抽 162 个文本。双重抽样时还独立重抽同一人的 12 条真人留样，每次重新归一化中心。均配对、有放回，各 10,000 次，给出中央 95% 描述区间。单条改善数是 12 条分别作为唯一评分参考时，162 句平均差为正的条数。分半按登记顺序固定拆成两组各 6 条。",
        table(
            ["声线", "模型", "只换文字", "文字和留样同时重抽", "单条改善", "前半 / 后半 Δ"],
            (
                [
                    NAMES[s],
                    title,
                    delta(w["changes"][s + ".full.read-r52"][m]["ind"], 4),
                    delta(d, 4),
                    str(d["improved_anchors"]) + "/12",
                    fmt([d["first"], d["last"]]),
                ]
                for s in st.SP
                for m, title in zip(MODELS, M)
                for d in [w["both"][s][m]]
            ),
        ),
        "两条女声的 CAM++ 小幅上升，但同时计入真人样本波动后区间都含零。WavLM 和 ECAPA 的下降在前后两半留样上都复现。三种模型对内置 Welt 的差都为正。仅三位角色、共享录音制作条件，各检验未校正多重比较。区间不能外推到配音演员总体。",
        "## 角色排第一和接近目标的距离",
        "每句与三人的独立中心相比较。目标余弦严格大于另两人的最大值才计一例。间距是目标分减最近异人分。表中每个计数的分母均为 162。",
        table(
            ["声线", "路径", "排第一的句数", "平均间距", "间距第 5 百分位", "对本人第 5 百分位"],
            (
                [
                    NAMES[s],
                    LABELS[arm],
                    wins(q),
                    triple(q, "ind_margin"),
                    triple(q, "ind_margin", "p05"),
                    triple(q, "ind", "p05"),
                ]
                for s in st.SP
                for arm in ("r52", "read", "stage")
                for q in [g[s + ".full." + arm]]
            ),
        ),
        "只有三位候选，Welt 还是唯一低男声。高命中不能说明听感等于本人。包含 Sparkle 等六人的另一组对照使用建声材料，参考数量会改变结果，详见[首轮平衡检查](main.md)。",
        "## 真人录音之间的比较",
        table(
            [
                "声线",
                "每条建声对独立中心",
                "建声与独立逐条交叉",
                "留样内异句对",
                "留一条对其余 11 条",
                "分半中心相互比较",
            ],
            (
                [
                    NAMES[s],
                    triple(hr[s], "prompt_to_ind"),
                    triple(hr[s], "real_pairs"),
                    triple(hr[s], "within"),
                    triple(hr[s], "loo"),
                    fmt(hr[s][m]["half_cos"] for m in MODELS),
                ]
                for s in st.SP
            ),
        ),
        table(
            ["两位不同角色", "独立中心互比", "前者每条对后者中心", "后者每条对前者中心"],
            (
                [
                    NAMES[s] + "、" + NAMES[t],
                    fmt(hr[s][m]["other_ind"][t] for m in MODELS),
                    fmt(hr[s][m]["other_single"][t]["mean"] for m in MODELS),
                    fmt(hr[t][m]["other_single"][s]["mean"] for m in MODELS),
                ]
                for j, s in enumerate(st.SP)
                for t in st.SP[j + 1 :]
            ),
        ),
        "真人同人异句并非固定上限。尤其庄方宜留样更长，同一游戏的角色录音可能共享录音处理。真实演绎变化、音量与长度分布未配平，不能据此宣称合成超过真人。",
        "## 逐一检查换表演和换音区的代价",
        "表演对照用同一套带表演能力的无标签入口，±2 半音和换种子用直出对照。每组 22 句、300 字。Δ 为该条件减相应对照。实际升降取逐句 F0 中位数比的半音变化再取中位数。最后两列分辨同句变了多少和换句后是否稳定。",
    ]
    for s in st.SP:
        rows = []
        for arm, label in DISPLAY.items():
            scope, ref = (
                ("fixed", "read") if arm in ("up", "down", "seedA", "seedB") else ("act", "stage")
            )
            k = s + "." + scope + "." + arm
            c = w["changes"][k + "-" + ref]
            rows.append(
                [
                    label,
                    triple(c, "ind", "delta"),
                    wins(g[k]),
                    pretty(c["f0_st"]["median"], 2, True),
                    pretty(c["cer"]["delta"], 2, True),
                    triple(c, "aligned"),
                    triple(a[k], "pairs"),
                ]
            )
        docs.extend(
            [
                "### " + NAMES[s],
                table(
                    [
                        "条件",
                        "对独立中心 Δ",
                        "第一 / 22",
                        "实测半音",
                        "CER Δ 点",
                        "同句两版",
                        "条件内跨句",
                    ],
                    rows,
                ),
            ]
        )
    docs.extend(
        [
            "有些表演比直出更突出，但声纹更远。模型也可能对同一变化持相反方向。强表演与音区是否可以分离，见[同句双向移调](crossing.md)。换种子是敏感性检查，未尝试挑出某个种子。",
            "## 独立性与资料来源",
            SOURCES,
            "Welt 建声合计 32.485 秒，独立 78.638 秒。这组真人在过去的验证中用过。另有 24 条历史建模片段不进入此处的独立组。藿藿建声 7.800 秒，新增 164.868 秒。庄方宜建声 6.612 秒，新增 271.688 秒。女声留样在合成结束后获取，只用于验证，未切片充数。",
            "逐一核对音频与文字指纹，并在不少于 750 毫秒且有能量的重叠区间内检查不同延时的绝对相关。Welt 留样与提示、单条 F5 源及历史建模录音共 444 对，最大值小于 0.50。两条女声共 156 对，提示与留样最大 0.288，留样内部最大 0.372，均未达到预定的 0.90 复查线。可发现简单的复制、增益变化和裁剪，不能排除所有音频编辑或共享声学背景。",
            "用相同识别器核对新增录音与台词。藿藿 63/520、庄方宜 37/817 个编辑，含专名和语气词等差异。文字、长度和表演与合成集不同，不能直接拿这两项对比合成 CER。未根据转写好坏删录音。录音和全文只放在本机缓存。",
            "[来源和去重规则](holdout-protocol.md) · [留样元数据](holdout.json) · [Welt 对齐检查](results/independence.json) · [首轮试听回访重评](results/holdout-contexts.csv) · [新增评分登记](wiki_check-protocol.md)",
        ]
    )
    return docs


def bank():
    w = load("bank-summary")
    g = w["groups"]
    ph = load("bank-phonetics")["groups"]
    arms = {
        "welt.r52": "内置 R5.2",
        "welt.read": "内置直出",
        "one.r52": "通用单条 R5.2",
        "one.read": "通用单条直出",
        "welt.f5": "F5 存档",
    }

    def groups(sub):
        for k, v in arms.items():
            t = k.replace(".", "." + sub + ".")
            yield v, g[t], ph[t]

    contrasts = {
        "welt.all.read-r52": "内置直出 − R5.2",
        "one.all.read-r52": "通用直出 − R5.2",
        "welt.all.read-f5": "内置直出 − F5",
        "one.all.read-f5": "通用直出 − F5",
    }
    return [
        "# 499 句 Welt 同文对照",
        "[总报告](README.md) · [162 句主评测](independent.md) · [逐句文字与识别](results/bank-utterances.csv) · [全部统计](results/bank-summary.json) · [差值与区间](results/bank-changes.csv)",
        "**内置版接近了目标，但单条通用克隆没有复现这项进步。** 内置直出比 R5.2 更像独立录音，仍落后于相同文本的 F5。跨句的 WavLM 相似度略高于 F5，同时多出 811 个转写编辑。音色稳定不代表说得像、读得准或更自然。",
        "## 把相同文字和相同建声条件分开",
        ORDER
        + " 499 句合计 8,460 字，每个条件 124,251 个异句对。对应原库中的 F5TTS_v1_Base、Welt、bank500，沿用其归档音频。",
        table(
            ["路径", "对独立 12 条中心", "对 F5 单条提示源", "跨句", "跨句第 5 百分位", "CER"],
            (
                [
                    v,
                    triple(x, "ind"),
                    triple(x, "f5ref"),
                    triple(x, "pairs"),
                    triple(x, "pairs", "p05"),
                    pct(x),
                ]
                for v, x, _ in groups("all")
            ),
        ),
        "通用单条与 F5 共用同一段 4.936 秒录音来源，F5 导出与预处理、种子、控制和训练背景可能不同。内置用 12 条共 32.485 秒及项目的 Welt 专用处理。所有条件的独立评分均用同一组 12 条建声外真人。这里的提示列固定对同一条 F5 来源打分，内置版并未以它建声。",
        "## 相同文本配对的差值",
        "身份相似度相对独立留样，CER 单位为百分点。固定这组真人，按文本配对有放回重抽 10,000 次，报告中央 95% 描述区间。",
        table(
            ["路径差", *M, "CER Δ"],
            (
                [label, *ptable(c), delta(c["cer"], 2)]
                for k, label in contrasts.items()
                for c in [w["changes"][k]]
            ),
        ),
        "## 与早期开发语料的关系",
        "有效交集里 474 条与 BZ 训练索引编号相同，25 条编号不重合。编号重合与文字完全重合是两回事。合成只输入文字、建声和参数，不调用同编号的真人语音。未重合的 25 条也无法保证其他阶段从未见过。两组与主集 162 句无整句重合，不能并作外部未见评测。",
        table(
            ["编号", "句数", "路径", "对独立留样", "跨句", "CER"],
            (
                [tag, x["count"], v, triple(x, "ind"), triple(x, "pairs"), pct(x)]
                for sub, tag in (("train", "重合"), ("outside", "不重合"))
                for v, x, _ in groups(sub)
            ),
        ),
        "## 对同音替字有多敏感",
        table(
            [
                "路径",
                "字面编辑",
                "单音字同调通融",
                "任一读法同调通融",
                "再忽略声调",
                "逐字完全一致句数",
            ],
            (
                [
                    v,
                    p["literal"],
                    p["single"],
                    p["possible"],
                    p["without_tone"],
                    p["literal_exact"],
                ]
                for v, _, p in groups("all")
            ),
        ),
        "即使容许多音字任意匹配且不计声调，内置直出仍比 R5.2 多 160 个编辑。若差异全由同音替字造成，这个差距应消失。该检查只涉及文字转写，无法反推具体发音错误。[算法和局限](phonetics-note.md) · [逐句放宽检查](results/bank-phonetics.csv)",
        "## 缺项与保留边界",
        "原有 500 条 F5 全部保留，单独算为 "
        + pct(g["welt.all_unpaired.f5"])
        + "。其中 bznsyp_001320 含「哎唷」，旧拼音前端处理 yo 时触发 KeyError('o')。两种建声共四个本地版本位置不可用，未替换文本、拼音或音频。其余 499 句按五种路径的完整交集计算。原库 55 条有标点规范化，汉字数字保持。没有另外调用 F5 合成，也没有给女声或其他文本填补 F5。",
        "已有 F5 的短句 dev10 另见[主集配对](main.md)。不要合并两个不同用途的语料。[补充库登记](bank-protocol.md) · [失败处理](resume-protocol.md) · [全部输入](bank-input.json) · [完成与失败索引](bank-complete.json)",
    ]


def crossing():
    w = load("holdout-crossing")
    raw = defaultdict(list)
    with (B / "holdout-crossing.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            raw[r["sp"], r["arm"]].append(r)
    out = [
        "# 换了音区，表演还像本人吗",
        "[总报告](README.md) · [预先登记的移调方法](crossing-protocol.md) · [独立留样统计](results/holdout-crossing.json) · [逐句对照](results/holdout-crossing.csv) · [先前提示口径](results/crossing-summary.json)",
        "**整体移调解释了一部分身份漂移，不能单独消除问题。** 把强示警降回平读音区，三人的 CAM++ 都回升，但仍明显低于同音区平读。Welt 的 WavLM 几乎不动，ECAPA 反而下降。三者衡量的特征不同，无法由其中一项代替听感。",
        "## 把同一段表演移到另一音区",
        "三人各 22 句，用大喊、示警加大喊两套脚本。N 为无标签表演入口，A 为原表演。N↑ 只将 N 的有声指令中位音高移到 A，A↓ 反向。每一对移调前后保持半音域相对调形、预期逐帧功率、清浊、字界和采样点数。N 和 A 本身允许节奏、气流、强度、音域和相对调形一起变化。",
        "198 条原版全部按原音频指纹重现，264 条移调全部计入，合计 462 条。没有帧触发边界限制。12 组移调的实测中位音高与目标原版之间，逐句绝对半音差的组内中位数最大 0.189。指令对齐并不保证检测基频与真实响度完全一致。",
        ORDER
        + " 每项先对本人 12 条独立留样中心算相似度，再以三人的中心做三选一。严格排第一才计入，分母为 22。F0 取各句实测中位数的中位数。两种脚本共用 N，不重复计入总体。",
    ]
    tasks = (("urgent", "示警加大喊"), ("call", "大喊"))
    for job, title in tasks:
        lines = []
        for s in st.SP:
            for a, lab in (
                ("stage", "N"),
                (job + "_raised", "N↑"),
                (job + "_lowered", "A↓"),
                (job, "A"),
            ):
                q = w["groups"][s + ".focus." + a]
                t = raw[s, a]
                if q["count"] != len(t) or len(t) != 22:
                    raise ValueError("Missing comparison")
                hit = " / ".join(str(sum(int(r[m + "_ind_first"]) for r in t)) for m in MODELS)
                lines.append(
                    [
                        NAMES[s],
                        lab,
                        pretty(q["f50"]["median"], 1),
                        triple(q, "ind"),
                        hit,
                        triple(q, "pairs"),
                        pct(q),
                    ]
                )
        out.extend(
            [
                "## " + title,
                table(["声线", "条件", "F0 Hz", "对本人", "排第一句数", "跨句", "CER"], lines),
            ]
        )
    out.extend(
        [
            "## 降回原音区以后",
            "- Welt 示警的 CAM++ 从 0.446 回到 0.512，平读 0.665。ECAPA 从 0.593 降到 0.552，WavLM 均约 0.553，转写从 32 增到 48 个编辑。整体音区无法单独解释这里的身份偏离。",
            "- 藿藿示警的 WavLM 从 0.485 回到 0.565，接近平读 0.577。单独把平读升高也降到 0.478，提示这项评分对她的音区尤其敏感。ECAPA、CAM++ 仍与平读相差较大。",
            "- 庄方宜示警的 CAM++ 三选一从 9/22 回到 22/22，原来的 13 次偏向均为藿藿。但同模型对本人从 0.340 只回到 0.402，低于平读 0.561。只把平读升高仍有 21/22，说明升调这一项不能重现全部差异。",
            "## 分离音区与其余表演操作",
            "同音区残差为 A↓−N。交互为 (A−A↓)−(N↑−N)，即同一音区变化在两种表演下的影响相差多少。每个区间按同一句的四个版本共同重抽 10,000 次，固定独立真人中心。多项探索性比较，未经多重校正。",
            table(
                ["脚本", "声线", "量", *M],
                (
                    [title, NAMES[s], label, *[delta(c[m]["ind"], 3) for m in MODELS]]
                    for job, title in tasks
                    for s in st.SP
                    for label, c in (
                        (
                            "同音区残差",
                            w["changes"][s + "." + job + "." + job + "_lowered-stage"],
                        ),
                        ("交互", w["interactions"][s + "." + job]),
                    )
                ),
            ),
            "这些结果不意味着应该把示警自动降调。下一项可证伪的对照是固定字界、相对调形和每帧功率，分别切换气流占比和频谱形状，再单独放开时长。如果在双向切换后偏离没有随气流或谱形移动，就应把重点转到时序、调形或其他解释。不同人声的声纹提取器也可能对真实强表演敏感，当前没有真人同文表演对照。",
            "人耳评价先记是否仍像角色、字音与失真，再给场景判断读法是否合适。已有 110 的内敛和外放区别，以及 115 的身份偏离仍保留。新一批 141–146 考察换表演，未让听者按八个近义标签猜答案。这批试听不含上表新移调版本。",
            "[原始双向差值](results/holdout-crossing-changes.csv) · [移调数据登记](crossing.json) · [首轮提示统计导出说明](cross-export.md)",
        ]
    )
    return out


def body(parts):
    return ("\n\n".join(parts) + "\n").encode("utf8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("check", "write", "verify"))
    task = p.parse_args().task
    for name, fn in (("independent", independent), ("bank", bank), ("crossing", crossing)):
        b = body(fn())
        dest = st.DOCS / (name + ".md")
        if task == "write":
            st.store(dest, b)
        if task != "check" and dest.read_bytes() != b:
            raise ValueError("Report mismatch " + name)
        print(name, len(b))


if __name__ == "__main__":
    main()
