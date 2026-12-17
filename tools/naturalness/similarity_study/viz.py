"""Local model switcher and unguided audio index. No script, keys, or external requests."""

from __future__ import annotations
import argparse
from html import escape as esc
from html.parser import HTMLParser
from . import study as st, report as base
from .detail import pretty


CSS = """
:root{--paper:#f5f5ef;--ink:#122f35;--muted:#466268;--line:#cedbd6;--sea:#006b61;--rust:#a83e18;--soft:#e9f3ef;--violet:#594591}
*{box-sizing:border-box}
html{color:var(--ink);background:var(--paper);font:16px/1.72 'Segoe UI','Microsoft Yahei UI','PingFang SC',sans-serif}
body{max-width:1120px;padding:3.4rem 5% 5rem;margin:auto}
header{border-top:5px solid var(--ink);padding:1rem 0 1.6rem}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(1.8rem,4.5vw,3.1rem);letter-spacing:-.04em;line-height:1.32;margin:.42rem 0 .8rem}
h2{font-size:1.48rem;letter-spacing:-.02em;margin-bottom:.4rem}
h3{font-size:1.06rem}
small,.muted,figcaption,header p,footer{color:var(--muted)}
.kicker{letter-spacing:.13em;font-weight:700;font-size:.8rem}
a{color:var(--sea);text-underline-offset:4px}
nav{display:flex;flex-wrap:wrap;gap:.45rem 1.3rem;margin:1rem 0 0}
section{padding:1.45rem 1.7rem;background:#fff;border:1px solid var(--line);border-radius:12px;margin:1.4rem 0}
section>p{margin:.2rem 0 1rem}
figcaption{font-size:.86rem;margin-top:.6rem}
details{border-top:1px solid var(--line);padding:.85rem 0}
summary,label{cursor:pointer;font-weight:650}
table{font-variant-numeric:tabular-nums;border-collapse:collapse;margin:1.2rem 0;width:100%;font-size:.93rem;white-space:nowrap}
th{font-weight:650;text-align:right;background:#edf3f0}
td,th{padding:.48rem .65rem;border-bottom:1px solid #e1ebe6;text-align:right}
th:first-child,td:first-child{text-align:left}
.scroll{overflow:auto}
.figure{margin-top:.7rem}
.trio{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1.65rem;margin:1rem 0 .8rem}
.trio h3{border-bottom:2px solid var(--ink);padding-bottom:.5rem;margin-bottom:.8rem}
.meter{background:#e5ece9;height:10px;border-radius:2px;position:relative;overflow:hidden}
.meter i{display:block;position:absolute;top:0;height:100%}
.meter.signed:after{content:'';position:absolute;inset:0 auto 0 50%;width:1px;background:#234954}
.legend{display:flex;justify-content:space-between;gap:.4rem;font-size:.92rem;align-items:baseline}
b{font-variant-numeric:tabular-nums}
.bar{margin:.74rem 0}
.pill{display:inline-block;border-radius:999px;border:1px solid var(--line);padding:.35rem 1.1rem;background:#fff;min-width:6.7rem;text-align:center;margin:.1rem .3rem .2rem 0}
input[type=radio]{position:absolute;width:1px;height:1px;opacity:0}
input:checked+.pill{background:var(--ink);color:#fff;border-color:var(--ink)}
input:focus-visible+.pill,a:focus-visible,summary:focus-visible{outline:3px solid #cc7000;outline-offset:3px}
.switch{border:0;margin:0;padding:0;min-width:0}
legend{padding:.5rem 0;font-size:.9rem}
.sheet{display:none}
#ecapa:checked~.ecapa,#campp:checked~.campp,#wavlm:checked~.wavlm{display:block}
.big{font-size:1.28rem;line-height:1.3;margin:.12rem 0 .55rem;display:block}
.ci{font-size:.85rem;font-variant-numeric:tabular-nums}
.callout{margin:.9rem 0 0;padding:.85rem 1rem;border-left:4px solid var(--sea);background:var(--soft)}
.bank{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1.8rem}
.media{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.8rem 1.25rem;margin:1rem 0}
.audio{border:1px solid var(--line);padding:.65rem .75rem;border-radius:10px}
audio{width:100%;height:38px;margin-top:.25rem}
nav,footer,figcaption,.kicker,legend,.ci{line-height:1.5}
footer{font-size:.87rem;margin-top:2rem}
@media(max-width:760px){body{padding:1.5rem 4% 3rem}section{padding:1.25rem 1rem}.trio,.media,.bank{grid-template-columns:1fr;gap:.9rem}.pill{min-width:0;font-size:.9rem;padding:.35rem .78rem;margin-right:.18rem}h2{font-size:1.23rem}}
@media print{body{max-width:none;padding:0;font-size:10pt}.sheet{display:block!important;break-before:page}section{break-inside:avoid}.pill,legend,.media,#listen{display:none}*{print-color-adjust:exact}}
"""
MODELS = {"wavlm": "WavLM-large", "ecapa": "ECAPA", "campp": "CAM++"}
NAMES = base.NAMES
HOME = "../../PyBot-TTS/docs/similarity_study/"


def table(headers, rows):
    def tr(line, tag):
        if len(line) != len(headers):
            raise ValueError("Unequal widths")
        return "<tr>" + "".join(f"<{tag}>{esc(str(x))}</{tag}>" for x in line) + "</tr>"

    return (
        '<div class="scroll"><table><thead>'
        + tr(headers, "th")
        + "</thead><tbody>"
        + "".join(tr(row, "td") for row in rows)
        + "</tbody></table></div>"
    )


def bar(label, x, *, limit=None, hue="sea"):
    if limit is None:
        a, b = 0, x
    else:
        a, b = sorted([0.5, 0.5 + 0.5 * x / limit])
        hue = "rust" if x < 0 else "sea"
    if not 0 <= a <= b <= 1.00001:
        raise ValueError("Plot range")
    value = pretty(x, 3, limit is not None)
    css = " signed" if limit is not None else ""
    return f'<div class="bar"><div class="legend"><span>{esc(label)}</span><b>{value}</b></div><div class="meter{css}" aria-hidden="true"><i style="left:{100*a:.3f}%;width:{100*(b-a):.3f}%;background:var(--{hue})"></i></div></div>'


def panel(title, lead, b, foot=""):
    return (
        f"<section><h2>{esc(title)}</h2><p>{esc(lead)}</p>{b}"
        + (f'<p class="callout">{esc(foot)}</p>' if foot else "")
        + "</section>"
    )


def main_panel(m, w, main):
    g = w["groups"]
    out = []
    r = []
    for s in st.SP:
        old = g[s + ".full.r52"][m]["ind"]["mean"]
        new = g[s + ".full.read"][m]["ind"]["mean"]
        d = w["both"][s][m]
        lo, hi = d["interval"]
        out.append(
            f'<div><h3>{NAMES[s]}</h3><b class="big">Δ {pretty(new-old,3,True)}</b><p class="ci">95% 区间 [{pretty(lo)}, {pretty(hi)}]</p>'
            + bar("R5.2", old, hue="muted")
            + bar("当前直出", new)
            + "</div>"
        )
        for arm in ("r52", "read"):
            key = s + ".full." + arm
            x = g[key][m]
            q = main["groups"][key]
            r.append(
                [
                    NAMES[s] + " · " + base.LABELS[arm],
                    pretty(x["ind"]["mean"]),
                    pretty(x["prompt"]["mean"]),
                    pretty(q[m]["pairs"]["mean"]),
                    pretty(q[m]["pairs"]["p05"]),
                    f'{round(162*x["ind_first"]["mean"])}/162',
                    f'{q["cer"]["rate"]:.2f}%',
                ]
            )
    return panel(
        "换了台词后，还像本人吗",
        "每人 162 句。柱长显示对本人 12 条独立录音中心的平均余弦，范围 0 至 1。Δ 为当前直出减 R5.2，区间同时重抽文本和真人留样。",
        '<div class="trio">'
        + "".join(out)
        + "</div>"
        + table(["声线与版本", "对留样", "对提示", "跨句", "跨句低 5%", "三人中第一", "CER"], r),
        "每个版本 2,115 个目标字，13,041 个异句对。能在三人中找对角色、换句稳定、听起来像本人是三种不同判断。",
    )


def f5_panel(m, bank):
    paths = (
        ("welt.all.r52", "内置 R5.2"),
        ("welt.all.read", "内置直出"),
        ("one.all.r52", "单条 R5.2"),
        ("one.all.read", "单条直出"),
        ("welt.all.f5", "F5 存档"),
    )
    g = bank["groups"]
    roles = []
    for name, label in (("ind", "接近本人"), ("pairs", "换句稳定")):
        roles.append(
            "<div><h3>"
            + label
            + "</h3>"
            + "".join(
                bar(
                    k,
                    g[key][m][name]["mean"],
                    hue="violet" if "f5" in key else "sea" if "read" in key else "muted",
                )
                for key, k in paths
            )
            + "</div>"
        )
    return panel(
        "Welt 与 F5 的同文对照",
        "499 条共同完成的开发短句，8,460 字。474 条编号与早期训练库重合。两列都用 0 至 1 的同一比例。",
        '<div class="bank">'
        + "".join(roles)
        + "</div>"
        + table(
            ["路径", "对 F5 提示源", "对独立中心", "跨句", "CER"],
            (
                [
                    label,
                    *[pretty(g[key][m][j]["mean"]) for j in ("f5ref", "ind", "pairs")],
                    base.pct(g[key]),
                ]
                for key, label in paths
            ),
        ),
        "通用单条与 F5 共用同一个 4.936 秒提示来源。内置使用 12 条和专用处理。1 句因旧前端报错未能配对。两条女声缺同文 F5。",
    )


def emotion(m, active):
    g = active["groups"]
    lines = []
    for s in st.SP:
        for arm, label in (
            ("stage", "平读"),
            ("urgent_raised", "平读升到示警"),
            ("urgent", "示警"),
            ("urgent_lowered", "示警降回平读"),
        ):
            x = g[s + ".focus." + arm]
            lines.append(
                [
                    NAMES[s] + " · " + label,
                    pretty(x["f50"]["median"], 1),
                    pretty(x[m]["ind"]["mean"]),
                    pretty(x[m]["pairs"]["mean"]),
                    base.pct(x),
                ]
            )
    return panel(
        "强表演偏离原声，降回来就够了吗",
        "每人 22 句。只在同一表演内部锁时长和字界，按指令中位基频移调。表中为成品实测基频。",
        table(["声线与条件", "Hz", "对留样", "跨句", "CER"], lines),
        "模型可能对同一表演给出相反的方向。人耳仍需分别判断身份、语气、气流与字音。",
    )


def extras(m, en, comp, bands):
    g = en["groups"]
    rows = []
    for s, label in (
        ("welt", "内置 12 条"),
        ("native12", "通用 12 条"),
        ("one", "通用 F5 单条来源"),
    ):
        for arm in ("r52", "read"):
            q = g["all." + s + "." + arm]
            rows.append(
                [
                    label + " · " + base.LABELS[arm],
                    pretty(q[m]["ind"]["mean"]),
                    pretty(q[m]["pairs"]["mean"]),
                    pretty(q["f50"]["median"], 1),
                    base.pct(q),
                ]
            )
    sample = en["individual"]["read"][m]["across"]
    blk = panel(
        "Welt 用相同 12 条参考时的差别",
        "162 句的两个 12 条条件使用相同音频和顺序。通用入口保留自己的时钟，内置还使用角色专用处理。",
        table(["建声与版本", "对留样", "跨句", "Hz", "CER"], rows),
        f'另取其中 22 句。12 条输入分别单独建声后，当前直出对独立中心的平均余弦从 {sample["lowest"]:.3f} 到 {sample["highest"]:.3f}，每一条都计入。',
    )
    q = comp["contributions"][m + "_ind"]["terms"]
    cols = [
        ("时间重排", "clock"),
        ("完整音高", "pitch"),
        ("预计功率", "power"),
        ("谱形与附带控制", "spectrum"),
        ("周期与气流等", "mix"),
    ]
    v = comp["contributions"]["cer"]["terms"]
    full = panel(
        "相同参考下的五项互换",
        "22 句，每句 32 个组合外加两种整体移调。对全部替换顺序取平均。正值表示更接近目标，负值表示更远。各项是内置相对通用的变化。",
        '<div class="figure">'
        + "".join(bar(label, q[k]["average"]["delta"], limit=0.16) for label, k in cols)
        + "</div><figcaption>中线为零，两端为 ±0.16。下表括号为按文字重抽的 95% 描述区间。</figcaption>"
        + table(
            ["项目", "身份平均贡献", "只先换这项", "最后才换", "CER 变化百分点"],
            (
                [
                    lab,
                    base.delta(q[k]["average"], 3),
                    pretty(q[k]["first"]["delta"], 3, True),
                    pretty(q[k]["last"]["delta"], 3, True),
                    base.delta(v[k]["average"], 2),
                ]
                for lab, k in cols
            ),
        ),
        "谱形组可能连带改变高通和用于生成色散的控制。下面固定载体，另看只交换幅度的情况。",
    )
    r = bands["terms"]
    frame = panel(
        "三频带与局部变化",
        "同一 22 句，在两套发声状态内各自只改变频谱幅度。从通用幅度走到内置幅度。每个表格单元均为对独立中心的余弦差。",
        table(
            ["操作", "通用背景", "内置背景"],
            (
                [label, *[base.delta(r[f"{i}.{m}_ind"][k], 3) for i in (0, 1)]]
                for k, label in (
                    ("full", "全部幅度"),
                    ("low", "低频贡献"),
                    ("mid", "中频贡献"),
                    ("high", "高频贡献"),
                    ("static", "分清浊的整句均值贡献"),
                    ("variation", "随时间变化部分贡献"),
                    ("timing", "正常对齐减段内倒序"),
                )
            ),
        ),
        "三频带之和与平均、变化两项之和分别重构完整幅度差。时间对齐是额外对照。各项只评价当前声纹读数，不能替代自然度听评。",
    )
    return blk + full + frame


def listening():
    info = []
    for src, path in (
        (st.OUT, "Blind/"),
        (st.OUT.parent / "PyBotTTS-Coda", "../PyBotTTS-Coda/Blind/"),
    ):
        for k in sorted((src / "Blind").glob("*.wav")):
            j = int(k.name[:3])
            title = {
                135: "Welt",
                136: "藿藿",
                137: "庄方宜",
                138: "Welt",
                139: "藿藿",
                140: "庄方宜",
                141: "Welt",
                142: "藿藿",
                143: "庄方宜",
                144: "Welt",
                145: "藿藿",
                146: "庄方宜",
                147: "Welt",
                148: "藿藿",
                149: "藿藿短句",
                150: "Welt",
                151: "庄方宜",
            }[j]
            prompt = "换读法" if 141 <= j <= 146 else "听首字" if j >= 148 else "身份与听写"
            file = path + k.name
            info.append(
                (
                    j,
                    f'<div class="audio"><a href="{esc(file)}">{j} · {title}</a> <small>{prompt}</small><audio controls preload="none" aria-label="{j} {title}" src="{esc(file)}"></audio></div>',
                )
            )
    if [q[0] for q in info] != list(range(135, 152)):
        raise ValueError("Audition inventory")
    group = []
    for lab, nums in (
        ("先听 135 和 138，再选一对女声", (135, 138, 136, 139, 137, 140)),
        ("141–147 · 换表演与另一组 Welt", (141, 144, 142, 145, 143, 146, 147)),
        ("148–151 · 首字辨调，建议先听 149", (149, 148, 150, 151)),
    ):
        group.append(
            "<details><summary>"
            + esc(lab)
            + '</summary><div class="media">'
            + "".join(dict(info)[i] for i in nums)
            + "</div></details>"
        )
    return (
        '<section id="listen"><h2>盲听区</h2><p>只隐藏版本。先听写，再分别记下哪一遍更像、哪一遍更自然，换一句是否换了人。也可以答听不出区别。建议先听再查表。</p>'
        + "".join(group)
        + "<small>播放器按文件编号链接本地 WAV。无自动播放，不记录答案。打不开播放器时可点编号。</small></section>"
    )


def html():
    source = {
        k: base.load(k)
        for k in (
            "holdout-main",
            "main-summary",
            "bank-summary",
            "holdout-crossing",
            "enrollment-summary",
            "components-summary",
            "bands-summary",
        )
    }
    out = [
        '<!doctype html><html lang="zh-Hans"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        '<meta name="referrer" content="no-referrer"><title>三条声线的同文验证 · PyBot-TTS</title><style>',
        CSS,
        "</style></head><body>",
        '<header><div class="kicker">PYBOT-TTS　/　W79d　 · 　SV1–SV9　 · 　2026.12.17</div><h1>换句之后，还是同一个人吗</h1><p>三条声线，每人 162 句。把接近真人、音色稳定、读字清晰分开看。项目从文字合成，神经模型仅用于离线评分。F5 只使用早前已有的成品。</p>',
        '<nav><a href="#listen">盲听</a><a href="#compare">选择评分模型</a><a href="评测报告.md">中文报告</a><a href="'
        + HOME
        + 'results/holdout-main.csv">逐句复查</a><a href="'
        + HOME
        + 'README.md">研究索引</a></nav></header>',
        listening(),
        '<main id="compare"><h2>同一批声音，换一种验证模型</h2><fieldset class="switch"><legend>选择后下方所有相似度读数同时切换。余弦没有百分比含义，模型之间不直接比高低。</legend>',
    ]
    for i, (m, name) in enumerate(MODELS.items()):
        out.append(
            f'<input type="radio" id="{m}" name="model" '
            + ("checked" if not i else "")
            + '><label for="'
            + m
            + '" class="pill">'
            + name
            + "</label>"
        )
    for m, title in MODELS.items():
        out.extend(
            [
                f'<div class="sheet {m}"><p class="kicker" style="margin-top:.85rem">{title}　 / 　仅验证本地开发材料</p>',
                main_panel(m, source["holdout-main"], source["main-summary"]),
                f5_panel(m, source["bank-summary"]),
                emotion(m, source["holdout-crossing"]),
                extras(
                    m,
                    source["enrollment-summary"],
                    source["components-summary"],
                    source["bands-summary"],
                ),
                "</div>",
            ]
        )
    out.extend(
        [
            "</fieldset></main><footer>字错率（CER）由同一 Whisper 配置对整条输出评分。声纹相似度、可懂度和自然度不可互换。人耳结果待补。庄方宜在项目本地标为庄方怡。<nav>",
            *(
                f'<a href="{HOME}{fn}.md">{title}</a>'
                for fn, title in (
                    ("independent", "录音来源及去重"),
                    ("bank", "F5 配对与缺项"),
                    ("enrollment", "同组录音"),
                    ("components", "完整互换"),
                    ("bands", "分频与时间"),
                    ("pcm", "转写敏感性"),
                )
            ),
            "</nav></footer></body></html>",
        ]
    )
    return "".join(out)


class Check(HTMLParser):
    def __init__(self):
        super().__init__()
        self.media = []
        self.sheets = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "audio":
            if "autoplay" in a or "controls" not in a:
                raise ValueError("Unexpected audio")
            self.media.append(a["src"])
        if tag == "script" or any(k.startswith("on") for k in a):
            raise ValueError("Not static")
        if tag == "div" and a.get("class", "").startswith("sheet "):
            self.sheets.append(a["class"].split()[1])
        if tag == "a":
            self.links.append(a["href"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("check", "write", "verify"))
    a = parser.parse_args()
    text = html()
    q = Check()
    q.feed(text)
    q.close()
    if (
        len(set(q.media)) != 17
        or q.sheets != list(MODELS)
        or "answer-key" in text
        or "factor-key" in text
    ):
        raise ValueError("Malformed audio index")
    for link in q.links + q.media:
        if not link.startswith("#"):
            p = (st.OUT / link).resolve()
            if not p.is_relative_to(st.WORK) or a.task != "check" and not p.is_file():
                raise ValueError(link)
    path = st.OUT / "声线评测.html"
    if a.task == "write":
        st.store(path, text.encode("utf-8"))
    if a.task != "check" and path.read_bytes() != text.encode("utf-8"):
        raise ValueError("Changed chart")
    print(len(q.media), "audio", len(q.links), "links", q.sheets)


if __name__ == "__main__":
    main()
