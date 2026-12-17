"""Fixed-parameter check on newly authored prompts, separate from the calibration and legacy DEV sets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .anchors import FORBIDDEN, record_audio
from .common import DEFAULT_OUT, SPEAKERS, check_prompts, load_manifest, read, save, sha
from .stages import capture, recadence
from .trial import motion

TEXTS = (
    # Conversation
    "有点凉，把窗户关小一点吧。",
    "你是不是把车钥匙落在厨房了？",
    "等我洗完这个杯子就出发。",
    "我觉得这件浅蓝色的更好看。",
    "要不咱们今天在外面吃？",
    "刚才没听清，你能再说一遍吗？",
    "我下了地铁就给你打电话。",
    "别着急，还有一班车没到呢。",
    # Announcements, named places and spoken numbers
    "南风书店周末延长营业时间。",
    "本次列车将在青石桥站停靠三分钟。",
    "请在星期三下午两点半之前提交申请。",
    "滨河公园北门暂时停止开放。",
    "上午九点四十五分，讲座正式开始。",
    "图书馆二楼新设了六间自习室。",
    "从东湖路到西山广场需要换乘两次。",
    "这次展览从十月十二日持续到月底。",
    # Consonants, transitions and phrasing in ordinary sentences
    "小陈把纸箱搬到了储藏室。",
    "风吹过竹林，沙沙声一直没停。",
    "切好的苹果放在白瓷盘里。",
    "桌上的热茶还冒着一缕白气。",
    "哥哥骑着单车穿过清晨的街道。",
    "树枝上停着几只灰色的小鸟。",
    "快递袋里还有一张折起来的地图。",
    "雨刚停，窗台上的水珠就亮了起来。",
)
GROUPS = ("new24_Rebuilt", "new24_HalfMotion")
START = 400


def render_pair(studio, voice, text, idx):
    """One v4 plan, then one extra render. No judge and no reference-waveform mixing."""
    state, v4 = capture(studio, voice, text, idx)
    candidate = recadence(motion(state, 0.5), state)
    y = studio.clone_engine.larynx.render(candidate, mode="harmonic", seed=2026 + idx).wav
    if len(y) != len(v4):
        raise ValueError("Output clocks differ")
    return v4, y


def render(out):
    from pybot_cyber_larynx import CyberLarynxStudio

    studio = CyberLarynxStudio()
    from .replicate import prompts
    from tools.naturalness.zh_nat_p6_bank import normalize_zh_cjk, canonicalize_zh_numerals

    def normalize(t):
        return canonicalize_zh_numerals(normalize_zh_cjk(t))

    known = {normalize(t) for pairs in prompts().values() for _, t in pairs}
    current = {normalize(t) for t in TEXTS}
    if len(current) != 24 or current & known:
        raise ValueError("Unexpected repetition among new and development prompts")
    if FORBIDDEN.intersection(sys.modules):
        raise RuntimeError(f"Unexpected import before rendering: {FORBIDDEN.intersection(sys.modules)}")
    mf = {g: [] for g in GROUPS}
    for sp in SPEAKERS:
        voice = studio.enroll_dev(sp)
        for i, text in enumerate(TEXTS):
            uid = f"new_{i + 1:02d}"
            pair = render_pair(studio, voice, text, START + i)
            for g, y in zip(GROUPS, pair):
                record_audio(out, mf, g, sp, uid, y, text, seed=2026 + START + i)
        print(sp, "new prompts complete", flush=True)
    if FORBIDDEN.intersection(sys.modules):
        raise RuntimeError(f"Judge dependencies in render process: {FORBIDDEN.intersection(sys.modules)}")
    save(
        out / "new24_verification.json",
        dict(
            forbidden_imports=[],
            prior_prompt_count=len(known),
            new_prompt_count=len(current),
            overlapping=sorted(current & known),
        ),
    )
    save(out / "new24.json", mf)


def render_source_control(out):
    """Post hoc localization only. Use the frozen v4 path and verify it against the paired recordings."""
    from pybot_cyber_larynx import CyberLarynxStudio

    studio = CyberLarynxStudio()
    import soundfile as sf
    from .anchors import render_source
    from .stages import compare

    ref = load(out)[GROUPS[0]]
    group = "new24_Source"
    mf = {group: []}
    for sp in SPEAKERS:
        voice = studio.enroll_dev(sp)
        for i, r in enumerate(row for row in ref if row["sp"] == sp):
            raw, current = render_source(studio, voice, r["text"], START + i)
            corr = compare(current, sf.read(out / r["wav"])[0], 0.99999)
            record_audio(out, mf, group, sp, r["uid"], raw, r["text"], seed=r["seed"], corr=corr)
        print(sp, "new source control complete", flush=True)
    if FORBIDDEN.intersection(sys.modules):
        raise RuntimeError(f"Unexpected render imports: {FORBIDDEN.intersection(sys.modules)}")
    save(out / "new24_source.json", mf)


def load(out, source=False):
    data = read(out / ("new24_source.json" if source else "new24.json"))
    if set(data) != ({"new24_Source"} if source else set(GROUPS)):
        raise ValueError("Wrong control arms")
    for g, rows in data.items():
        check_prompts(rows, len(TEXTS))
        for j, r in enumerate(rows):
            i = j % len(TEXTS)
            wanted = f"wavs/{g}/{r['sp']}_new_{i + 1:02d}.wav"
            if (
                r["wav"] != wanted
                or r["text"] != TEXTS[i]
                or r["uid"] != f"new_{i + 1:02d}"
                or r["seed"] != 2026 + START + i
                or sha(out / wanted) != r["sha256"]
            ):
                raise ValueError("Changed new-prompt input")
    if not source and [r["frames"] for r in data[GROUPS[0]]] != [r["frames"] for r in data[GROUPS[1]]]:
        raise ValueError("Length mismatch")
    return data


def report(out, mf):
    from .checks import summarize
    from .collect import load_entry
    from .distribution import layer_scores
    from .evidence import checked, compare

    ref = load_manifest(out)["Real_Ref"]
    groups = {"Real_Ref": ref, **mf}
    records = {}
    for g, rows in groups.items():
        records[g] = []
        for row in rows:
            features = load_entry(out, "w2v", row)
            records[g].append((features["W2V_L2"], features["mask"]))
    score, _, _ = layer_scores(groups, records, "d1")
    rows = {g: checked(out, g, mf[g]) for g in GROUPS}
    result = dict(inputs=sha(out / "new24.json"), prompts=len(TEXTS))
    for g in GROUPS:
        quality = [load_entry(out, "quality", r) for r in mf[g]]
        result[g] = dict(
            **summarize(rows[g]),
            w2v_l2_d1_fad=score[g]["FAD"],
            **{k: float(np.mean([r[k] for r in quality])) for k in ("DistillMOS", "DNSMOS")},
            voices={s: summarize([r for r in rows[g] if r["sp"] == s]) for s in SPEAKERS},
            blocks=[summarize([r for i, r in enumerate(rows[g]) if (i % 24) // 8 == k]) for k in range(3)],
        )
    result["paired"] = compare({"new24": rows[GROUPS[1]]}, {"new24": rows[GROUPS[0]]})
    if (out / "new24_source.json").is_file():
        src = load(out, source=True)["new24_Source"]
        source = checked(out, "new24_Source", src)
        result["source_control"] = dict(
            **summarize(source),
            min_replay_correlation=min(r["corr"] for r in src),
            blocks=[summarize([r for i, r in enumerate(source) if (i % 24) // 8 == k]) for k in range(3)],
            v4_minus_source=compare({"new24": rows[GROUPS[0]]}, {"new24": source}),
        )
    save(out / "new24_summary.json", result)
    print({g: result[g]["edits"] for g in GROUPS}, result["paired"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=("render", "checks", "w2v", "quality", "report", "source", "source-checks")
    )
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    if args.action == "render":
        render(args.out)
    elif args.action == "source":
        render_source_control(args.out)
    elif args.action == "source-checks":
        from .checks import run

        run(args.out, load(args.out, source=True), ("new24_Source",))
    elif args.action == "checks":
        from .checks import run

        run(args.out, load(args.out), GROUPS)
    elif args.action == "report":
        report(args.out, load(args.out))
    else:
        from .collect import collect

        collect(args.out, args.action, groups=GROUPS, threads=3, manifest=load(args.out))
