"""Build a self-contained, balanced, local-only 3-way blind listening page:
   exp30_final (new zero-NN ceiling breakthrough: 3-tap joint [Spec, Level, F0] + co-occurring target level + personal phonation law + 2-pass target-space projection + sparkle anti-buzz)
   vs exp27_final (previous likeness milestone)
   vs exp21_final (anti-buzz same-gender milestone)

Dev-only speakers (welt, ssb0073, ssb0005, sparkle) and dev prompts
(12 CONVERSATION16 + 4 FRESH12, strictly excluding heldout speakers/corpora).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from pathlib import Path

ROOT_REPO = Path(r"D:\ZaWu\PyBotTTS\PyBot-TTS")
R = ROOT_REPO / "exp_20_pybot_larynx" / "samples" / "zh_nat_p9" / "trajectory"
for p in [str(R), r"D:\ZaWu\PyBotTTS\.venvs\pybot-eval-site", str(ROOT_REPO), str(ROOT_REPO / "legacy")]:
    if p not in sys.path:
        sys.path.insert(0, p)

os.chdir(ROOT_REPO)

import exp18_blind_listen as bl18
import exp17_fresh as fr
from tools.naturalness.zh_p9_phase2c_eval import _references, _speakers
from tools.naturalness.zh_p9_trajectory_eval import CONVERSATION


def build(seed: int = 20261230) -> Path:
    rng = random.Random(seed)
    speakers = _speakers("dev")
    gender = {"welt": "M", "ssb0073": "M", "ssb0005": "F", "sparkle": "F"}

    plan = [
        ("fresh", 0, "welt"),       # 100 等一下，我好像把钥匙落在车里了。
        ("conv", 4, "welt"),        # talk_05 我在楼下等你，穿蓝色外套的那个就是我。
        ("conv", 7, "welt"),        # talk_08 这张照片是什么时候拍的？我怎么一点印象都没有？
        ("conv", 11, "welt"),       # talk_12 给我一杯温水就好，谢谢。
        ("fresh", 5, "ssb0073"),    # 105 雨停了，树叶上还在往下滴水。
        ("conv", 0, "ssb0073"),     # talk_01 慢一点，地上有水，别滑倒了。
        ("conv", 8, "ssb0073"),     # talk_09 小朋友踮起脚尖，悄悄地推开了书房的门。
        ("conv", 12, "ssb0073"),    # talk_13 外面风太大了，窗户一直在响。
        ("fresh", 8, "ssb0005"),    # 108 咱们先坐一会儿吧，等车来了我叫你。
        ("conv", 1, "ssb0005"),     # talk_02 你刚才说的那家店，我好像去过。
        ("conv", 5, "ssb0005"),     # talk_06 要是明天还下雨，我们就改在家里吃饭吧。
        ("conv", 13, "ssb0005"),    # talk_14 这件事没那么简单，我们得坐下来好好商量一下。
        ("fresh", 11, "sparkle"),   # 111 你看那边，穿白衬衫的那个人，是不是很眼熟？
        ("conv", 2, "sparkle"),     # talk_03 早上好，今天想先听哪一首歌？
        ("conv", 9, "sparkle"),     # talk_10 从这里出发，过两个路口，左边就是图书馆。
        ("conv", 15, "sparkle"),    # talk_16 我想再确认一下，周五下午三点开会，对吗？
    ]

    rng.shuffle(plan)
    for _ in range(60):
        bad = [k for k in range(len(plan) - 1) if plan[k][2] == plan[k + 1][2]]
        if not bad:
            break
        k = bad[0]
        j = rng.randrange(len(plan))
        plan[k], plan[j] = plan[j], plan[k]

    refs = {sp: bl18._uri(_references(speakers[sp])[0], max_sec=8.0) for sp in gender}
    fresh_list = fr.fresh()
    rows = []
    for corp, idx, sp in plan:
        if corp == "fresh":
            uid = f"fresh_{100 + idx}"
            text = fresh_list[idx]
            paths = {
                "exp21_final": R / "explore21" / "exp21_final_3corpus" / "fresh12" / sp / f"{100 + idx}.wav",
                "exp27_final": R / "explore27" / "exp27_final_3corpus" / "fresh12" / sp / f"f_{100 + idx}.wav",
                "exp30_final": R / "explore30" / "exp30_final_3corpus" / "fresh12" / sp / f"f_{100 + idx}.wav",
            }
        else:
            uid = f"talk_{idx + 1:02d}"
            text = CONVERSATION[idx]
            paths = {
                "exp21_final": R / "explore21" / "exp21_final_3corpus" / "conversation16" / sp / f"talk_{idx + 1:02d}.wav",
                "exp27_final": R / "explore27" / "exp27_final_3corpus" / "conversation16" / sp / f"talk_{idx + 1:02d}.wav",
                "exp30_final": R / "explore30" / "exp30_final_3corpus" / "conversation16" / sp / f"talk_{idx + 1:02d}.wav",
            }
        for k, wp in paths.items():
            if not wp.is_file():
                raise FileNotFoundError(f"Missing audio {k}: {wp}")
        systems = ["exp30_final", "exp27_final", "exp21_final"]
        rng.shuffle(systems)
        mapping = dict(zip(("A", "B", "C"), systems))
        audio_map = {lab: bl18._uri(paths[sys_name]) for lab, sys_name in mapping.items()}
        if len(set(audio_map.values())) != 3:
            raise ValueError(f"Duplicate audio found in {uid}/{sp}")
        rows.append(dict(uid=uid, corpus=corp, sp=sp, gender=gender[sp], text=text, map=mapping, audio=audio_map))

    payload = json.dumps(dict(rows=rows, refs=refs), ensure_ascii=False).replace("<", r"\u003c")
    version = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    html = bl18.HTML_TEMPLATE
    html = html.replace("PyBot-Clone · exp18 三方盲听评测", "PyBot-Clone · exp30 三方盲听评测 (物理发声耦合 + 联合3-Tap + 2-Pass目标空间投影)")
    html = html.replace("PYBOT-CLONE / EXP18 BLIND TEST", "PYBOT-CLONE / EXP30 BLIND TEST")
    html = html.replace("PyBot.Clone.Exp18.__VERSION__", f"PyBot.Clone.Exp30.{version}")
    html = html.replace(
        "const sysNames={exp18_final:'exp18_final (新候选)',exp17_event:'exp17_event (上轮原型)',ref9:'ref9 (P9 独立包)'};",
        "const sysNames={exp30_final:'exp30_final (新上限: 联合3-Tap+共现响度+发声定律+2-Pass投影)',exp27_final:'exp27_final (上轮像真版)',exp21_final:'exp21_final (去电流麦基线)'};",
    )
    html = html.replace(
        "const sysOrder=['exp18_final','exp17_event','ref9'];",
        "const sysOrder=['exp30_final','exp27_final','exp21_final'];",
    )
    html = html.replace("__VERSION__", version).replace("__DATA__", payload)

    out = R / "explore30" / "exp30_blind_listen.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    p = build()
    print(f"Built blind listening page: {p} ({p.stat().st_size / (1024*1024):.2f} MB)")
