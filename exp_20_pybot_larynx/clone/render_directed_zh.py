"""Render a Mandarin line from a speaker profile and local performance directions."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import zlib

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.acoustics.knowledge_stage7 import DEFAULT_UV_LEVEL_BOOST_DB_S7
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile, extract_clone_profile
from exp_20_pybot_larynx.clone.unit_selection import plan_zh_spans_and_control
from exp_20_pybot_larynx.clone.verify_clone_melcd import _read_wav, _rms_norm
from exp_20_pybot_larynx.expressive.zh_direction import WordDirection, ZhDirection, apply_zh_direction
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from pybot_webui.engine import encode_wav_bytes
from pybot_webui.presets import VoiceParams


DEMO_TEXT = "原来是你拿走了面具呀。"
DEMO_DIR = EXP_DIR / "samples" / "sparkle_performance_demo"
AXES = [
    {"id": "focus", "label": "重读哪里", "options": [
        {"id": "neutral", "label": "原读法"}, {"id": "you", "label": "你"}, {"id": "mask", "label": "面具"}]},
    {"id": "hold", "label": "句末的「呀」", "options": [
        {"id": "plain", "label": "原时长"}, {"id": "long", "label": "拖长"}]},
    {"id": "ending", "label": "句尾走向", "options": [
        {"id": "level", "label": "原调"}, {"id": "up", "label": "上扬"}, {"id": "down", "label": "下落"}]},
]


def speaker(profile_path):
    if profile_path:
        return VoiceCloneProfile.from_json(profile_path.read_text(encoding="utf-8-sig"))
    source = EXP_DIR / "samples_stage13_multilingual" / "sparkle_demo"
    manifest = json.loads((source / "sparkle_manifest.json").read_text(encoding="utf-8"))
    entries = {entry["id"]: entry for entry in manifest["utterances"]}
    clips = []
    for uid in ("s2_a", "s4_g", "s6_d"):
        entry = entries[uid]
        wav = _read_wav(source / entry["wav_path"])
        a, b = [round(entry[k] * SR) for k in ("start_s", "end_s")]
        clips.append(_rms_norm(wav[a:b]))
    return extract_clone_profile(clips, name="花火", profile_id="sparkle_performance")


def prepare(text, profile, seed):
    text = text.strip()
    if not text:
        raise ValueError("请输入中文台词。")
    diagnostics = {}
    seed = zlib.crc32(text.encode("utf-8")) % 1_000_000 if seed is None else seed
    ctrl, phase, spans = plan_zh_spans_and_control(
        text, clone_profile=profile, params=VoiceParams(seed=seed, imitation_strength=.90),
        utt_id=f"direction_{seed}", ceiling="release", clone_diag_out=diagnostics,
    )
    if not spans or not ctrl.voiced.any():
        raise ValueError("这句文字没有生成可发声的中文音节。")
    settings = dict(glottal_mode="dynamic_coherent", coherent_phasor=phase, seed=seed,
                    uv_level_boost_db=DEFAULT_UV_LEVEL_BOOST_DB_S7,
                    subharm_strength=float(diagnostics.get("recommended_subharm_strength", 0)))
    return ctrl, spans, settings


def score(focus=None, strength=.95, stretch=None, length=1.75, ending=0, focus_n=1, stretch_n=1):
    words = {}
    if focus:
        words[(focus, focus_n)] = {"emphasis": strength}
    if stretch:
        words.setdefault((stretch, stretch_n), {})["lengthen"] = length
    return ZhDirection(
        words=tuple(WordDirection(text=word, occurrence=n, **edits) for (word, n), edits in words.items()),
        ending_st=ending,
    )


def comparison_gain(wav):
    peak = np.max(np.abs(wav))
    active = wav[np.abs(wav) > .01 * peak]
    if not active.size or not np.isfinite(peak):
        raise ValueError("输出语音没有有效电平。")
    return min(10 ** (-21 / 20) / np.sqrt(np.mean(active ** 2)), .52 / peak)


def render_one(args):
    if not 0 <= args.strength <= 1 or not 1 <= args.duration <= 2:
        raise ValueError("重读强度须在 0 到 1 之间，韵母时长倍率须在 1 到 2 之间。")
    if args.duration != 1.75 and not args.stretch_word:
        raise ValueError("设定时长倍率时，请同时传入 --stretch-word 指定要延长的词。")
    ctrl, spans, settings = prepare(args.text, speaker(args.profile), args.seed)
    direction = score(args.focus, args.strength, args.stretch_word, args.duration,
                      args.ending_st, args.focus_occurrence, args.stretch_occurrence)
    edited, _ = apply_zh_direction(ctrl, spans, direction)
    native = synthesize_larynx_v2(ctrl, **settings)
    wav = native if edited is ctrl else synthesize_larynx_v2(edited, **settings)
    gain = min(comparison_gain(native), .94 / max(np.max(np.abs(wav)), 1e-12))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(encode_wav_bytes(wav * gain, SR))


def word_marks(text, focus):
    if not focus:
        return [{"text": text, "focus": False}]
    left, _, right = text.partition(focus)
    return [{"text": part, "focus": active} for part, active in ((left, False), (focus, True), (right, False)) if part]


def render_demo(args):
    from exp_20_pybot_larynx.clone.build_performance_demo import build

    profile = speaker(None)
    ctrl, spans, settings = prepare(DEMO_TEXT, profile, args.seed)
    native = synthesize_larynx_v2(ctrl, **settings)
    gain = comparison_gain(native)
    folder = args.work_dir
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {"text": DEMO_TEXT, "speaker": profile.name, "axes": AXES, "versions": []}
    times = {"sample_rate": SR, "hop": ctrl.hop, "versions": {}}
    seconds = ctrl.hop / ctrl.sr
    for focus, hold, ending in itertools.product(*(axis["options"] for axis in AXES)):
        choices = {axis["id"]: choice["id"] for axis, choice in zip(AXES, (focus, hold, ending))}
        version_id = "-".join(choices.values())
        word = {"you": "你", "mask": "面具"}.get(choices["focus"])
        long = choices["hold"] == "long"
        tail = {"level": 0, "up": 3.0, "down": -3.0}[choices["ending"]]
        directed, timed = apply_zh_direction(ctrl, spans, score(word, stretch="呀" if long else None, ending=tail))
        wav = synthesize_larynx_v2(directed, **settings)
        if version_id == "neutral-plain-level" and not np.array_equal(native, wav):
            raise ValueError("原读法与 V10 基线不一致。")
        if not np.isfinite(wav).all() or np.max(np.abs(wav)) * gain > .95:
            raise ValueError(f"当前组合不能在统一播放增益下导出：{version_id}")
        filename = version_id + ".wav"
        (folder / filename).write_bytes(encode_wav_bytes(wav * gain, SR))
        label = " · ".join((f"重读「{word}」" if word else "原重音", hold["label"], ending["label"]))
        manifest["versions"].append(dict(id=version_id, choices=choices, label=label,
                                         description="", wav=filename, words=word_marks(DEMO_TEXT, word)))
        times["versions"][version_id] = [
            {"text": sp.hanzi, "start": sp.start_fr * seconds, "rime_start": sp.split_fr * seconds,
             "end": sp.end_fr * seconds, "tone": int(sp.tone)} for sp in timed
        ]
    for name, data in (("manifest.json", manifest), ("times.json", times)):
        (folder / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    build(folder, args.output)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    say = commands.add_parser("say", help="读取中文新台词，保存单条 WAV")
    say.add_argument("text", help="要合成的中文台词")
    say.add_argument("--focus", help="需要重读的词")
    say.add_argument("--strength", type=float, default=.95, help="重读强度，0 到 1")
    say.add_argument("--stretch-word", help="需要延长韵母的字或词")
    say.add_argument("--duration", type=float, default=1.75, help="韵母时长倍率，1 到 2")
    say.add_argument("--focus-occurrence", type=int, default=1, help="重读该词第几次出现")
    say.add_argument("--stretch-occurrence", type=int, default=1, help="延长该词第几次出现")
    say.add_argument("--ending-st", type=float, default=0, help="句尾相对原读法变调，−4 到 +4 半音")
    say.add_argument("--profile", type=Path, help="已有说话人档案 JSON；默认用花火三段录音建档")
    say.set_defaults(action=render_one)
    demo = commands.add_parser("demo", help="重建花火十八种可试听组合")
    demo.add_argument("--work-dir", type=Path, default=DEMO_DIR, help="存放单独的 WAV 和时间表")
    demo.set_defaults(action=render_demo)
    for command in (say, demo):
        command.add_argument("-o", "--output", type=Path, required=True, help="输出文件路径")
        command.add_argument("--seed", type=int, help="随机种子；默认由台词确定")
    args = cli.parse_args()
    try:
        args.action(args)
    except ValueError as error:
        cli.error(str(error))
    print(args.output)


if __name__ == "__main__":
    main()
