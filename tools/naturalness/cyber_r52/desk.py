"""Offline R5.2 desk. Preview and export always refer to the same finished take."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from pybot_cyber_larynx.mandarin import MandarinCloner, MandarinReader
from pybot_cyber_larynx.spoken import SpokenVoice
from tools.naturalness.cyber_r4 import desk as base
from tools.naturalness.cyber_r5.desk import Window as PreviousWindow
from tools.naturalness.cyber_r5.readings import read

from .duet import Duet, _parts
from .examples import EXAMPLES, SCENES

MODES = {
    "自然旁白": "narration",
    "日常对话": "converse",
    "强调语气": "expressive",
    "轻声细语": "hushed",
    "R5.1 日常口语": "casual",
}
DUETS = {"双人对话": "duet", "双人轻声": "hushed_duet"}
PRESETS = {
    "R5.2 音色校准": "calibrated_speech",
    "R5.2 轻声细语": "hushed_speech",
    "R5.1 连贯语气": "connected_speech",
}
LOCAL = "搭档 · 我的参考"
PARTNERS = {f"搭档 · {sp}": sp for sp in base.DEV_VOICES} | {LOCAL: "local"}
HINTS = {
    "自然旁白": "无需建档。可在汉字后指定读音，例如 落[la4]。轻声用 5。",
    "日常对话": "按句子安排语速与重音。用逗号控制停顿，用问号提示语调。",
    "强调语气": "适合短句、追问和感叹。遇到数字或较长的句子，也可对比自然旁白。",
    "轻声细语": "减少声带振动并放慢收尾。试读「嘘，声音小一点。」",
    "R5.1 日常口语": "上一版原声。再次生成后，可切换对照并分别导出。",
}


class Session(base.Session):
    modes = {**MODES, **DUETS}

    def __init__(self):
        super().__init__()
        self.previous = None
        self.partner_key = self.partner = None

    def _duet(self, task):
        other = task.preset
        if other == "local":
            if not task.refs:
                raise ValueError("请选择搭档的参考 WAV。")
            key = tuple((p, sha256(p.read_bytes()).digest()) for p in task.refs)
            if self.partner_key != key:
                self.partner = self.studio.enroll("partner", list(task.refs))
                self.partner_key = key
            other = self.partner
        return Duet(reader=self.native, cloner=self.studio).perform(
            task.text, rate=task.rate, partner=other, hushed=DUETS[task.mode] == "hushed_duet"
        )

    def read_native(self, task):
        if self.modes[task.mode] == "casual":
            if self.previous is None:
                self.previous = SpokenVoice()
            return read(self.previous, task.text, style="casual", rate=task.rate)
        if self.native is None:
            self.native = MandarinReader()
        if task.mode in DUETS:
            return self._duet(task)
        return read(self.native, task.text, style=self.modes[task.mode], rate=task.rate)

    def synthesize(self, task):
        if task.mode not in MODES:
            if "[" in task.text or "]" in task.text:
                raise ValueError("拼音标注只用于原生单人朗读。")
            if task.mode in DUETS:
                _parts(task.text)
                if task.preset == "local" and not task.refs:
                    raise ValueError("请选择搭档的参考 WAV。")
            if self.studio is None:
                self.studio = MandarinCloner()
        return super().synthesize(task)


class Window(PreviousWindow):
    version = "R5.2"
    session_type = Session
    examples = EXAMPLES
    scripts = tuple(text for _, _, _, text in SCENES)
    presets = {**PRESETS, **PARTNERS}

    def __init__(self, *args):
        self._choice = {False: next(iter(PRESETS)), True: next(iter(PARTNERS))}
        self._duet_mode = False
        super().__init__(*args)

    def _insert(self, value):
        self.text.delete("1.0", "end")
        self.text.insert("1.0", value)

    def change_example(self):
        items = self.scripts if self.mode.get() in DUETS else self.examples
        self.example = (self.example + 1) % len(items)
        self._insert(items[self.example])

    def select_mode(self, event=None):
        super().select_mode(event)
        name = self.mode.get()
        duet = name in DUETS
        if self._duet_mode != duet:
            self._choice[self._duet_mode] = self.preset.get()
            self._duet_mode = duet
            text = self.text.get("1.0", "end").strip()
            if duet and text in self.examples:
                self.example = 2 if name == "双人轻声" else 0
                self._insert(self.scripts[self.example])
            elif not duet and text in self.scripts:
                self.example = 0
                self._insert(self.examples[0])
            self.preset.set(self._choice[duet])
        self.preset.configure(values=list(PARTNERS if duet else PRESETS))
        if duet:
            self.preset.configure(state="readonly")
            self.help.configure(text="每行一句，原生女声先读。右侧选择搭档，语速只影响原生声。")
        elif name in HINTS:
            self.help.configure(text=HINTS[name])

    def pick_refs(self):
        if self.mode.get() not in DUETS:
            return super().pick_refs()
        selected = base.filedialog.askopenfilenames(
            title="选择搭档的参考 WAV", filetypes=[("WAV", "*.wav")]
        )
        if selected:
            self.refs = tuple(Path(path).resolve() for path in selected)
            self.preset.set(LOCAL)
            self.help.configure(
                text=f"每行一句，原生女声先读。搭档使用 {len(self.refs)} 份参考音频。"
            )

    def generate(self):
        if (
            not self.busy
            and self.mode.get() in DUETS
            and self.preset.get() == LOCAL
            and not self.refs
        ):
            self.pick_refs()
            if not self.refs:
                return "break"
        return super().generate()

    def reference_paths(self):
        if self.job is None:
            return self.refs
        return super().reference_paths()

    def label_for(self, job):
        if job.mode in MODES:
            return f"{job.mode}  ×{job.rate:.2f}"
        if job.mode in DUETS:
            return f"{job.mode}  ·  {job.preset if job.preset != 'local' else '我的参考'}"
        return job.mode + "  " + next(k for k, v in PRESETS.items() if v == job.preset)


def main():
    base.main(window_type=Window)


if __name__ == "__main__":
    main()
