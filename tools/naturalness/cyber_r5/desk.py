"""R5 offline Mandarin audition window with one previous take for comparison."""

from __future__ import annotations

from tools.naturalness.cyber_r4 import desk as base
from .examples import EXAMPLES, SCENES
from .say import narrate, SpokenVoice

MODES = {
    "轻声叙述": "soft",
    "清晰朗读": "clear",
    "明快对话": "lively",
    "低声区": "low",
    "日常口语": "casual",
    "轮流对读": "exchange",
}
PRESETS = {"R5 自然语气": "natural_speech", "R5.1 连贯语气": "connected_speech", **base.PRESETS}
HINTS = {
    "轻声叙述": "放慢语速，收轻句尾。长停顿里偶尔能听到换气。",
    "清晰朗读": "适合通知、数字和长句。句间保留安静的停顿。",
    "明快对话": "问句和感叹句的语调变化更明显。试着加上标点。",
    "低声区": "同一位原生朗读者，降低音高并调整声道共鸣。",
    "日常口语": "R5.1 · 适合日常对话。原生单人朗读时，可用 落[la4] 这样的写法指定读音。",
}


class Session(base.Session):
    modes = MODES

    def synthesize(self, task):
        if task.mode not in self.modes and ("[" in task.text or "]" in task.text):
            raise ValueError("拼音标注只用于原生单人朗读。")
        return super().synthesize(task)

    def read_native(self, task):
        if self.native is None:
            self.native = SpokenVoice()
        return narrate(self.native, task.text, style=self.modes[task.mode], rate=task.rate)


class Window(base.Window):
    version = "R5.1"
    session_type = Session
    examples = EXAMPLES
    scripts = tuple(text for _, text in SCENES)
    presets = PRESETS

    def __init__(self, root, playback, folder):
        self.alternate = None
        self.compare = None
        super().__init__(root, playback, folder)
        self.compare = self.button(self.again.master, "切换对照", self.swap)
        self.compare.pack(side="left", padx=10)
        self.lock(False)
        root.update_idletasks()
        root.minsize(root.winfo_reqwidth(), root.winfo_reqheight())

    def select_mode(self, event=None):
        super().select_mode(event)
        name = self.mode.get()
        if name in HINTS:
            self.help.configure(text=HINTS[name])

    def lock(self, busy):
        super().lock(busy)
        if self.compare is not None:
            self.compare.configure(
                state="normal" if self.alternate is not None and not busy else "disabled"
            )

    def label_for(self, job):
        if job.mode in MODES:
            return f"{job.mode}  ×{job.rate:.2f}"
        return job.mode + "  " + next(k for k, v in PRESETS.items() if v == job.preset)

    def accept_result(self, data, seconds):
        if self.audio is not None:
            self.alternate = (self.audio, self.job)
        super().accept_result(data, seconds)

    def result_message(self, seconds=None):
        # The editor may already show a different script or voice.
        text = " ".join(self.job.text.split())
        preview = text if len(text) <= 15 else text[:14] + "…"
        label = self.label_for(self.job)
        if self.audio.meta.get("fallback"):
            label = f"{self.job.mode}  已回退到 R4"
        hint = "试听与导出" if self.alternate is not None else "再次生成可对照"
        return f"{hint}  ·  {label}  ·  {self.audio.duration_s:.2f} 秒  ·  {preview}"

    def reference_paths(self):
        refs = super().reference_paths()
        return refs if self.alternate is None else (*refs, *self.alternate[1].refs)

    def swap(self):
        """Swap playback and export together, leaving the editor untouched."""
        if self.busy or self.alternate is None:
            return
        (self.audio, self.job), self.alternate = self.alternate, (self.audio, self.job)
        self.draw()
        self.status.configure(text=self.result_message())
        self.play()


def main():
    base.main(window_type=Window)


if __name__ == "__main__":
    main()
