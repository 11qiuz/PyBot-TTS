"""Windows offline Mandarin audition window. No server or model download."""

from __future__ import annotations

import queue
import tempfile
import threading
import time
import tkinter as tk
import wave
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np

from .say import DEV_VOICES, narrate, write_wave
from .prompts import EXCHANGES

PAPER, WHITE, INK, GREEN, MUTED = "#f6f4ec", "#fffef9", "#152d2b", "#195849", "#4f635d"
FONT = "Microsoft YaHei UI"
MODES = {"对话女声": "conversation", "平读女声": "neutral", "低声区": "low", "轮流对读": "exchange"}
SCRIPTS = tuple("\n".join(lines) for _, lines in EXCHANGES)
PERSONAL = "我的参考音频"
PRESETS = {"R4 清晰度优先": "clear_speech", "v4 相似度优先": "max_likeness"}
EXAMPLES = (
    "你听，雨停了。窗外那只小鸟，又唱起来了。",
    "别急，慢慢来。我在这儿听着呢。",
    "楼下的面包店刚开门，整条街都是奶油的香味。",
    "今天下班早，咱们走回去吧。",
)


@dataclass(frozen=True)
class Request:
    text: str
    mode: str
    rate: float = 1.0
    preset: str = "clear_speech"
    refs: tuple[Path, ...] = ()


class Session:
    """Reuse the costly bank and active reference during a local audition."""

    modes = MODES

    def __init__(self):
        self.native = self.studio = self.identity = self.ref_key = None

    def read_native(self, task):
        if self.native is None:
            from pybot_cyber_larynx import DialogueVoice

            self.native = DialogueVoice()
        return narrate(self.native, task.text, style=self.modes[task.mode], rate=task.rate)

    def synthesize(self, task: Request):
        if not any(ch.isalnum() for ch in task.text):
            raise ValueError("请输入要朗读的中文。")
        if task.mode in self.modes:
            return self.read_native(task)
        if task.mode == PERSONAL:
            if not task.refs:
                raise ValueError("请先选择参考 WAV。")
            # A change to a file at the same path must invalidate its in-memory voice.
            from hashlib import sha256

            key = tuple((p, sha256(p.read_bytes()).digest()) for p in task.refs)
        elif task.mode in DEV_VOICES:
            key = task.mode
        else:
            raise ValueError("未找到这个声音。")
        if self.studio is None:
            from pybot_cyber_larynx import CyberLarynxStudio

            self.studio = CyberLarynxStudio()
        if key != self.ref_key:
            self.identity = (
                self.studio.enroll("local", list(task.refs))
                if task.mode == PERSONAL
                else self.studio.enroll_dev(task.mode)
            )
            self.ref_key = key
        return self.studio.speak(task.text, voice=self.identity, preset=task.preset)


def preview(path, data):
    """Write a temporary PCM16 monitor for the Windows sound API. Exports use the original floats."""
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, data.sr, 0, "NONE", "not compressed"))
        stream.writeframes(
            np.rint(data.wav.astype(float) * 32768).clip(-32768, 32767).astype("<i2").tobytes()
        )


def run_job(voice, job, results):
    start = time.monotonic()
    try:
        data = voice.synthesize(job)
        results.put((data, time.monotonic() - start, None))
    except Exception as exc:
        results.put((None, 0.0, str(exc) or type(exc).__name__))


class Window:
    version = "R4"
    session_type = Session
    examples = EXAMPLES
    scripts = SCRIPTS
    presets = PRESETS

    def __init__(self, root, playback, folder: Path):
        self.root = root
        self.playback = playback
        self.folder = folder
        self.engine = self.session_type()
        self.queue = queue.Queue()
        self.refs = ()
        self.audio = None
        self.job = None
        self.example = 0
        self.busy = False
        self.meter_path = folder / "monitor.wav"
        self.user_dir = Path.home()
        root.title(f"PyBot {self.version}  ·  普通话试读")
        root.configure(bg=PAPER)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(3, weight=1)
        root.option_add("*TCombobox*Listbox.font", (FONT, 11))
        header = self.row(0, top=22)
        self.label(header, f"PyBot   /   {self.version}", 19, bold=True).pack(side="left")
        self.label(header, "本地试读    ·    24 kHz", 10, color=MUTED).pack(side="right")
        controls = self.row(1, top=17)
        self.mode = self.combo(controls, [*self.engine.modes, PERSONAL, *DEV_VOICES], 16)
        self.mode.bind("<<ComboboxSelected>>", self.select_mode)
        self.pick = self.button(controls, "选参考 WAV", self.pick_refs)
        self.pick.pack(side="left", padx=10)
        self.rate = self.combo(controls, ["1.00", "0.85", "0.95", "1.05", "1.15", "1.25"], 8)
        self.rate_label = self.label(controls, "语速", 10)
        self.rate_label.pack(side="left", padx=6)
        self.preset = self.combo(controls, list(self.presets), 17)
        self.help = self.label(self.row(2, top=8), "", 10, color=MUTED)
        self.help.pack(anchor="w")
        field = self.row(3, top=14)
        self.text = tk.Text(
            field,
            bg=WHITE,
            fg=INK,
            insertbackground=GREEN,
            font=(FONT, 16),
            relief="flat",
            padx=20,
            pady=16,
            height=6,
            width=42,
            wrap="char",
            spacing2=5,
            spacing3=5,
            undo=True,
        )
        bar = ttk.Scrollbar(field, command=self.text.yview)
        self.text.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.text.pack(fill="both", expand=True)
        self.text.insert("1.0", self.examples[0])
        options = self.row(4, top=10)
        self.button(options, "换个例句", self.change_example).pack(side="left")
        self.label(options, "Ctrl + Enter   生成并试听", 10, color=MUTED).pack(side="right")
        self.plot = tk.Canvas(self.row(5, top=18), bg=INK, highlightthickness=0, height=62)
        self.plot.pack(fill="x")
        self.plot.bind("<Configure>", lambda event: self.draw())
        actions = self.row(6, top=14)
        self.go = self.button(actions, "生成并试听", self.generate, True)
        self.go.pack(side="left")
        self.again = self.button(actions, "重播", self.play)
        self.again.pack(side="left", padx=10)
        self.button(actions, "停播", self.stop).pack(side="left")
        self.export = self.button(actions, "另存为 WAV", self.save)
        self.export.pack(side="right")
        self.status = self.label(
            self.row(7, top=12, bottom=18), "输入中文，或直接试听上面的例句。", 10, color=MUTED
        )
        self.status.pack(anchor="w")
        self.select_mode()
        self.lock(False)
        root.bind("<Control-Return>", lambda event: self.generate())
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.update_idletasks()
        root.minsize(root.winfo_reqwidth(), root.winfo_reqheight())
        self.text.focus_set()

    def row(self, i, top=0, bottom=0):
        f = tk.Frame(self.root, bg=PAPER)
        f.grid(row=i, column=0, padx=30, pady=(top, bottom), sticky="nsew")
        return f

    @staticmethod
    def label(f, text, size, bold=False, color=INK):
        return tk.Label(
            f, text=text, bg=PAPER, fg=color, font=(FONT, size, "bold" if bold else "normal"), anchor="w"
        )

    @staticmethod
    def combo(f, items, width):
        cb = ttk.Combobox(f, values=items, font=(FONT, 11), width=width, state="readonly")
        cb.current(0)
        cb.pack(side="left")
        return cb

    @staticmethod
    def button(f, text, command, primary=False):
        return tk.Button(
            f,
            text=text,
            font=(FONT, 11, "bold" if primary else "normal"),
            bg=GREEN if primary else WHITE,
            fg="white" if primary else INK,
            activebackground="#cde7d9",
            activeforeground=INK,
            relief="flat",
            cursor="hand2",
            padx=14,
            pady=7,
            command=command,
        )

    def change_example(self):
        examples = self.scripts if self.mode.get() == "轮流对读" else self.examples
        self.example = (self.example + 1) % len(examples)
        self.text.delete("1.0", "end")
        self.text.insert("1.0", examples[self.example])

    def select_mode(self, event=None):
        mode = self.mode.get()
        direct = mode in self.engine.modes
        self.rate.configure(state="readonly" if direct else "disabled")
        self.preset.configure(state="disabled" if direct else "readonly")
        msg = "原生朗读无需参考音频。低声区与女声使用同一套发音数据。"
        if mode == "轮流对读":
            msg = "一行一句台词，女声先读，再换低声区。无需写角色名。"
            if event and self.text.get("1.0", "end").strip() in self.examples:
                self.example = 0
                self.text.delete("1.0", "end")
                self.text.insert("1.0", self.scripts[0])
        if not direct:
            msg = "克隆会沿用参考语速。首次建档需要一些时间。"
        if mode == PERSONAL:
            msg = (
                f"已选 {len(self.refs)} 个本地文件。首个文件为 {self.refs[0].name[:24]}"
                if self.refs
                else "选择同一说话人的清晰普通话 WAV，建议合计 15 至 60 秒。"
            )
        self.help.configure(text=msg)

    def pick_refs(self):
        selected = filedialog.askopenfilenames(
            title="选择一个或多个参考 WAV", filetypes=[("WAV", "*.wav")]
        )
        if selected:
            self.refs = tuple(Path(f).resolve() for f in selected)
            self.mode.set(PERSONAL)
            self.select_mode()

    def lock(self, busy):
        self.busy = busy
        self.go.configure(state="disabled" if busy else "normal")
        self.mode.configure(state="disabled" if busy else "readonly")
        self.pick.configure(state="disabled" if busy else "normal")
        for btn in self.again, self.export:
            btn.configure(state="normal" if not busy and self.audio is not None else "disabled")
        if busy:
            for cb in self.rate, self.preset:
                cb.configure(state="disabled")
        else:
            self.select_mode()

    def generate(self):
        if self.busy:
            return "break"
        if self.mode.get() == PERSONAL and not self.refs:
            self.pick_refs()
            if not self.refs:
                return "break"
        self.stop()
        job = Request(
            self.text.get("1.0", "end").strip(),
            self.mode.get(),
            float(self.rate.get()),
            self.presets[self.preset.get()],
            self.refs,
        )
        self.pending = job
        self.lock(True)
        self.status.configure(text="正在本地合成。首次使用需加载发音数据，请稍候。")
        threading.Thread(target=run_job, args=(self.engine, job, self.queue), daemon=True).start()
        self.root.after(80, self.receive)
        return "break"

    def receive(self):
        try:
            data, seconds, error = self.queue.get_nowait()
        except queue.Empty:
            self.root.after(100, self.receive)
            return
        if error:
            self.lock(False)
            self.status.configure(text="合成失败，保留上一次成功的结果。" if self.audio else "合成失败。")
            messagebox.showerror("未能合成", error)
            return
        self.accept_result(data, seconds)

    def accept_result(self, data, seconds):
        self.audio, self.job = data, self.pending
        self.lock(False)
        self.draw()
        self.status.configure(text=self.result_message(seconds))
        self.play()

    def result_message(self, seconds):
        return f"{self.job.mode}   ·   {self.audio.duration_s:.2f} 秒   ·   合成用时 {seconds:.1f} 秒   ·   导出为 24 位 WAV"

    def draw(self):
        self.plot.delete("all")
        width = max(20, self.plot.winfo_width() - 28)
        n = max(2, width // 4)
        if self.audio is None:
            self.plot.create_line(14, 31, width + 14, 31, fill="#617b75")
            return
        x = np.abs(self.audio.wav)
        peaks = np.maximum.reduceat(x, np.linspace(0, len(x), min(len(x), n), endpoint=False, dtype=int))
        for i, v in enumerate(peaks):
            h = max(1.0, float(v) ** 0.6 * 29)
            self.plot.create_line(14 + i * 4, 31 - h, 14 + i * 4, 31 + h, width=2, fill="#9ddbc3")

    def play(self):
        self.stop()
        if self.audio is None:
            return
        try:
            preview(self.meter_path, self.audio)
            p = self.playback
            p.PlaySound(str(self.meter_path), p.SND_FILENAME | p.SND_ASYNC | p.SND_NODEFAULT)
        except (RuntimeError, OSError):
            self.status.configure(text="设备未能播放。仍可另存为 WAV。")

    def stop(self):
        try:
            self.playback.PlaySound(None, 0)
        except RuntimeError:
            pass

    def reference_paths(self):
        return (*self.job.refs, *self.refs)

    def save(self):
        if self.audio is None:
            return
        target = filedialog.asksaveasfilename(
            title="保存本次合成",
            initialdir=self.user_dir,
            initialfile="PyBot-" + time.strftime("%Y%m%d-%H%M%S") + ".wav",
            filetypes=[("WAV", "*.wav")],
            defaultextension=".wav",
        )
        if not target:
            return
        try:
            dest = Path(target).resolve()
            if any(dest == p or (dest.exists() and p.exists() and dest.samefile(p))
                   for p in self.reference_paths()):
                raise ValueError("请另选文件名，避免覆盖参考音频。")
            write_wave(dest, self.audio.wav, self.audio.sr)
            self.user_dir = dest.parent
            self.status.configure(text="已保存  " + dest.name[:48])
        except (OSError, ValueError) as exc:
            messagebox.showerror("保存失败", str(exc))

    def close(self):
        self.stop()
        self.root.destroy()


def main(window_type=Window):
    import winsound

    with tempfile.TemporaryDirectory(prefix="pybot-audition-") as scratch:
        root = tk.Tk()
        window_type(root, winsound, Path(scratch))
        root.mainloop()


if __name__ == "__main__":
    main()
