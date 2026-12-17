# R5.2 普通话试听与复现

双击 [run_r52.cmd](../../../run_r52.cmd) 可以读自己的句子。已生成的音频可以直接打开[短篇与同句对照](../../../../Downloads/PyBotTTS-R5.2-20261215/Quick.html)、[完整试听](../../../../Downloads/PyBotTTS-R5.2-20261215/Start.html)或[正式评测](../../../docs/gates/cyber_r52/README.md)。离线页面和录音存放在工作区的 Downloads，复制源码不会带走音频。

## 建议先听

1. 《一人一半》由原生女声与开发男声交替发声。《晚安》有普通和轻声两版，台词、搭档和种子一致。播放时点某句可从此处重听。
2. 打开「同句对照」，选一个声音和一句话，听 R5.1、R5.2 与 F5-TTS 的区别。F5 仅提供四个声音各 10 句。比较同一句时可以选「尽量对齐同句音量」。下载的 WAV 始终保持原始采样。
3. 「随机盲听」每轮至多 8 组。完整的克隆轮次中，每个声音各两题，两个版本轮流排在 A。听完两段再投票，或点「略过」。全部作答后本轮才揭晓，已提交的选择会锁定。可以导出当前组合的 JSON，导出内容包含未揭晓的版本名。记录保存在本机，浏览器若禁用本地存储会给出提示。
4. [逐句回听](../../../../Downloads/PyBotTTS-R5.2-20261215/Review.html)可以筛选原生声与克隆声的转写差异。原文、转写和音频一一对应。颜色只解释规范化计分文本中的字形与候选读音。是否读对仍需回听。
5. 只想带走试听材料，可复制 [PyBotTTS-R5.2-Listen.zip](../../../../Downloads/PyBotTTS-R5.2-20261215/PyBotTTS-R5.2-Listen.zip)，解压后打开 `Start.html`。含 8 段短篇和 210 条固定对照。页面无网络请求。请保留同级 stories 和 takes 目录，浏览器不支持本地音频时可直接播放 WAV。

## 桌面入口

| 用途 | 设置 |
| --- | --- |
| 原生朗读 | 自然旁白、日常对话、强调语气、轻声细语，可切换到 R5.1 日常口语 |
| 双人对话 | 每行一句，原生先说。可选开发搭档或「搭档 · 我的参考」 |
| 双人轻声 | 两人都降低发声力度，保留声调。适合短对话 |
| 克隆 | 选择音色校准、轻声细语或 R5.1 连贯语气，使用开发声音或已获准使用的本地 WAV |

原生单人允许单字标音，如 `落[la4]`。双人对话根据标点与上下句安排衔接，只在句间补足静音。单人克隆沿用参考语速。双人对话的语速设置作用于原生一方。所有输出均为 24 kHz、单声道、24 位 PCM。试读不更改之前的启动器、预设或 WebUI 默认值。

## 命令行

在仓库根目录的 PowerShell 中运行。示例会在工作区 Downloads 写入独立文件。启动器优先使用 `PYBOT_PYTHON`，其次查找 `D:\Anaconda\python.exe`，再尝试系统 Python。

```powershell
$python = 'D:\Anaconda\python.exe'
& $python -B -m tools.naturalness.cyber_r52.say "雨停了。再陪我走一会儿吧。" --style converse -o ..\Downloads\Walk52.wav
& $python -B -m tools.naturalness.cyber_r52.say "你还记得吗？" --dev-voice welt --preset calibrated_speech -o ..\Downloads\Voice52.wav
$lines = "嘘，声音小一点。`n他睡着啦？`n刚睡。你怎么又回来了？`n我忘了跟他说晚安。"
& $python -B -m tools.naturalness.cyber_r52.say $lines --duet --dev-voice welt --style hushed --seed 2971 -o ..\Downloads\Soft52.wav
```

- 原生参数 `--style` 支持 `narration`、`converse`、`expressive` 和 `hushed`。语速范围为 0.3 到 2.6。单人原生的随机种子须为非负整数。
- 用 `--reference 文件.wav` 代替 `--dev-voice`，可以多次传入参考文件。支持 `calibrated_speech`、`hushed_speech` 和 `connected_speech` 三种预设。克隆和双人的起始种子至少为 2026。
- 双人可以用 `--partner-first` 让搭档先说。默认搭档为 welt，另有 ssb0073、ssb0005、sparkle。显式指定语气时仅支持 `--style hushed`。

## Python 接口

```python
from pybot_cyber_larynx.mandarin import MandarinReader, MandarinCloner
from tools.naturalness.cyber_r52.duet import Duet

reader = MandarinReader()
a = reader.speak("我到了，你慢慢来。", style="converse")
cloner = MandarinCloner()
voice = cloner.enroll_dev("welt")
b = cloner.speak("好，等我一下。", voice=voice)
dialogue = Duet(reader=reader, cloner=cloner)
c = dialogue.perform("我到了，你慢慢来。\n好，等我一下。", partner=voice)
print(c.meta["turns"])
```

调用 `cloner.enroll("local", [path])` 建档后，可把返回的对象作为 `voice` 或 `partner`。请重用同一实例内的最近一次同名对象。参考太短或发音对齐失败时，底层调用可能返回带 `meta["fallback"]` 说明的早期版本。命令行、对话与正式评测拒绝将回退结果当成本次预设输出。

## 复核

[交接记录](../../../docs/cyber_r52_handoff_20261215.md)列出了本机资源和分段续跑方法。合成只用数值声学库、文本前端及授权建档材料。神经评分器与合成进程隔离。R5.2 的冻结摘要覆盖 R5.1 原有清单和新合成文件。首次使用 story40 时已冻结声音参数。

```powershell
& $python -B -m unittest discover -s tools/naturalness/cyber_r52 -t . -p "test_*.py"
& $python -B -m tools.naturalness.cyber_r52.freeze
& $python -B -m tools.naturalness.cyber_r52.stories
& $python -B -m tools.naturalness.cyber_r52.listening --check
& $python -B -m tools.naturalness.cyber_r52.review --check
& $python -B -m tools.naturalness.cyber_r52.review --native --check
& $python -B -m tools.naturalness.cyber_r52.bundle --check
$env:PYBOT_LISTEN_PAGE = '../Downloads/PyBotTTS-R5.2-20261215/Start.html'
$env:PYBOT_REVIEW_PAGE = '../Downloads/PyBotTTS-R5.2-20261215/Review.html'
node --test tools/naturalness/cyber_r52/test_player.cjs
```

已有结果只复核时可跳过 `stories`。首次重建时依次执行交接记录中的合成、评分和报告命令，再运行 `stories`、`listening`、`review`、`review --native` 和 `bundle`，最后按上面的方法校验。已有的清单、音频和校验值不一致时应检查原因。界面测试使用隐藏窗口、模拟音频设备和内存中的页面对象。测试可检查交互与发布数据，实际扬声器和浏览器本地文件权限仍取决于运行环境。
