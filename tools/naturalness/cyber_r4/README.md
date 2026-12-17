# PyBot R4 普通话试读

在项目根目录双击 [run_r4.cmd](../../../run_r4.cmd)。不启动 Web 服务。首次使用需要加载本机声学数据，窗口内可以复用已经加载的发音库和最近一次参考建档。

| 想听什么 | 窗口里的操作 |
| --- | --- |
| 短句、问答 | 选「对话女声」，输入中文，点「生成并试听」 |
| 稳定播报 | 选「平读女声」 |
| 更低的声区 | 选「低声区」，使用同一套发音数据，改变声道和发声方式 |
| 两个人接话 | 选「轮流对读」。每次换人另起一行，女声先读，无需写角色名 |
| 原版与 R4 克隆 | 选内置开发声线，或点「选参考 WAV」，再切换右侧预设 |

参考音频建议同一人、无伴奏、清晰普通话，合计 15 至 60 秒。可一次选多个 WAV。数据在本机处理。窗口预听用临时 16 位 WAV，另存为时从浮点信号直接写出 24 kHz 单声道 24 位 WAV。请避免覆盖原始参考文件。首次建档比后续生成花费更久。

当前机器使用 Windows、Python 3.13 和同级目录下的 `pybot_singer`。脚本优先用 `PYBOT_PYTHON` 指定的解释器，其次用本机 Anaconda，再尝试 PATH 中的 Python。需保留项目原有的 NumPy、SciPy、普通话前端和 `exp_20_pybot_larynx/samples/zh_nat_p9/trajectory/bz` 等 TRAIN 控制库。桌面版使用 Tk 和 Windows 音频接口。中文数字、标点和常用日期可以直接试读，外语请沿用原来的多语种入口。

## 命令行

在 PyBot-TTS 根目录运行 PowerShell。基础朗读无需载入评测模型。

```powershell
$py = 'D:\Anaconda\python.exe'
& $py -B -m tools.naturalness.cyber_r4.say '你听，雨停了。窗外那只小鸟，又唱起来了。' --seed 4227 -o .\rain.wav
& $py -B -m tools.naturalness.cyber_r4.say '今天下班早，咱们走回去吧。' --style low --rate 0.95 -o .\low.wav
$lines = @'
诶，你怎么又回来了？
我来拿伞啊。
雨都停了，还拿什么伞？
那，就陪你再走一段吧。
'@
& $py -B -m tools.naturalness.cyber_r4.say $lines --style exchange -o .\umbrella.wav
& $py -B -m tools.naturalness.cyber_r4.say '这世上还有什么不可能呢。' --dev-voice ssb0005 --preset clear_speech -o .\clear.wav
& $py -B -m tools.naturalness.cyber_r4.say '这世上还有什么不可能呢。' --dev-voice ssb0005 --preset max_likeness -o .\v4.wav
& $py -B -m tools.naturalness.cyber_r4.say '今天过得怎么样？' --reference .\my-reference.wav -o .\mine.wav
```

参考文件可重复使用 `--reference` 传入。克隆会使用建档得到的节奏，不能同时指定朗读的 `--style` 或 `--rate`。本工具显式选克隆时默认使用 `clear_speech`。项目原有 API 的默认预设仍是 `max_likeness`。旧版 WebUI、歌唱和表演入口维持原样。

## Python

```python
from pathlib import Path
from pybot_cyber_larynx import DialogueVoice, CyberLarynxStudio
from pybot_cyber_larynx.exchange import read_exchange
from tools.naturalness.cyber_r4.say import write_wave

reader = DialogueVoice()
clip = reader.speak("怎么了？", style="conversation", seed=2026)
duet = read_exchange(reader, "等等，你听。\n听什么？\n雨停了。", gap_ms=170)
write_wave(Path("duet.wav"), duet.wav, duet.sr)

studio = CyberLarynxStudio()
person = studio.enroll("local", [Path("my-reference.wav").resolve()])
clone = studio.speak("今天过得怎么样？", voice=person, preset="clear_speech")
write_wave(Path("clone.wav"), clone.wav, clone.sr)
```

`read_exchange` 在 `meta["turns"]` 中给出每句文本、声区、随机种子、语速、起点和采样数。空行被忽略。两种声区都来自同一原生普通话朗读者。克隆代码仍复用既有的轨迹实验模块和本机音频读取依赖，建议先把外部路径解析成绝对路径。

## 复现评测和试听包

已完成的结果见 [R4 对照报告](../../../docs/gates/cyber_r4/README.md)。下面命令用于研发复核，日常试读无需执行。它们使用工作区现有的 [R3 校准数据](../cyber_r3/README.md)、本地模型缓存和三个独立的依赖目录。ASR 复现需要 CUDA。没有自动下载步骤。

```powershell
& $py -B -m tools.naturalness.cyber_r4.run render
& $py -B -m tools.naturalness.cyber_r4.run score
& $py -B -m tools.naturalness.cyber_r4.run extended
& $py -B -m tools.naturalness.cyber_r4.run release
```

- `render` 调用公开入口，生成三种原生读法、四声线 R4、新句与生活片段的 v4。其余 v4 同种子基线和 F5 存档取自 R3。基线也可以用 `clones --baselines` 在 R4 缓存中独立重做，报告固定引用 R3 的已有四组。
- `score` 分进程运行语音识别、声纹、音质及 Wav2Vec2。快速表在 `.cache/cyber_r4/preliminary`。原生单人朗读不计算克隆相似度。
- `extended` 在 DEV10 与 ROOM24 上补齐物理测量和每条 5 次配对裁剪的 UTMOSv2。首次运行耗时较长，按录音哈希续算。
- `release` 检查清单、同句同种子、评测后端、声纹参照和哈希，写出报告数据、试听页、串联片段与双人样音，再逐个验证。项目根目录的上一级 `Downloads/PyBotTTS-R4-20261214` 保存交付文件。完整压缩包为 `PyBot-R4-Listening.zip`，解压后打开 `Start.html`。另有单文件的 `Listening-R4.html`，包含 280 条录音。
- `run all` 可依次执行四步。运行模块仅依赖该项目和工作区已有数据，不需要临时调参脚本。已有校准入口及模型依赖详见 R3 说明。

```powershell
& $py -B -m unittest tools.naturalness.cyber_r4.test_runtime
& $py -B -m unittest tools.naturalness.cyber_r4.test_desk
& $py -B -m tools.naturalness.cyber_r4.verify
```

桌面测试在 Windows 上创建隐藏 Tk 窗口并用模拟设备接收播放请求。它会真实合成、重播和导出测试文件。原生读法、输入保护、对读的静音及轮次、声纹建档、R4 控制轨迹和声门激励均有独立测试。
