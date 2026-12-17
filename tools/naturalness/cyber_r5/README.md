# PyBot R5.1 普通话试听与复现

双击 [run_r5.cmd](../../../run_r5.cmd) 合成自己的句子。已有音频可以用 [Start.html](../../../../Downloads/PyBotTTS-R5.1-20261215/Start.html) 离线试听。[评测报告](../../../docs/gates/cyber_r5/README.md) 与 [工作记录](../../../docs/cyber_r5_handoff_20261215.md) 单独保存。

## 先听一分钟

1. 在短篇里听《车票背面》，留意「别坐过站」前后的停顿。再听《留着呢》，比较父女两人的收尾。
2. 在「同句对照」选发声者和台词，点击版本即可从头播放。「F5 同文」有 4 位开发声线各 10 个句子。换到「原生朗读」可以比较 7 种读法，均来自同一套普通话发音数据。
3. 在「随机盲听」先听完 A、B 再投票，也可以选择「差不多」。只揭晓不计票，跳到下一组可以再回来。顺序和结果尽量保存在当前浏览器，页面会提示无法存储的情况。导出 JSON 只保存当前对照组合。完整包和精简包的记录相互独立。
4. 播放器没有联网接口。完整包依赖相邻的 `stories` 和 `takes` 文件夹。只带走试听材料时，解压 `PyBotTTS-R5.1-Listen.zip` 并打开其中的 `Start.html`。受限环境可直接播放 WAV。

短篇分别指定语速或选择开发声线，只在各句之间插入静音。对照录音保留原来的音量和首尾静音，长停顿可能暴露录音条件。请结合失败句判断，如「九百九十三万三千七百，八十三」。

## 生成自己的句子

| 用途 | 桌面选项 | Python 值 |
| --- | --- | --- |
| 带重音和轻声的单人普通话 | 日常口语 | `casual` |
| 轻声、清楚、明快、低声区 | 轻声叙述、清晰朗读、明快对话、低声区 | `soft`、`clear`、`lively`、`low` |
| 两人轮流接话 | 轮流对读，每行一句 | `exchange` 用于命令行 |
| 用已有声音读新文本 | 选择开发声线或参考 WAV，再选 R5.1 连贯语气 | `connected_speech` |
| 对照旧版克隆 | R5 自然语气、R4 清晰度优先、v4 相似度优先 | `natural_speech`、`clear_speech`、`max_likeness` |

连续生成两次后，可用「切换对照」往返试听，导出对应当前试听的版本。桌面预听使用临时 16 位 WAV，另存用浮点合成结果写 24 kHz、单声道、24 位 PCM。参考录音可选同一说话人清晰、少混响的 15 到 60 秒普通话，可多选。请使用获准使用的声音。首次载入发音库或建档会比再次生成慢。

在本机的 `D:\ZaWu\PyBotTTS\PyBot-TTS` 中运行以下命令。更换文件名可保留先前的输出。

```powershell
$python = "D:\Anaconda\python.exe"
& $python -B -m tools.naturalness.cyber_r5.say "你落[la4]在我这儿的伞，我找到了。" --style casual --rate 1.04 -o ..\Downloads\rain.wav
& $python -B -m tools.naturalness.cyber_r5.say "你听，楼上是不是有人在弹钢琴？" --dev-voice welt --preset connected_speech -o ..\Downloads\piano.wav
```

把 `--dev-voice welt` 换成 `--reference 参考.wav` 可用本地录音，多个文件重复指定该选项。原生朗读才使用自定义语速。单人原生朗读可以在一个汉字后标注拼音和声调数字，轻声用 5，ü 也可写作 v。标注只影响该处的词典读音，仍保留连读变调。方括号用于标音。克隆和轮流对读均不支持这一语法。固定评测使用原文，从未加标音。

```python
from pathlib import Path
from pybot_cyber_larynx import CyberLarynxStudio, SpokenVoice
from tools.naturalness.cyber_r4.say import write_wave
from tools.naturalness.cyber_r5 import readings

reader = SpokenVoice()
take = readings.read(reader, "我落[la4]下了一本书。", style="casual")
write_wave(Path("book.wav"), take.wav, take.sr)

studio = CyberLarynxStudio()
voice = studio.enroll_dev("welt")
take = studio.speak("你先坐，我去倒杯水。", voice=voice, preset="connected_speech")
print(take.meta["engine"], take.meta.get("fallback"))
write_wave(Path("water.wav"), take.wav, take.sr)
```

保持兼容的默认设置，原生 `SpokenVoice.speak` 为 `soft`，命令行克隆为 `natural_speech`，`CyberLarynxStudio.speak` 为 `max_likeness`。上述新路径需显式选择。参考参数太少或音节无法对齐时，克隆会在元数据和窗口提示中标明 R4 回退，合规评测会拒绝回退。

## 复现

本机已有 Anaconda、同级 `pybot_singer`、旧版普通话前端、TRAIN 数值库、开发声线和评分缓存。启动器优先使用 `PYBOT_PYTHON` 环境变量指定的解释器。独立试听包不需要这些依赖。合成进程只使用非神经方法，离线评分进程可以加载本地评测模型。

```powershell
& $python -B -m tools.naturalness.cyber_r5.freeze
& $python -B -m tools.naturalness.cyber_r5.run render
& $python -B -m tools.naturalness.cyber_r5.run score
& $python -B -m tools.naturalness.cyber_r5.run extended --workers 4
& $python -B -m tools.naturalness.cyber_r5.run report
& $python -B -m tools.naturalness.cyber_r5.stories
& $python -B -m tools.naturalness.cyber_r5.listening
& $python -B -m tools.naturalness.cyber_r5.listening --check
```

- `run all --workers 4` 包括从 render 到 report 的四步。先核查现有进程，避免并发写同一组。中断后可按阶段续跑，例如 `run extended --sets window36 --workers 4`。五次裁剪在同一进程内按固定种子顺序运行，按整组并行。常规复现不需要 `--force`。
- 旧 R4 与 F5 文件分别来自 `.cache/cyber_r4`、`.cache/cyber_r3`。R5 系列的接口输出和新增 R4 对照在 `.cache/cyber_r5/dec15`。完整报告需要全部组。`report --quick` 的预览只写入 `preliminary`，不能替代完整报告。
- `stories` 和 `listening` 默认写入工作区 `Downloads/PyBotTTS-R5.1-20261215`，二者支持传相同的 `--dest` 另存一份。`listening --check` 只核验现有首页、试听库、逐句时间点、原始 WAV、五段连播和精简压缩包。只改页面后可用 `listening --reuse` 复核音频并重建页面。
- `snapshot` 和 `session` 属于 12 月 14 日的历史试听，保留用于当时的工作记录。
- `python -B -m tools.naturalness.cyber_r5.bundle` 将本机源码和结果打包为 `PyBotTTS-R5.1-Sources.zip`，加 `--check` 只核对现有副本。恢复时先解压到单独目录，逐一比较后再取用。源代码副本依赖工作区已有模块、数值库和环境。独立试听只需精简包。

```powershell
& $python -B -m unittest discover -s tools/naturalness/cyber_r5 -t .
& $python -B -m unittest tools.naturalness.cyber_r4.test_runtime tools.naturalness.cyber_r4.test_desk
& $python -B -m unittest pybot_cyber_larynx.tests.test_cyber_larynx
node --test tools/naturalness/cyber_r5/test_player.cjs
```

桌面测试使用隐藏窗口和模拟播放设备，Node 测试使用内存中的音频事件。它们不检查扬声器，也不验证特定浏览器本地文件的媒体解码。
