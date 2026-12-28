# 声带工坊 · Windows x64

[下载免安装 ZIP](https://github.com/11qiuz/PyBot-TTS/releases/download/v2026.12.28/PyBot-VoiceStudio-Windows-x64.zip) · [发行页与校验值](https://github.com/11qiuz/PyBot-TTS/releases/tag/v2026.12.28) · [表演谱示例](example.json)

完整解压到可写目录，例如 D:\VoiceStudio。双击最外层的 **Start.cmd**，保留命令窗口。浏览器会打开本机页面，首次加载会生成一段试读。点播放，切换「原读」和「表演版」听区别。若页面没打开，请复制命令窗口显示的完整本机地址。结束时在命令窗口按 Ctrl+C。无需另装 Python、联网或独显。

## 试试自己的台词

1. 选择标准女声或男声，换成一两句普通话，点「合成语音」或按 Ctrl+Enter。每次最多 240 个字符。首次加载需要几秒。点字可跳转试听，F5 播放或暂停。
2. 拖动语速、音高和力度。选中台词中的连续汉字，点强调、放慢、上扬或收轻。也可指定词后停顿。点动作标签可移除它。改动台词会清除旧字位上的动作。
3. 重新合成后可切换原读与表演版。点击「下载 WAV」保存当前听到的版本。展开「编辑表演谱」可导入或保存 JSON。手动修改 JSON 后先点「应用」。
4. 语音为 24 kHz、24 位单声道。检查多音字、长数字、停顿和句尾，必要时换成实际念出的汉字或拆成短句。仅在已获授权的场合使用，公开时请标注为合成语音。

## 登记自己的五段录音

点击「登记声线」。使用本人或明确获授权的同一个人的五段清晰普通话，每段 1 至 20 秒、12 MiB 以内，8 至 96 kHz 单声道或双声道 PCM WAV。尽量选择发音丰富、环境一致、无配乐的片段。第一段用于估计音高和表达习惯。每行对应一段真实说出的原话。登记在本机 CPU 进行，先等它完成，再试读新句。

相同文件、文稿和顺序复用第一次登记的档案。只改名字不会重新建声。五段材料的覆盖有限，音色和字音不能保证。示例男女声来自本项目已发布的 P8 标准合成声，只用于上手。

本机页面只连接 127.0.0.1。登记过程中会在 workshop/profiles 下暂存录音，正常结束时清除工作目录。应用意外退出可能留下 draft- 开头的临时目录。正式档案包括个人声学控制，仍属个人资料。请勿转发使用过的整个目录。退出后可按 voice.json 中的名称确认并移除不再使用的个人子目录。备份或升级时单独保存 profiles 和自己导出的文件。

## 离线接口

在解压目录用 PowerShell 运行下面的命令。命令行默认在 workshop/output 下生成独立目录，包含 voice.wav、score.json 和 trace.json。可以用 --out 指定新位置。

~~~powershell
.\Start.cmd --voices
.\Start.cmd --voice alto --text "雨停了，我们去走走吧。"
.\Start.cmd --score .\workshop\example.json
.\Start.cmd --enroll .\my-five.json --name "我的声线"
~~~

登记清单为 UTF-8 JSON 数组，恰好五项。每项含 file 与 text，文件名相对清单所在目录。登记结果的 key 可用于 --voice。只打开自己信任的本地清单和声线目录。

表演谱含 voice 和 score。score.text 是台词，seed 是可选种子。rate 取 0.70 至 1.45，pitch 取正负 5 半音，gain_db 取正负 6 分贝。cues 数组每项用 word 指定连续汉字，重复时加从 1 开始的 occurrence。局部 pitch、gain_db 可填单值或起、中、末三点。stress 取 0 到 1。duration_ms 和 rate 二选一。pause_ms 取 0 或 35 至 1500。onsets 和 rests 用单字与出现序号指定局部试换字头和停顿留静，后者要求同一分段内有足够长的停顿。

## 版本范围

本版提供普通话双路发声与逐字表演。原读和表演版共用同一条声线。发声时使用短版公共发音表、个人参数、新生成的激励与数字信号处理，不加载神经网络权重，不回放参考录音。登记也使用便携表。研究环境的较大公共表会产生不同的发音细节，不能直接沿用其评测数字。需要旧版中英混读可下载 [P8](../portable/README.md)。

## 从源码构建

GitHub 自动生成的 Source code 档不含解释器与已编译的 DLL。使用 Windows x64、CPython 3.13 和 MinGW-w64。在源码根目录执行 python workshop/compile_dsp.py，然后按 [运行库脚本](prepare_runtime.py) 列出的 SHA-256 准备公开 P8 ZIP、zstandard 0.24.0 与 praat-parselmouth 0.4.7 的 CPython 3.13 Windows x64 wheel。运行 python workshop/prepare_runtime.py P8压缩包 wheel目录 runtime。可通过 workshop/Start.cmd 运行。第三方说明见 [NOTICE](NOTICE.md)。
