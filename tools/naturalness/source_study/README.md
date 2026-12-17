# W53–W61c　实验与纯文字入口

使用项目现有的本地环境、声学底座和 W51 权重。Welt 的控制取自普通话文字规划。其他声音从用户指定的本地 WAV 做一次非神经建档。合成器不输入录音波形、录音残差或录音的逐帧相位。实验中的同句 C0 分析和纯文字入口分开。标注句与独立文本也分开记。参考文件不会发往外部。

## 立即使用

从 Windows PowerShell 进入项目子目录。以下环境变量仅作用于当前进程。示例机用 Anaconda 的 Python 3.13。

```powershell
Set-Location -LiteralPath 'D:/ZaWu/PyBotTTS/PyBot-TTS'
$here = (Get-Location).Path
$python = 'D:/Anaconda/python.exe'
$env:PYTHONPATH = "$here;$here/legacy;$(Split-Path $here -Parent)"
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$study = 'tools.naturalness.source_study'
$script = '[低落，轻微]我还以为，[停顿 415ms][时长 470ms]**再也**[/时长][时长 930ms]见不到你了[/时长]。[停顿 625ms][松口气]还好，[停顿 310ms][逐渐转为含笑]你*回来*了。'
& $python -B -m "$study.take" $script --strict --accent protected --receipt ../Downloads/my-reading.json --out ../Downloads/my-reading.wav
```

改成单句安抚或换声线。已有的不同文件不会被覆盖。省略 `--out` 时默认按合成摘要命名，省略 `--receipt` 时不保存时间回执。

```powershell
& $python -B -m "$study.take" '[安抚]别担心。[停顿 425ms]雨已经停了。' --reference "$HOME/Music/clonewav/藿藿1.wav"
& $python -B -m "$study.take" '你听，雨已经停了。再过一会儿，我们就能看见星星了。' --amount 0 --timing native
```

第二条复现 W51 合成示例，摘要从 45b2a2884ab7 开始。可重复提供 `--reference`，同一次建档使用同一说话人。固定 6391 即可。当前环境启动时可能提示日语可选的 ONNX 预测未启用，这些研究不需要它。

### 控制

- 可写 `[安抚]`、`[提醒，轻声]`、`[低落]`、`[松口气]`、`[逐渐转为含笑]` 等，`[/]` 恢复上一层。单星号、双星号分别标普通和强重音。普通话入口目前只接受汉字、逐位数字、支持的标点和标签。真正的耳语、口吃、独立笑声等在此明确拒绝。
- `--amount` 是 0 到 1.5 的表演强度。0 关闭表演，时间指令仍生效。`--accent full` 默认沿用 W56，`--accent protected` 可启用 W59 的高音重读和短轻声处理。
- `--timing shared` 默认让同一标点使用同一套停顿。`--timing native` 保留规划时钟，手写间隔总是优先。`[停顿 320ms]`、`[pause=0.52s]` 等可用小数，取最近样本。无单位的数字表示秒。在句子内部没有标点处加停顿会补逗号并重做发音，其他发音可能被带动。严格模式 `--strict` 拒绝短于受保护弱音的要求。常规模式保留弱音并报告实际值。
- `[字长 175ms]一` 包含声母，`[韵长 155ms]班` 只指韵母。`[时长 575ms]第一班[/时长]` 约束连续整段，多字内部由系统分配。时长须为 5 ms 的整数倍且不跨标点。不能嵌套。标记过短或过长将报错，不裁切辅音。
- `--address event` 默认使局部时值修改尽量不影响后面的发声。`--address serial` 恢复 W60 顺序驱动。只有明确修改时长才需要使用 W61 的发声算法。停顿编辑保持其他样本不变，词长编辑只保证选区外的实值控制不变。
- 回执所有发音和停顿的起止位置均为 24 kHz 输出的样本偏移，左端计入，右端不含。字序从 1 开始。回执附种子、音色来源指纹、预期和实际停顿、时长分配及最终 WAV 摘要。

### 多次发声

```python
from tools.naturalness.source_study.take import Actor

speaker = Actor()
first = speaker.speak("[轻声]等一下。")
reply = speaker.speak("[试探，轻柔]你决定了吗？", state=first.state)
reply.save("../Downloads/reply.wav", "../Downloads/reply.json")
```

传入上一句状态会改变下一句的戏剧意图。复现独立单句请省略状态。第二次使用同一实例可以避免重复建档。此入口属于研究分支，没有替换默认产品。

## 核对实验

```powershell
& $python -B -m unittest discover -s tools/naturalness/source_study -t . -p 'test_*.py'
& $python -B -m "$study.recheck" index
& $python -B -m "$study.recheck" all
& $python -B -m "$study.archive" --check
& $python -B tools/naturalness/source_study/verify_bundle.py ../Downloads/PyBotTTS-Welt-Source/PyBotTTS-Welt-W61c.zip
```

`index` 核对输入、缓存和成品。 `reports` 从逐句记录重算汇总，并复核文字控制、雨句和“上”的诊断。`render` 重建试听并验证指纹。`all` 两项都跑。部分全量诊断仅复算已保存的逐句记录，不自动清理缓存重做。重复实验请选择新目录或新实验名，保留已锁定版本。单个实验模块使用 `verify` 检查输入，`report` 检查输出。W55b 的 rain 只用 verify，完整统计已由 rain_check 接替。现场复核需要本机依赖、旧底座、旧试听、用户的本地建档素材、相应缓存和锁定的离线 Praat。最后一条独立校验只需 Python 标准库。

[研究结果](../../../docs/source_study/README.md)　[试听索引](../../../docs/source_study/listening.md)
