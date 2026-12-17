# W79 文字合成与实验复现

在 PyBot-TTS 项目目录运行。使用原项目环境、编译扩展及既有数据。默认不启用本期发音控制。两条路径都只生成脉冲和噪声。导入时的可选 ONNX 警告来自已有的其他语言组件，本实验没有启用该路径。

```powershell
$python = "D:/Anaconda/python.exe"
$env:PYTHONPATH = "$PWD;$PWD/legacy;$(Split-Path -Parent $PWD)"
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$g = "tools.naturalness.segment_study"
```

## 从文字出发

直出只走 moving 与本期发音层，采用原标点时钟。下面的命令可复现合辑前的单段。第二条只增加第六个字韵母的有声时间，辅音和无声尾时长不变，最终按 5 ms 取整。

```powershell
& $python -B -m "$g.direct" "下一个字是天。" --clarity read --unit 6 --seed 7221
& $python -B -m "$g.direct" "下一个字是天。" --clarity read --unit 6 --seed 7221 --factor 1.36
```

表演入口沿用 [W73](../articulation_study/README.md) 的时长、读音、停顿、语调和发声规则。相同算法的结果还会受局部激励和房间处理影响，不能拿表演版去核对直出指纹。

```powershell
& $python -B -m "$g.speak" "[轻柔]别怕，[停顿 300ms][认真]等天亮了，[停顿 210ms]我来接你。" --clarity read --word-clock onset --strict
& $python -B -m "$g.speak" "[轻柔]你看，[停顿 245ms][字长 245ms]天快亮了。" --clarity core --word-clock onset --strict
& $python -B -m "$g.speak" "下一个字是[字调 2]天。" --clarity read --unit 6
```

省略参考时使用 Welt，传入一个或多个 `--reference` 本地 WAV 时按既有 R5.2 入口建声。省略文件名时在工作区 Downloads/PyBotTTS-Segments/renders 输出带指纹的 WAV 和同名 JSON。可显式传 `--out`、`--receipt`。两种入口都保留 `[读音 tian1]` 这类选音指令。直出不接受表演或停顿标记，以免被静默忽略。

| 指令 | 范围 |
|---|---|
| `--clarity off` | 不作本期改动 |
| `--clarity basic` | W71 follow 和条件式 d 闭塞释放，t 送气强度 .64 |
| `--clarity core` | 在 basic 上为有 W20 收声模型的 Welt 加保护 |
| `--clarity read` | 在 core 上给低于声线中心 .8 半音以上的一声加 .62 强度调节 |
| `--unit N` | 以发音单元从 1 数，可多次指定。未指定时用 t/d 加 ian/ie。指定其他字是探索用法 |
| `--factor 1.36` | 直出专用，显式改变所选韵母有声段倍率，默认 1 |
| `--motion --aspiration --stop --support --first` | 表演入口专用。每个参数都接受 0 到 1 的数值，分别覆盖预设 |

明确的字调指令优先。不要把同一字同时标为固定读音和固定字调。表演入口默认沿用同条件的固定时间轴及共享停顿。自动一声调节可能改变情绪或人物相似度。播报和演唱不能共用强制的一声读法。做乐谱实验应禁用自动抬调并单独传入音符。

## 复核已有记录

```powershell
& $python -B -m unittest "$g.test_study" -q
& $python -B -m "$g.recheck" index
& $python -B -m "$g.recheck" all --workers 3
& $python -B -m "$g.archive" --check
& $python -B tools/naturalness/segment_study/verify_bundle.py ../Downloads/PyBotTTS-Segments/PyBotTTS-Segments-W79d.zip
```

`index` 检查实验锁、外部输入、缓存、合辑、单段和回执。需要 W73d 阶段与本地文件。单独的 `verify_bundle.py` 仅用 Python 标准库，读取同名 .zip.sha256 或显式的 `--sha256`，不解压也不加载项目。离线包是研究增量，未包含模型库、注册语料或建声 WAV。

`reports` 在既有锁下重算各汇总，部分步骤会重新分析 TRAIN。它对逐格实验使用已锁定的统计缓存，不能称为全部声学格子从头重算。`live` 从文字重建 material、low、studio 与 solos，包括控制、指纹和间隔核对。`all` 包含这两项。如果本地实验缓存另地恢复，`run` 按 recheck.ORDER 的顺序补不存在的文件，已有同名不同内容会报错。各方案、结果与锁文件见 [研究目录](../../../docs/segment_study/README.md)。不要在旧锁下修改实验代码或重新定义门槛。
