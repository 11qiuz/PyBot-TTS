# 复核与合成

[研究总览](../../../docs/c0_prediction/README.md) · [前期工具](../c0_dynamics/README.md) · [R5.2](../cyber_r52/README.md)

独立研究脚本。沿用工作区中的 R5.2、pybot_singer 和原数据。正式朗读器和默认声线没有改变。用 Python 3.13.9、NumPy 2.3.5、SciPy 1.16.3、scikit-learn 1.7.2 做了本机实验，拟合后的树导出为纯数值数组。推理无须加载 scikit-learn 的模型对象。研究程序禁止加载神经声码器或评分器，数值模型不使用 pickle。

## 用自己的文字比较

从 PyBot-TTS 仓库根目录进入 PowerShell。此处把数值库的线程限制为 1，避免每个进程再启动一批线程。替换最后一行的文字和文件名即可。第一次启动需要读取原有语音库，研究版还包含逐句迭代求解。请给尚不存在的输出路径。

```powershell
$repo = (Get-Location).Path
$workspace = Split-Path -Parent $repo
$env:PYTHONPATH = "$repo;$repo/legacy;$workspace"
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$py = "D:/Anaconda/python.exe"
$pkg = "tools.naturalness.c0_prediction"
& $py -B -m "$pkg.say" "我刚才想了想，咱们明天再出发吧。" --voice studio --mode compare -o "$workspace/Downloads/my-comparison.wav"
```

- 声音可选 studio、welt、sparkle、ssb0005、ssb0073。建议先用一条短句。compare 依次播放 R5.2 和 anchor，组内匹配均方根。base、local、anchor、joint 各输出一版，joint 用于诊断。
- [say.py](say.py) 使用 R5.2 的公开文字规划器。[synth.py](synth.py) 接收数值控制与随机种子，生成前按同一次原生合成校验 PCM。未从参考中读取波形来驱动研究发声器。内置克隆声线沿用已有的本机登记流程。
- 需要工作区中的数值模型。如果从阶段恢复包恢复，请在独立副本中保留 .cache/c0_prediction 的相对位置。用自己的文字只需推理模型和原语音系统，不需要重新构建 C0 评测库。

## 已有成果的校验

```powershell
& $py -B -m unittest discover -s tools/naturalness/c0_prediction -t . -p "test_*.py"
& $py -B -m "$pkg.charts" --check
& $py -B -m "$pkg.verify"
& $py -B -m "$pkg.archive" --check
```

[verify.py](verify.py) 从逐句表重新构造试验矩阵，检查每格每人每项读数、主对照分层重抽样区间、清单去重、方案指纹及数值校准。[audit_audio.py](audit_audio.py) 直接读取单声道 PCM24，核对未削波、段长、音量、静音、哈希及盲听顺序。校验程序需原数据与本地中间结果，尤其是旧 test 评测库。只有压缩包时可直接在独立目录比对包内 SHA256.txt。校验 zip 本身请与旁边的 .sha256 文件比对。

```powershell
& $py -B -m "$pkg.listen" --workers 2 --check
& $py -B -m "$pkg.blind" --check
```

这两条会重合成 15 个试听文件并比对 PCM，保留原有文件。若在独立副本中首次生成，去掉 --check。启动盲听生成器时会读取已登记的四个示例声音。

## 不依赖语料的完整性检查

只核对阶段包时，使用 [recovery.py](recovery.py) 即可。脚本只需要 Python 标准库，先检查包外散列，再流式读取每个成员，连同两个旧快照的清单一起核对，不解压或运行包内文件。若手上有另存的整包摘要，也可用 `--sha256` 指定。摘要和压缩包一起保存可以检测传输或磁盘损坏，不能证明未知来源的文件可信。

```powershell
$zip = "$workspace/Downloads/PyBotTTS-C0-Prediction/PyBotTTS-C0-Prediction.zip"
& $py -I -S -B "tools/naturalness/c0_prediction/recovery.py" $zip
```

本轮已按以下旧包的整包 SHA-256 重建并比对。这里列的是前两期的值。新联合包请看同名 .zip.sha256。

| 快照 | 文件数 | 整包 SHA-256 |
| --- | ---: | --- |
| C0 | 176 | `eef2e98d03b1413faf79e9bca61cac4afd235b9768d30332dc3d5b4ad6978872` |
| R5.2 | 572 | `60d68c046974d2608da908b3a608e90eb58f1cb7ccb7c4a6d951a9259ad8d890` |

## 从局部缓存重算

保留上轮 [C0 分析及 R5.2 数值控制](../c0_dynamics/README.md)。若缺失，请先按上轮说明重建旧 fit、pilot、test、restore 与 R5.2 开发控制等依赖。原始 TRAIN、R5.2 及拟合输入须在其原有许可范围内使用。恢复包不含这些数据。下列命令使用原实验的锁文件。不要移除锁重登记。脚本自动复用已经完整写入且版本匹配的逐句记录，完整重算应在独立副本从空的相应结果缓存开始。

```powershell
& $py -B -m "$pkg.corpus" verify
& $py -B -m "$pkg.extension" verify
foreach ($part in @("depth","controls","bridge")) {
    & $py -B -m "$pkg.corpus" $part --workers 4
}
foreach ($part in @("spread","follow")) {
    & $py -B -m "$pkg.extension" $part --workers 4
}
& $py -B -m "$pkg.labels" --workers 4
& $py -B -m "$pkg.depth" fit --workers 3
& $py -B -m "$pkg.moments" --workers 3
& $py -B -m "$pkg.atlas" --workers 3
& $py -B -m "$pkg.support" --workers 3
& $py -B -m "$pkg.cycle_labels" --workers 4
& $py -B -m "$pkg.cycle_fit" --workers 3
& $py -B -m "$pkg.depth_study" run --workers 5
& $py -B -m "$pkg.controls" run --workers 5
& $py -B -m "$pkg.interaction" --check
& $py -B -m "$pkg.transfer" run --workers 5
& $py -B -m "$pkg.bridge" run --workers 5
& $py -B -m "$pkg.support_text" run --workers 5
& $py -B -m "$pkg.spread" run --workers 5
& $py -B -m "$pkg.order_study" run --workers 5
& $py -B -m "$pkg.order_study" text --workers 5
& $py -B -m "$pkg.verify"
```

各组 --workers 均可改为较小值。run 会重新导出明细及汇总，report 只从完整中间记录重建表格。不同数值库或平台可能导致指纹或 PCM 改变。程序在版本不合时拒绝将它们混入此次记录。

## 从哪里读代码

| 问题 | 入口 |
| --- | --- |
| TRAIN 互斥与输入边界 | [清单](corpus.py)、[扩展](extension.py)、[观测](labels.py)、[登记](registry.py) |
| M 的可预测性 | [特征](features.py)、[数值树](trees.py)、[留人拟合](depth.py)、[干预](depth_study.py) |
| 物理边界和交互 | [矩混合](moments.py)、[16 格与分解](factorial.py)、[合成](controls.py)、[事后复核](interaction.py) |
| 文字迁移 | [合成器](synth.py)、[只供评测的库](atlas.py)、[迁移](transfer.py)、[原始新句](blind.py) |
| 音高证据 | [最近点投影](support.py)、[两种读数](pitch_readout.py)、[C0](bridge.py)、[文字](support_text.py) |
| 周期间离散度 | [分解](cycle_space.py)、[增益与导数](aperture_fit.py)、[分带核验](cycle_probe.py)、[实验](spread.py) |
| 单调重排 | [排序](ordering.py)、[两个面板](order_study.py) |

[archive.py](archive.py) 在内存中按前期文件重建原 C0 研究包，验证与前期保存的 SHA-256 相等，再连同本组文件打包。直接执行只在目标不存在时创建，已有包会按内容逐个比较。R5.2 前期源码和评测材料也按相同方式核对。两份原包内清单保存在合包的 snapshots 目录。
