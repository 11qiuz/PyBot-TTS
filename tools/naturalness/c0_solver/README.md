# S1　已知解与跨带目标的求解核验

[补充结果](../../../docs/c0_solver/README.md) · [登记](../../../docs/c0_solver/solver-protocol.md) · [上阶段工作区与环境](../c0_prediction/README.md)

用上阶段的工作区、已许可的本地资源和 Python 环境。所有实验在单独目录运行，不改 R5.2、旧 C0 和 P1 至 P6 的输入或缓存。重算同次发音的评测需要 TRAIN 的原发音、旧控制与实测统计量。重算其中两份重合成试听也用到缓存的同次控制和实测统计量。只读自己的文字需要旧语音系统和 P1 至 P6 用到的推理数组。

## 用自己的句子对比

在 PyBot-TTS 仓库根目录打开 PowerShell。用本机实际的 Python 路径。给一个未使用的输出文件名。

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
$pkg = "tools.naturalness.c0_solver"
& $py -B -m "$pkg.compare" "我刚才想了想，咱们明天再出发吧。" --voice studio -o "$workspace/Downloads/solver-comparison.wav"
```

[compare.py](compare.py) 调用冻结的 R5.2 文字规划器和上一轮的数值预测。声音可选 studio、welt、sparkle、ssb0005、ssb0073。控制台报告各段的起始时间。三段共用同一份指令和同一个合成种子，按同一均方根电平导出，间隔 0.55 秒。求解要花一些时间，建议先听短句。

1. anchor 只校分带功率与高频调制，使用发声器本身的一周期、两周期目标。
2. pred_diag66 从旧参数预测所有目标，加上各带独立偏差的惩罚，最多迭代 66 步。
3. pred_rank66 和第二段用同样的预测、种子与步数，只改变频带间交叉项。

要听交叉项的作用，对比第 2 与第 3 段。第 1 与第 2 段同时换了多个因素。现阶段没有听评结论可支持替换预设。

## 复核当前工作区

```powershell
& $py -B -m unittest discover -s tools/naturalness/c0_solver -t . -p "test_*.py"
& $py -B -m "$pkg.study" verify
& $py -B -m "$pkg.audit"
& $py -B -m "$pkg.plots" --check
& $py -B -m "$pkg.diagnostics" --check
& $py -B -m "$pkg.listen" --check --workers 2
& $py -B -m "$pkg.archive" --check
```

- [corpus.py](corpus.py) 核对前一阶段的 ZIP、P6 指纹、S1 方案与源文件。S1 复用了原 follow 清单，不能视为全新测试集。
- [solver.py](solver.py) 构造平滑增益，复用原发声器，计算带间交叉项与解析梯度。相同配置下复现原第 22 步。可行解只作为正对照，求解初值与已知增益无关。
- [study.py](study.py) 生成 11 个自生目标条件和 22 个 C0 条件，按句配对汇总。合成接口只收旧指令、种子和实数统计量。真人录音用于计分。
- [audit.py](audit.py) 从明细独立重算主区间、每个说话人的均值、正对照误差、目标函数单调性和前期重叠读数。[plots.py](plots.py) 用结果表生成 SVG。[listen.py](listen.py) 重算五个试听文件并比对高精度 PCM。
- [diagnostics.py](diagnostics.py) 事后检查逐人去除的范围，并计算已知解和拟合解两者成本相等时的相对正则系数。此项不参与选参数。
- [archive.py](archive.py) 生成或核对增量包。归档前也会检查各段电平、间隔、长度和上一阶段 anchor 的输入散列。

## 从局部缓存重算

前提为已有 P6 的原工作区、代码和登记文件。先按[前期说明](../c0_prediction/README.md)准备 follow 的原控制、各带目标、留人预测与 P6 表。核对上阶段包位于 `Downloads/PyBotTTS-C0-Prediction/PyBotTTS-C0-Prediction.zip`。S1 的逐句缓存只存汇总数字。

```powershell
& $py -B -m "$pkg.study" run --workers 4
& $py -B -m "$pkg.audit"
& $py -B -m "$pkg.plots"
& $py -B -m "$pkg.diagnostics"
& $py -B -m "$pkg.listen" --workers 2
```

并行度可在 1 至 10 之间设置，这是复用的实验脚本所接受的范围。run 复核指纹，跳过已完整生成的逐句缓存，最后重新写出两组 CSV 和汇总。report 只从完整逐句缓存写出汇总。需要从头独立复现时，请在独立副本中保留原锁文件，并使用空的 .cache/c0_solver/trial。不要覆盖已有实验。

## 只检查文件完整性

[补充压缩包](../../../../Downloads/PyBotTTS-C0-Solver/PyBotTTS-C0-Solver.zip) 与 [SHA-256](../../../../Downloads/PyBotTTS-C0-Solver/PyBotTTS-C0-Solver.zip.sha256) 是增量文件。它们不包含前面的[联合包](../../../../Downloads/PyBotTTS-C0-Prediction/PyBotTTS-C0-Prediction.zip)。在没有语料或依赖的机器上，可以用下面的命令比对两个外部摘要。两个包都有各自的 SHA256.txt，分别解压到新目录后再核对。

```powershell
foreach ($stage in @("Prediction","Solver")) {
    $name = "PyBotTTS-C0-$stage"
    $file = "$workspace/Downloads/$name/$name.zip"
    $actual = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash
    $stamp = Get-Content -LiteralPath "$file.sha256" -Encoding ascii -Raw
    if ($actual -ne ($stamp -split "\s+")[0]) { throw "Digest mismatch $file" }
    Write-Output "$name  $actual"
}
```
