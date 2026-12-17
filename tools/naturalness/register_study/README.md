# 复核 Welt 阶段保存

[研究总览](../../../docs/register_study/README.md) · [试听顺序](../../../docs/register_study/listening.md) · [片段级索引](../../../docs/register_study/takes.csv) · [输入和版本](../../../docs/register_study/stage-w42a.json)

阶段停在 **S2 至 W42a**。原有 R5.2 代码和默认值保留。本目录为研究工具。所有实验使用本机数值声学控制和程序生成的脉冲、气流。合成过程会检查禁止加载的模型模块。运行时可能有日文预测器不可用的提示，当前实验只用普通话。不要为本期安装神经推理库。

## 在另一台机器只验包

主包名为 `PyBotTTS-Welt-W42a.zip`，旁边的 `.zip.sha256` 是整包摘要。包内的 `SHA256.txt` 逐项记录内容。保留原始 ZIP，先校验其 SHA-256 与另行保存的摘要，再在空目录恢复。不要覆盖已有改动。试听只需要包内的 `Downloads/PyBotTTS-Welt`。本期入口放在 `00-先读我.txt`。

[verify_bundle.py](verify_bundle.py) 只依赖 Python 标准库。它在内存中读主包及其内嵌的 P6、S1 原包，检查重复项、路径、摘要、听单与 24 位 PCM 长度和间隔，不提取或执行包内文件。在本仓库根目录，或将脚本路径改成可信副本的位置，执行

```powershell
$zip = "../Downloads/PyBotTTS-Welt/PyBotTTS-Welt-W42a.zip"
Get-FileHash -Algorithm SHA256 -LiteralPath $zip
python tools/naturalness/register_study/verify_bundle.py $zip
```

若没有外部摘要文件，使用 `--sha256` 传入独立保存的 64 位十六进制摘要。旧包保持原来目录，P6 内含 R5.2 研究副本和先前 C0 资料，S1 是补充。完整阅读跨期链接时在各自空目录核对旧包，按 P6、S1、本期的顺序在独立副本中合并同名顶层目录，并保留两份旧 ZIP。仅用主包无法替代原工程、底座和许可数据。

## 本机验证

以下以当前 Windows 工作区为例，先进入包含 `tools`、`docs` 的 PyBot-TTS 仓库根目录。原环境在 Windows 上使用 PowerShell 7。导出设置用于确定性复核，不修改系统配置。

```powershell
$repo = (Get-Location).Path
$workspace = Split-Path -Parent $repo
$env:PYTHONPATH = "$repo;$repo/legacy;$workspace"
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
$env:VECLIB_MAXIMUM_THREADS = "1"
$env:BLIS_NUM_THREADS = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$py = "D:/Anaconda/python.exe"
$pkg = "tools.naturalness.register_study"
& $py -B -m unittest discover -s tools/naturalness/register_study -t . -p "test_*.py"
& $py -B -m "$pkg.checkpoint"
& $py -B -m "$pkg.archive" --check
```

- [checkpoint.py](checkpoint.py) 核验输入、锁、试听、数值模型和当时工作区缓存清单。它只适用于本期保存时的工作区。新研究增加文件后，请用独立验包脚本验证历史快照。不要更新旧摘要来适应新工作区。
- [archive.py](archive.py) 的 `--check` 另按原路径逐个比对工作区文件。没有该参数时也不会覆盖已经存在的归档。历史内容变更后须以独立名称创建新阶段。
- [本地缓存清单](../../../docs/register_study/local-cache.sha256) 只记录本期缓存相对路径和哈希。忽略排版缓存与临时 PNG 预览。本期附带九个数值树和文档区十个数值拟合文件。逐帧分析、原生规划和逐句实验缓存保留在本机，未收入分发文件。重新生成所有统计需要原数据和相同依赖。部分锁绑定原始 NPZ 的逐字节摘要，重新打包即使数值相同也可能不通过。

## 复核每组试听

原始发布材料不会被下列检查覆盖。01–04 和 08–10 使用全句均方根匹配，其他主要对照用活动段均方根。34、35 另外要求目标后缀逐采样一致。

```powershell
$checks = "preview demonstrate oracle_audio rime_case release_audio timing_response motion_response breath_response continuity_response posture_audio spoken_audio hum_test context_pair performance_audio rank_audio pulse_audio falloff_audio interval_audio tian_audio level_audio".Split(" ")
foreach ($item in $checks) {
    $flag = if ($item -eq "hum_test") { "check" } else { "--check" }
    & $py -B -m "$pkg.$item" $flag
    if ($LASTEXITCODE -ne 0) { throw "Failed $item" }
}
```

最近四项的重点入口如下。

- [W40](aspirate.py) 使用无周期声母口径，见 [49、50](tian_audio.py)。`aspiration_test report` 汇总已保存的 40 个 t 与开放实例。`dental_cache` 是早期序列化修正。
- [W41a](locations.py) 的 `report` 会重新合成局部反向移植并重算“了”的文字对照。录音只用于测量。
- [W41b–e](workform.py) 的 `work_fit report` 重算线性模型及六折检查，`work_probe report` 汇总七句重合成。`level_fit check --workers 3` 用已保存模型重算三位说话人。随后 `level_probe report` 和 [51 试听](level_audio.py) 可检查最终曲线。
- [W42a](ridge_study.py) 的 `verify` 复核输入，`report` 从 43 条缓存重建表，`run --workers 5` 只补缺失的本期案例。不要为了重跑而清空旧缓存。结果的三种种子共用声门脉冲，单独重生气流。

## 复用纯文字入口

[四句新文稿](scripts.py) 经 R5.2 生成文字控制，[rank_audio.py](rank_audio.py) 把同一份控制送到 R5.2、W28、W29。可在本机 Python 中按下例得到三个新合成的 24 kHz 单声道数组。仅依赖已有语音系统、数值建档及模型。没有任何本次输入句的参考音频参数。

```python
from tools.naturalness.register_study import scripts, rank_audio

seed = 2478
c, words, spans = scripts.from_text("有些事，等我们回到车上再说吧。", seed)
waves, details = rank_audio.generate(c, seed, words, spans)
r52, w28, w29 = waves
```

新句示例的已缓存复核用 `rank_audio --check`。不要用 [realign.py](realign.py)、[work_probe.py](work_probe.py)、[level_probe.py](level_probe.py) 作为纯文字接口，它们的诊断需要同句参数。

## 明天从哪里继续

[研究交接](../../../docs/register_study/ridges.md)列出了待证伪的假设。首个动作是在纯文字同一时钟拆分原有气流调整。[ridges.py](ridges.py) 中的 `bases` 已能复原 W28 和去除附加扩散的 dry，`replace_air` 保持脉冲不变。封存分支 `validation` 只核验过输入，还没有运行评测。Welt 12 条、两组其他说话人 12 与 8 条、另 8 条长句留待整个候选方案冻结后使用。

## 封包前的复核记录

2026 年 12 月 16 日在上列环境完成下列检查。

| 检查 | 结果 |
|---|---|
| unittest | 33 项通过，含过线积分、功率约束、路径积分、验包篡改与缺项检查 |
| Ruff 和 Black 只读格式检查 | 238 个 Python 文件通过 |
| 20 组发布检查 | 51 个 WAV 全部通过，158 段，共 14,253,768 个采样点，含比较间隔 |
| 原文重新规划 | 直接调用上面的 `scripts.from_text`，39 的三段结果在匹配增益前分别与发布时的 PCM 指纹一致 |
| W41a、W41d 与 W42a | 局部诊断重算、九个树模型的开放探查重算、43 句的三种气流汇总复算均通过 |
| 历史约束 | 82 份实验锁、1,172 个不同输入、3,304 个本地缓存项目均有校验记录 |

这份记录没有声称重新训练过所有历史模型或重新跑过 R5.2 的外部评分器。R5.2 历史证据由 P6 原包保留。
