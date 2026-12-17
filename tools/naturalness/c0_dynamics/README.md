# C0 参数与发声研究复核

[研究入口](../../../docs/c0_dynamics/README.md) · [阶段评测](../../../docs/gates/cyber_r52/README.md) · [R5.2 环境与复核](../cyber_r52/README.md)

研究代码位于 `tools/naturalness/c0_dynamics`。主实验文件都保留在项目内。无须把任何研究预设装入正式的 TTS。合成进程不加载神经模型。历史评分输入不用于拟合。所有 C0 生成均使用自主产生的激励。真人样本仅在分析、拟合统计和独立读出中使用。

## 环境

在 PyBot-TTS 根目录用 PowerShell。此机为 64 位 Anaconda Python 3.13.9、NumPy 2.3.5、SciPy 1.16.3、scikit-learn 1.7.2。统计树训练使用 scikit-learn，推断读出数值树。保持原文件字节和换行，避免自动格式化已登记文件。只读检查请用相同版本的环境，线性代数库和 CPU 差异可能造成低位数或哈希变化。

```powershell
$python = "D:\Anaconda\python.exe"
$repo = (Get-Location).Path
$root = Split-Path -Parent $repo
$env:PYTHONPATH = "$repo;$repo\legacy;$root"
$env:PYTHONUTF8 = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:BLIS_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
function Invoke-C0Study([string]$Module) {
    & $python -B -u -m "tools.naturalness.c0_dynamics.$Module" @args
    if ($LASTEXITCODE -ne 0) { throw "C0 study failed in $Module" }
}
& $python -B -m unittest discover -s tools/naturalness/c0_dynamics -t . -p "test_*.py"
```

同级目录需要 pybot_singer，以及原工作区内的 TRAIN 库与许可范围内的本地语音。[主清单](../../../docs/c0_dynamics/inventory.json)和[补充清单](../../../docs/c0_dynamics/additional.json)标识用到的数据，记录文本摘要和文件摘要，不附录音。文字迁移需要已有的 R5.2 开发合成和 `.cache/cyber_r52/mf`，仅用 dev10、fresh12 的 Narration 和 Calibrated。缺失时参照 R5.2 的合成说明，保留原清单与版本。研究侧不打开封存评测语音。

## 从原始条件重算

在独立副本中重算以保留原表。研究缓存位于仓库上级的 `.cache/c0_dynamics`。没有缓存时按下列顺序生成。已有缓存会复核代码版本、输入和分组，部分报告会覆盖同名结果。训练步骤可使用随研究存档保存的对应数值参数。旧的 `record` 入口用于第一次锁定方案，复算请保留原锁。它是本地哈希与时间记录，没有第三方时间戳认证。

```powershell
Invoke-C0Study corpus
Invoke-C0Study register
Invoke-C0Study additional verify
Invoke-C0Study control fit pilot test restore reserve --workers 4
Invoke-C0Study features --workers 3
Invoke-C0Study trials synth test --workers 4
Invoke-C0Study trials measure test --workers 3
Invoke-C0Study factor_report test
Invoke-C0Study power_study test --workers 4
Invoke-C0Study coordinates
Invoke-C0Study lag_filter
Invoke-C0Study coincidence --workers 3
Invoke-C0Study recovery restore --workers 4
Invoke-C0Study public Narration
Invoke-C0Study public Calibrated
Invoke-C0Study transfer run --workers 3
Invoke-C0Study coherence_study test --workers 4
Invoke-C0Study octave_study restore --workers 4
Invoke-C0Study moments reserve pilot --workers 4
Invoke-C0Study encoding fit pilot reserve --workers 4
Invoke-C0Study encoding pilot reserve --alternate --workers 4
Invoke-C0Study moment_fit
Invoke-C0Study moment_study reserve --workers 4
Invoke-C0Study domain_study run --workers 4
Invoke-C0Study audit --workers 4
Invoke-C0Study ap_features train --workers 4
Invoke-C0Study additional units --workers 4
Invoke-C0Study ap_features units --workers 4
Invoke-C0Study ap_study run --workers 4
Invoke-C0Study sweep train --workers 4
Invoke-C0Study additional sampling --workers 4
Invoke-C0Study sweep sampling --workers 4
Invoke-C0Study sweep_study run --workers 4
Invoke-C0Study source_code pilot --workers 4
Invoke-C0Study source_code fit --workers 4
Invoke-C0Study additional source --workers 4
Invoke-C0Study source_code source --workers 4
Invoke-C0Study source_study run --workers 4
Invoke-C0Study listen
Invoke-C0Study listen --check
```

`listen` 使用 pilot 和开发文字，仅输出新生成的声音。每组声音同长度、同一句，低电平的保持原样，其余向下衰减到相同 RMS，中间间隔 550 ms。只听声音无法得知哪些版本在分析时获得了同次发音的额外统计量，参见研究入口的对照顺序和本地 `manifest.json`。

## 最后一项、试听与恢复包

```powershell
Invoke-C0Study additional replicate --workers 4
Invoke-C0Study source_code replicate --workers 4
Invoke-C0Study pulse_study analyze --workers 4
Invoke-C0Study pulse_study run --workers 4
Invoke-C0Study pulse_listen
Invoke-C0Study pulse_listen --check
Invoke-C0Study verify
Invoke-C0Study archive --check
```

`verify` 核对 12 项本地登记、4 套拟合摘要、清单唯一性、各逐句表行数、后几组的均值及主对比、WAV 元数据和响度对齐。它不重跑全部合成。对试听文件做字节级再现还要运行两处 `--check`。`archive --check` 比较已有归档和工作区，如在独立位置首次生成则用 `Invoke-C0Study archive`。文件放在工作区上级 Downloads 下的 PyBotTTS-C0-Dynamics。归档内每项有 SHA-256，归档外另有整个包的 SHA-256。归档不含 TRAIN 波形、逐帧输入、参考相位、残差或第三方模型。研究恢复包须配合原项目及冻结的 R5.2 工作区使用。

最后一次新观测实验在 `pulse_study.py`。输入为原声学控制、每 10 ms 的 12 带功率和一二周期余弦矩，以及一个高频能量调制度。重新发声入口为 `gating.Synth.solve`。若要查真正的旧参数推断路径，从 `decoding.infer` 和 `domain_study.emissions` 开始。二者输入条件不同。
