# SV10　复核与恢复

[结论](../../../docs/timing_study/README.md) · [听评与分析登记](../../../docs/timing_study/listening-protocol.md) · [上轮复核](../similarity_study/README.md)

## 只用压缩包

使用单独留存的 SHA-256 校验 `PyBotTTS-W85b-SV10.zip`，解压到新目录。从解压根目录启动 Python 3.11 或更新版本。核验程序只用标准库、离线读取。先试听再看逐条件报告和答案。增量包包括上一轮的原始 383 个文件，新版校验器同时验证旧文件。旧的 verify_bundle.py 仍只验证 SV9，不能用于包含新增文件的 ZIP。

```powershell
python -I -B verify_timing.py
```

若保留原始工作区，切换到 PyBot-TTS 后，也可用工作区里的受信任脚本直接检查新 ZIP，再与独立保存的摘要核对。

```powershell
$python = "D:/Anaconda/python.exe"
$archive = "../Downloads/PyBotTTS-Timing/PyBotTTS-W85b-SV10.zip"
Get-FileHash -Algorithm SHA256 -LiteralPath $archive
& $python -I -B tools/naturalness/timing_study/verify_timing.py $archive
```

## 原工作区的复算

依赖原仓库、历史实验、声线建声资料、旧 SV9 包和本机离线缓存。只解压本地研究记录可以看表、听音和校验包。合成与评分用不同进程。评分环境完全沿用 SV9。生成器检查进程内没有引入神经依赖。合成的提示与诊断器见旧登记。评分对照只读这 24 条旧的 Welt 建声和独立录音的封存结果。下面的命令核对已有成品、指令、评分文件和报告。需要保留相同缓存。它们不会重新运行神经推理。

```powershell
$python = "D:/Anaconda/python.exe"
$env:PYTHONPATH = "$PWD;$PWD/legacy;$(Split-Path -Parent $PWD)"
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$t = "tools.naturalness.timing_study"
& $python -B -m unittest "$t.test_motion" "$t.test_effects" "$t.test_signal" "$t.test_actual" "$t.test_aggregate"
if ($LASTEXITCODE -ne 0) { throw "tests" }
foreach ($module in @("render","listening","waveform")) {
    & $python -B -m "$t.$module" verify
    if ($LASTEXITCODE -ne 0) { throw $module }
}
& $python -B -c "from tools.naturalness.cyber_r5.run import invoke; invoke('check','$t.score','verify'); invoke('check','$t.score','write')"
if ($LASTEXITCODE -ne 0) { throw "score" }
& $python -B -m "$t.aggregate"
if ($LASTEXITCODE -ne 0) { throw "effects" }
foreach ($module in @("tables","audit","actual")) {
    & $python -B -m "$t.$module" verify
    if ($LASTEXITCODE -ne 0) { throw $module }
}
& $python -B -m "$t.actual" acoustics --workers 2
if ($LASTEXITCODE -ne 0) { throw "calibrated acoustics" }
& $python -B -c "from tools.naturalness.cyber_r5.run import invoke; invoke('check','$t.physical_check','verify'); invoke('check','$t.physical_check','write')"
if ($LASTEXITCODE -ne 0) { throw "calibrated score" }
& $python -B -m "$t.physical_summary"
if ($LASTEXITCODE -ne 0) { throw "calibrated contrasts" }
foreach ($module in @("physical_audit","bundle")) {
    & $python -B -m "$t.$module" verify
    if ($LASTEXITCODE -ne 0) { throw $module }
}
```

## 在独立实验副本从输入重新生成

先在另一份工作副本恢复完整 SV9 与更早的输入、相同代码、流程和登记。不要在原工作区清理已完成的结果。研究路径在仓库上一级的 .cache/timing_study，公开摘要放在 docs/timing_study。文件只允许首次生成或与已存字节完全一致。上轮声纹包根据内容摘要复用。若输入、依赖、版本或文本不同，应另立实验，不能覆写旧结果。

| 环节 | 在上面的环境中调用 |
|---|---|
| 首次验证 | render probe 只对第一个文本检查端点和可逆性 |
| 合成与体检 | render record、run --workers 2、verify、acoustics --workers 2。对齐与倒序必须重建 SV9 的 88 个指纹 |
| 听评 | listening record、publish、verify。在任何新自动测量前固定试听。旧登记的源文件只曾含一个额外的未使用导入，原件和摘要保留在 docs/timing_study/attempts |
| 评分 | 用上方 invoke 入口运行 score record、run、verify、write。可分别用 run --groups pair、run --groups cer、run --groups wavlm 处理不同打分器，禁止并发写同组 |
| 成品复核 | waveform record、run、verify。独立于评分，只读原成品 |
| 主实验汇总 | aggregate、tables write、audit write |
| 追加配平 | 在主实验核验完成后运行 actual record、run --workers 3、verify、acoustics --workers 2。以纯文字成品的谱形差为目标，重新合成 44 个位置 |
| 追加评分 | 仍用 invoke 入口运行 physical_check record、run、verify、write。在原进程之外用上面的常规 Python 解释器运行 physical_summary 和 physical_audit write |
| 封存 | bundle check、bundle build、bundle verify。整包核验覆盖 19 组试听、完整前序清单和阶段快照 |

评分输入及统计脚本事先登记。原 effects 主程序的逐字节比对把 JSON 的键顺序当成 CSV 原列序，首轮汇总因此在计算前停止。两者包含同样的字段和值。请用 aggregate 入口恢复 score.write 的列序，严格要求原表逐字节匹配，随后调用登记的 effects.main。没有重排样本或调整单元格内容。评分脚本、原 CSV、JSON 和统计逻辑都保留。若绕开入口直接调用 effects，原先的保护性检查依然会拒绝列序不同的文件。

追加组的原 physical.setup 在复核声纹时少用了一个模型索引。评分本身按说话人、目标组、模型三个索引写入，原复核按两个索引查找，在统计计算前以 KeyError 停止。请用 physical_summary 入口。它在运行时逐字检查 setup 仅补回模型下标 m，保留 44 条原始结果、逐项余弦核对与原统计程序。physical_audit 再从声纹向量单独复算，校验器纳入两个程序摘要。

主报告中的解释为人工整理。tables 从结果表渲染，audit 独立重算留样余弦、跨句统计、匹配差和三因素贡献。三因素的复核用子集上的莫比乌斯反演分摊各阶交互，与全部替换顺序的平均贡献互校。两套载体共享 22 句，检验时不能当作两个独立语料库。

[成品配平](../../../docs/timing_study/physical.md)是在看到主实验结果后加做的验证。physical_audit 重新读取成品，用归一化功率比例的巴氏系数复算谱形距离。并从已封存的向量重建 12 条独立录音的中心，核对配对均值、符号和字错差。只在追加比较内作六项校正。统计的独立单位仍然是 22 个文本。
