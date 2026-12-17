# SV1–SV9 声线评测复核指南

[总报告](../../../docs/similarity_study/README.md) · [W80–W85b 的复现](../coda_study/README.md) · [上一版开发门禁](../../../docs/gates/cyber_r52/README.md)

以下以原有项目环境和缓存为前提。生成、评分、报告三个步骤分离。评分仅处理已完成并通过指纹核验的成品和真人验证录音。当前研究入口沿用 W79d，旧版默认值未改。连读、表演、移调和参数互换仍为纯文字与确定性的非神经声学控制。禁止根据神经分数替换生成样本、参考录音或种子。

## 只想看结果或检查压缩包

解压到新目录后，在根目录打开 Downloads/PyBotTTS-Similarity/声线评测.html。页面只用本地样式、表格和音频，无在线依赖。听完之前先别看答案清单。ZIP 内的两份阶段清单对应 W85b 与 SV9。先用独立保存的 SHA-256 核对 ZIP，再对内容作检查。以下两个命令分别适合原工作区和解压后的根目录。

```powershell
# 在原工作区 PyBot-TTS
$python = "D:/Anaconda/python.exe"
$archive = "../Downloads/PyBotTTS-Similarity/PyBotTTS-W85b-SV9.zip"
Get-FileHash -Algorithm SHA256 -LiteralPath $archive
& $python -B tools/naturalness/similarity_study/verify_bundle.py $archive
# 如果已切换到包的解压根目录，则用下行
# & $python -B verify_bundle.py
```

压缩包是增量研究记录，支持离线查看和听音。复算依赖外部的原工程、历史阶段和本机缓存。没有提交或上传语料、原始参考、下载音频、网页、模型、向量或沙盒外个人文件。开发台词、授权反馈、合成试听和对应版本答案只供本地复核。

## 原工作区

从 PyBot-TTS 目录启动。合成环境沿用无神经推理的项目路径。离线读数用单独子进程引入既有的 pybot-eval-site。不要把评测依赖加入合成进程。使用 Windows 的本地 Python、既有扩展、模型缓存和历史版本。环境哈希与校验入口见 [judge-lock.json](../../../docs/similarity_study/judge-lock.json) 及[说明](../../../docs/similarity_study/judge-protocol.md)。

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
$sv = "tools.naturalness.similarity_study"
function Invoke-VoiceCheck {
    param([Parameter(Mandatory)][string]$Module,[string[]]$Parameters)
    & $python -B -c "import sys; from tools.naturalness.cyber_r5.run import invoke; invoke('check', sys.argv[1], *sys.argv[2:])" "$sv.$Module" @Parameters
    if ($LASTEXITCODE -ne 0) { throw $Module }
}
```

## 核验现存结果

```powershell
& $python -B -m unittest "$sv.test_stats" "$sv.test_panels" "$sv.test_supplement" "$sv.test_holdout" "$sv.test_parts" "$sv.test_bands" "tools.naturalness.coda_study.test_factor"
foreach ($item in @("synthesis","context","resume","blind","crossing","holdout","enrollment","components","bands")) {
    & $python -B -m "$sv.$item" verify
    if ($LASTEXITCODE -ne 0) { throw $item }
}
Invoke-VoiceCheck -Module judge -Parameters @("verify","--panels","main","contexts","bank")
foreach ($item in @("crosscheck","wiki_check","enroll_check","part_check","band_check")) {
    Invoke-VoiceCheck -Module $item -Parameters @("verify")
}
foreach ($item in @("report","profiles","viz","audit","bundle")) {
    & $python -B -m "$sv.$item" verify
    if ($LASTEXITCODE -ne 0) { throw $item }
}
```

audit 复读登记锁的输入、评测向量文件、转写、WAV、历史比对和表格。它独立计算主要余弦、异句对的均值、标准差和低分尾部，检查候选排序、链接、前序包与汇总是否一致。verify 不重新做神经推理。bundle verify 会重建临时 ZIP 并要求与留存 ZIP 一致。若只有 ZIP，可独立使用包内 verify_bundle.py，不要求原有缓存。

## 在另一个已还原前序资料的实验副本重算

先恢复上一阶段项目、相同版本生成器和依赖，具备 W84a 的 27 条对照、历史 F5、旧回执、源索引与本人建声参考。不要把空目录解压的研究包当作可独立生成的应用。保留协议和脚本，在没有同名已完成测量的研究副本创建新登记。旧登记带时间与内容摘要，不能在旧结果上重新登记。只要更换输入，原有版本的检查就会失败。读数程序对相同输出复核，对不同内容拒绝覆盖。以下每行内按顺序执行。模块均可用 `& $python -B -m "$sv.模块名" 参数` 启动。标有“评分环境”的模块用上方 Invoke-VoiceCheck。

| 步骤 | 模块与子命令 |
|---|---|
| SV1 | synthesis record、run --workers 4、verify。registry main。blind publish、verify |
| SV2 | bank record 后用 resume record、finish --workers 4、verify。finish 直接建立 bank-stimuli，无需再执行 registry bank |
| SV3 | context record、run --workers 3、verify。registry contexts |
| SV4 | acoustic 分别传 main、contexts、bank。评分环境 judge record，然后 judge run --panels main contexts bank 和同参数 verify |
| 基础汇总 | 评分环境 observations 分别传 main、contexts、bank，普通环境 collect 依次传相同三组。评分环境 phonetics main、phonetics bank。普通环境 balanced、independence、detail |
| SV5 | crossing record、run --workers 3、verify、acoustics。评分环境 crosscheck record、run、verify，再执行 cross_export。普通环境 cross_results |
| SV6 | holdout record、run、verify。评分环境 wiki_check record、run、verify。普通环境 wiki_results 分别传 main、contexts、crossing |
| SV7 | enrollment record、run --workers 4、verify、acoustics。评分环境 enroll_check record、run、verify、write。普通环境 enroll_results、pcm_check |
| SV8 | components record、run --workers 3、verify、acoustics。评分环境 part_check record、run、verify、write。普通环境 part_results |
| SV9 | bands record、run --workers 2、verify、acoustics。评分环境 band_check record、run、verify、write。普通环境 band_results |
| 报告 | report write、profiles write。总报告和研究解读含人工撰写段落，需与计算表对照。报告入口、下载版和所有本地链接就绪后再做 viz write、audit write、bundle build |

- 最初 bank run 的两个分片会在含「哎唷」的同一句中止。[续算说明](../../../docs/similarity_study/resume-protocol.md)记录了为何保留全部 F5 及四个本地缺项。resume 复用 bank.render 的原种子和输出。原始 bank.run 及 registry bank 无法直接代表完成后的材料。
- SV5 导出需用 [cross_export](../../../docs/similarity_study/cross-export.md) 做清单名映射。后续组的适配器仅在其进程内映射新清单和输出路径，核验版本和依赖。
- SV6 的本机缓存位于上级 .cache/similarity_study/wiki。原网页为 huo.html、zhuang.html、zhuang-audio.html。原录音名为 huo-编号.mp3 和 zhuang-编号.ogg，整数清单及来源在 holdout.py 和[留样清单](../../../docs/similarity_study/holdout.json)。公开版本更新可能改变内容，按原始字节校验，不用相同标题自动替换。原台词与录音不进入压缩包。
- 每组 run 先固定指定素材，verify 核验完整性，按内容地址复用判分，新的评测先生成再打分。各评分组为 pair、wavlm、cer。可分组跑，同一批文件不得并发写两次。SV8、SV9 在相应前一阶段同名评分组已封存后才能处理该组，write 要等前一阶段的整套逐条结果。
- SV 编号只表示本地研究顺序。此前的模型和软件版本仅描述复算环境。程序使用的纯文字和合成器参数不接触独立评测音频。原料和旧音频的指纹检查不属于合成输入。
