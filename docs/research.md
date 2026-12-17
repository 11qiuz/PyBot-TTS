# 普通话合成与基础发声研究

2026 年 12 月 17 日 · R5.2、W79d、W80–W85b、SV1–SV10

[项目入口](../README.md) · [R5.2 正式评测](gates/cyber_r52/README.md) · [三声线评测](similarity_study/README.md) · [时机实验](timing_study/README.md) · [成品频谱配平](timing_study/physical.md)

## 读这轮结果之前

这个仓库同时保留多条路径。老版 WebUI 使用原有预设。R5.2 是独立普通话试读与评测入口。W79d 是用来比较身份的纯文字研究版本。W80–W85b 和 SV10 为诊断实验，未替换正式预设。几个版本的字错率不能混用。

合成限制为显式声学参数、传统统计方法与新生成的激励。不得回放原始波形、残差或逐帧相位。已知同句真人声学参数的 C0 实验用于检查表示和发声器的能力。纯文字试验不使用同句真人参数。F5-TTS 只取既有对照。声纹验证和识别模型在音频固定后离线运行，不在合成中使用，也不据此抽选候选。

## 与 R5.2 的同文对照

三人分别读相同的 162 句，每个版本每人 2,115 字。每人用 12 条建声以外的录音验证身份。下表报告 WavLM-large 对真人中心的平均余弦、同一版本 13,041 个跨句配对的平均余弦，以及 Whisper 规范化字错率。每列从 R5.2 到 W79d。余弦仅适合在相同模型与参考条件下比较。

| 声线 | 独立录音相似度 | 跨句相似度 | 字错率 |
|---|---|---|---|
| Welt | 0.472 → 0.556 | 0.741 → 0.740 | 8.75% → 10.97% |
| 藿藿 | 0.624 → 0.596 | 0.724 → 0.722 | 9.69% → 10.83% |
| 庄方宜 | 0.638 → 0.585 | 0.691 → 0.704 | 8.89% → 8.09% |

Welt 的身份接近程度在 ECAPA、CAM++ 和 WavLM 上都提高了，同时多出 47 次转写编辑。两位女声的 ECAPA 和 WavLM 反而降低。将这一结果用于新声线前还需独立验证。[与建声提示分开计算的读数](similarity_study/independent.md) · [成对变化](similarity_study/results/holdout-main-changes.csv)

另一批旧库中有 499 句同文 Welt。内置 W79d 对独立录音的 WavLM 为 0.570，F5 存档为 0.750。两者跨句相似度分别为 0.774 和 0.759。保持同一种音色不保证接近目标。内置声线和 F5 使用的参考量不同，另有共用提示来源的通用入口。旧库与训练索引有重合，按开发集解读。两位女声没有同文 F5 记录。[分组、缺项和已知限制](similarity_study/bank.md) · [逐组统计](similarity_study/results/bank-groups.csv)

## 按问题查实验

| 要查的现象 | 对照与边界 |
|---|---|
| C0 很好，为什么纯文字仍有距离 | [历史路线](c0_dynamics/history.md)、[错时与恢复](c0_dynamics/README.md)、[周期内变化预测](c0_prediction/README.md)、[可解目标与跨带误差](c0_solver/README.md)。比较不同参数表示所保留的信息和求解残差。 |
| 低男声是否只差低音 | [同参考互换](similarity_study/enrollment.md)、[五因素](similarity_study/components.md)、[分频与时间顺序](similarity_study/bands.md)。只换音区或低频解释不了内置与通用路径的差距。 |
| 为什么表演会听起来换人 | [表演强度](similarity_study/performance.md)与[双向移调](similarity_study/crossing.md)。分开讨论发声状态、强度、身份与带语境的意图。 |
| 字尾、字调和停顿如何控制 | [W80–W85b](coda_study/README.md)区分字内时长与显式停顿。换声线时保留已指定的时间指令。 |
| 声纹对哪些位置敏感 | [SV10](timing_study/README.md)在同一批 22 句中做已知破坏与复位。按 40 ms 窗把成品的整体谱形变化量配平后，六项平均差仍指向清浊段边缘更敏感。追加六项符号检验经 Holm 校正只有内置 CAM++ 低于 0.05。短窗差异仍在，不能据此判定正常发音的突变来源。[原对照统计](timing_study/results/effects.csv) · [追加配对统计](timing_study/results/physical-effects.csv) |

## 源码和本地材料的分界

- 从干净检出开始使用时，先看[项目首页](../README.md)的 WebUI 与 P8 用法。本次没有更改它的默认值。独立的 R4、R5、R5.2 和 W 系列需要原研究环境。直接在缺少材料的机器上启动可能会报告缺少模块或资源。
- [R5.1 冻结表](gates/cyber_r5/freeze.json)和 [R5.2 冻结表](gates/cyber_r52/freeze.json)列出参与验证的文件及指纹。需要仓库同级的独立 `pybot_singer/performance`、训练语料生成的轨迹库、短语库及授权参考。仓库保留 [P9 实验源码](../exp_20_pybot_larynx/samples/zh_nat_p9/trajectory/)，不分发这些库和录音。旧实验脚本中还保留原工作区的 Windows 路径，迁移到其他位置时需要另配路径。改动原文件会改变冻结校验值。
- 研究报告保留了本地实验记录的引用。指向 `Downloads`、`.cache`、本地清单和未公开中间表格的链接仅在原工作区可用。真人留样、试听包、答案、私人反馈、模型权重和声纹向量不随仓库分发。独立复算依赖原输入和缓存。
- 使用完整研究环境时，在仓库根目录运行 `python -B -m tools.naturalness.cyber_r52.freeze` 检查冻结输入，按[试读说明](../tools/naturalness/cyber_r52/README.md)运行。进一步的复算命令见[声线评测](../tools/naturalness/similarity_study/README.md)和[时机实验](../tools/naturalness/timing_study/README.md)。
- 当前优先研究普通话和基础发声。共用声源继续服务说话和歌唱。后续若改动共享层，按[小规模回归范围](coda_study/scope.md)检查中英混读、英语、日语和韩语。该轮实验未验证新架构的跨语种和歌唱效果。

## 先验证不需要录音的部分

从仓库根目录使用 Python 3.11 或更高版本。公开源码可以独立运行下面的 47 项测试，检查逐句配对、文本分组、统计分解、谱形距离和表格恢复。请安装 `requirements.txt` 中的运行库及 `soundfile`。这组测试不下载模型，也不读取私人录音。

```powershell
$env:PYTHONPATH = "$PWD;$PWD/legacy"
$sv = "tools.naturalness.similarity_study"
$timeStudy = "tools.naturalness.timing_study"
$publicTests = @(
    "$sv.test_stats", "$sv.test_panels", "$sv.test_supplement",
    "$sv.test_holdout", "$sv.test_parts", "$timeStudy.test_motion",
    "$timeStudy.test_effects", "$timeStudy.test_signal", "$timeStudy.test_aggregate"
)
python -B -m unittest @publicTests
```

已备好同级 `pybot_singer` 源码和研究依赖时，在同一 PowerShell 会话中还能运行下面的 10 项测试。这三个模块在导入时需要发声引擎。两部分合计 57 项，只验证程序行为，不代表从公开源码恢复了发声库或重跑了主观听评。

```powershell
$env:PYTHONPATH += ";$(Split-Path -Parent $PWD)"
python -B -m unittest tools.naturalness.coda_study.test_factor "$sv.test_bands" "$timeStudy.test_actual"
```
