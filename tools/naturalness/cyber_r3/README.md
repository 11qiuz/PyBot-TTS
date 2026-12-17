# CyberLarynx R3 离线评测

这组工具用于检查自动自然度评分是否仍有区分度，并把内容错误定位到 v4 的不同阶段。合成路径独立于离线模型。所有评分都使用四位开发说话人和已公开给研发的文本。默认输出在两个仓库上一级的 `.cache/cyber_r3`。参见[实验方案](PROTOCOL.md)和[结果说明](../../../docs/gates/cyber_r3/README.md)。

## 在当前工作区复算

从 PyBot-TTS 目录执行。第一条只测合成数据构造和统计逻辑。第二条校验现有 WAV、输入哈希、评分缓存、文本和版本对应关系，然后重算汇总。不会启动神经模型。

```powershell
D:\Anaconda\python.exe -B -m unittest tools.naturalness.cyber_r3.test_calibration
pwsh -NoProfile -File .\tools\naturalness\cyber_r3\run_local.ps1 -Mode Verify
```

检查结果在 `candidate_metrics_audit.json`、`candidate_metrics_audit.csv`、`development_summary.json` 和 `development.csv`。这些文件记录的是一次研究运行。脚本不会更新 Git 内的结果副本或 Downloads 中的盲听页。

## 从存档恢复

脚本的 `-Scratch` 指向同时包含 `swarm_r3_metrics/wavs` 与 `swarm_verify/baselines` 的原始实验目录。只读取存档，不执行其中的 Gemini 脚本。下面示例使用另一个输出目录，避免覆盖已经完成的实验。

```powershell
pwsh -NoProfile -File .\tools\naturalness\cyber_r3\run_local.ps1 -Mode All -Scratch $scratch -OutputDirectory ..\.cache\cyber_r3_reproduction
```

- `Calibration` 建立 13 组清单、提取特征、计算 MOS 和识别声纹分数、拟合参考分布并筛选指标。清单已存在时复用，逐条缓存按输入哈希和格式版本校验。
- `Development` 需要已有校准缓存。在另外两组文本上复核版本排名，保存中间控制和重合成基线，渲染干预，计算内容、声纹和 Wav2Vec2 第 2 层距离，生成 `listen.html`。指定 `-ListenArm` 可以修改第四组盲听对照。
- `Probe` 在前两步完成后，用 NEW24 新编文本复核 v4 和固定的 HalfMotion。独立报告为 `new24_summary.json`。已有这份文件时，`Verify` 也会复核它。
- `All` 顺序执行三部分。单进程串行运行可能花费较长时间。分组并发可以加快计算。更换模型、采样逻辑或依赖版本后应使用新目录，以免跨环境复用分数。
- 盲听 HTML 内嵌四位说话人的开发音频，结果存储在本机。点击“导出 JSON”保存作答。请勿把该文件当作可随意公开的静态页面。

## 环境与边界

- 本机使用 Python 3.13.9。纯合成进程先加载主环境的 NumPy 2.3.5 和 SciPy 1.16.3。避免把评测目录放在合成进程的 PYTHONPATH 前面，那里有其他版本的数值库。脚本在渲染结束时检查神经推理包和 pyworld 是否误加载。
- 既有 v4 初始化仍依赖 Git 忽略的 `exp_20_pybot_larynx/samples/zh_nat_p9/trajectory/exp*.py`、相邻的 pybot_singer、说话人训练素材和本机参数库。新检出的仓库不含这些依赖。已有实验路径中也有硬编码盘符。
- 评测目录为工作区下 `.venvs/pybot-ruler-site`、`.venvs/pybot-eval-site`、`.venvs/pybot-tools-site`。使用本机缓存的 Wav2Vec2-base、Whisper large-v3-turbo、ECAPA、CAM++、UTMOSv2、DistillMOS、DNSMOS。Whisper 特征为 CUDA float16，识别使用 CUDA int8_float16，CPU PyTorch 2.15.0，Transformers 5.26.0，CTranslate2 4.9.1，faster-whisper 1.2.1，pyworld 0.3.5。
- 模型、录音、评分缓存和盲听音频均不放入 Git。原始 F5 开发清单仍需放在 `.cache/cloud_out/p9_f5_targets/manifest.json`。所有辅助脚本默认只用本地模型。
- 复算脚本会更新机器上的结果文件。发布前应对照 `source_verification.json` 的源代码哈希、`replay_*.json` 的波形相关系数、`checks/*.json` 的识别后端和参考音频哈希。听感、清晰度、音色相似度需分别判断。

## 文件用途

| 模块 | 工作 |
| --- | --- |
| `common`、`anchors` | 验证输入，取得真实规划路径中的源控制，构造同句后处理对照 |
| `collect`、`physics` | 提取编码器特征、随机裁剪分数和物理诊断量 |
| `distribution`、`analyse` | 拟合参考分布，进行候选筛选与配对分析 |
| `checks`、`replicate` | 识别和声纹复测，复核其他开发文本 |
| `stages`、`trial` | 将同一条规划结果的中间控制独立渲染，进行离线消融 |
| `probe` | 在新编文本上做固定参数对照，提供在同一条控制上分别生成 v4 和 HalfMotion 的 `render_pair` |
| `robustness`、`evidence` | 排除单个文本和说话人、等量抽样，汇总配对证据 |
| `ballot` | 从同句 WAV 生成无网络请求的匿名 A/B 比较 |

## 在本机试听自选句子

下例从项目根目录运行。使用本机纯合成 Python，路径设置沿用 `run_local.ps1` 中的 `$basePaths`。运行期间会在当前进程短暂观察转换和变速函数，应在独立、单线程的离线进程中使用。保持 WebUI 和线上服务分离。

```python
from pathlib import Path
from pybot_cyber_larynx import CyberLarynxStudio
from tools.naturalness.cyber_r3.probe import render_pair

studio = CyberLarynxStudio()
voice = studio.enroll_dev("welt")
v4, half = render_pair(studio, voice, "我把书放在靠窗的桌上了。", 0)
import soundfile as sf

output = Path("../.cache/cyber_r3/demo")
output.mkdir(parents=True, exist_ok=True)
for stem, waveform in (("v4", v4), ("half_motion", half)):
    sf.write(output / f"{stem}.wav", waveform, 24000, subtype="PCM_24")
```
