# 跨语种说话、日语插件与音色追上限 —— 实验进展报告

## P0 基线（M0）

本文记录 P0 阶段搭建的离线评测裁判、冻结跨语种评测集 `xling_v1.json`，以及现有三条合成管线在同语种、跨语种与语种切换点上的基线测量结果。

### 1. 评测环境与模型版本

- **合成环境（严守 0 MB 神经权重）**：`D:\Anaconda\python.exe -B`（Python `3.13.9`），运行时仅依赖 `numpy`、`scipy` 及仓库纯 DSP / 规则模块。经 AST 闭环测试 `test_runtime_has_no_neural_imports.py` 确认，生产入口与闭环均不导入 `torch`、`speechbrain`、`faster_whisper` 或 `tools/judge/`。
- **离线裁判环境（独立 `--target` 隔离目录）**：沿用 `D:\Anaconda\python.exe`（Python `3.13.9`），仅在裁判进程注入 `PYTHONPATH=D:\ZaWu\PyBotTTS\.venvs\pybot-eval-site`、`PYTHONNOUSERSITE=1`、`HF_HOME=D:\ZaWu\PyBotTTS\.cache\hf`、`HF_HUB_OFFLINE=1`。
  - *环境说明*：本机新建独立 Python 解释器（`conda create` / `python -m venv` / `uv venv`）均在导入 `_ssl`/`_ctypes` 时触发 Windows `0xC0000142` DLL 初始化失败，故改用可正常工作的宿主 `D:\Anaconda\python.exe` 配合仓库外 `--target` 隔离包目录，同时保持基础 `site-packages` 零污染（`find_spec("torch") is None`）。
- **裁判模型与参数**：
  - `torch==2.15.0+cpu`、`torchaudio==2.11.1+cpu`
  - **说话人相似度（ECAPA-TDNN）**：`speechbrain==1.1.2`，模型 `speechbrain/spkrec-ecapa-voxceleb`（192 维 L2 归一化嵌入余弦相似度；音频统一重采样至 16 kHz 单声道；计算条目与其本人注册集中心余弦时自动剔除条目自身）。
  - **语音识别（ASR）**：`faster-whisper==1.2.1`，模型 `large-v3-turbo`（CPU `int8`，`beam_size=5`，`vad_filter=False`；`zh` 设置简体提示词）。中文、日语及中英混排记字错率 **CER**，英文记词错率 **WER**。
  - **置信区间与追赶率**：所有聚合项均按条目做 2,000 次 bootstrap（`seed=2026`）给出 95% 区间；同说话人同语种同时存在 `base` 与 `c0` 时计算 $\text{gap\_closure} = (\text{sim}_{\text{synth}} - \text{sim}_{\text{base}}) / (\text{sim}_{\text{c0}} - \text{sim}_{\text{base}})$。

### 2. 冻结评测集概览（`xling_v1.json`）

- 清单文件：[xling_v1.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/eval_sets/xling_v1.json)
- SHA-256：`512c483d8120a768fb10060cc3a569f5b829aa5602b4a9a11b7069cc42ecdcf8`

| 目标 | 性别/特点 | 建档参考 | 留出真录 | 合成评测句 |
|---|---|---|---|---|
| `ascend_17` | 女（`192.7 Hz`，ASCEND） | 17 句纯中文（`45.31 s`） | 10 句 `zh` + 20 句 `en` | 10 句 `zh` + 20 句 `en`（对应真录文本） |
| `ascend_2` | 男（`110.4 Hz`，ASCEND） | 15 句纯中文（`45.26 s`） | 10 句 `zh` + 20 句 `en` | 10 句 `zh` + 20 句 `en`（对应真录文本） |
| `bdl` | 男（CMU-ARCTIC） | 12 句纯英文（`34.71 s`） | 28 句 `en` | 10 句采样 `en` + 10 句固定 `zh` |
| `rms` | 男（CMU-ARCTIC） | 12 句纯英文（`33.97 s`） | 28 句 `en` | 10 句采样 `en` + 10 句固定 `zh` |
| `sparkle` | 女（花火，6 句参考） | 6 句中文（`77.02 s`，剔除 79.12s 拼接预览） | 6 句留一法自比（无文本） | 10 句固定 `zh` + 10 句固定 `en` |
| `sf_seam` | 女（SF 双语底座） | 20 句 `sf_bilingual` heldout（`125.34 s`，≥2s） | 20 句 `mixed` | 30 句中英混排切换测试句 |

### 3. 主基线指标（目标 × 语种 × 管线）

全量合成共 `824` 条、`0` 错误；各管线中位 CPU RTF：`s13_native` **`0.0357`**、`s13_clone` **`0.0500`**、`webui_base` **`0.0536`**、`webui` **`0.0598`**、`c0` **`0.2059`**。

| 目标 | 语种 | 管线 | 样本数 `n` | ECAPA `spk_sim` 均值 [95% CI] | `gap_closure` [95% CI] | ASR 错率 [95% CI] |
|---|---|---|---:|---:|---:|---:|
| `ascend_17` | `zh` | `real` / `c0` | 10 / 10 | `0.7352` / `0.6274` | — | CER `0.104` / `0.116` |
| `ascend_17` | `zh` | `webui_base` / `s13_native` | 10 / 10 | `0.2098` / `0.1045` | — | CER `0.021` / `0.060` |
| `ascend_17` | `zh` | `webui` | 10 | `0.3049` `[0.284, 0.326]` | `0.228` `[0.184, 0.274]` | CER `0.027` `[0.000, 0.056]` |
| `ascend_17` | `zh` | `s13_clone` | 10 | **`0.3388`** `[0.307, 0.372]` | **`0.448`** `[0.401, 0.493]` | CER `0.107` `[0.045, 0.181]` |
| `ascend_17` | `en` | `real` / `c0` | 20 / 20 | `0.6463` / `0.5442` | — | WER `0.200` / `0.217` |
| `ascend_17` | `en` | `webui_base` / `s13_native` | 20 / 20 | `0.1394` / `0.1305` | — | WER `0.191` / `0.190` |
| `ascend_17` | `en` | `webui` | 20 | `0.2707` `[0.250, 0.292]` | `0.324` `[0.238, 0.404]` | WER `0.277` `[0.154, 0.415]` |
| `ascend_17` | `en` | `s13_clone` | 20 | **`0.2814`** `[0.261, 0.301]` | **`0.365`** `[0.302, 0.433]` | WER `0.329` `[0.185, 0.481]` |
| `ascend_2` | `zh` | `real` / `c0` | 10 / 10 | `0.6955` / `0.6644` | — | CER `0.096` / `0.106` |
| `ascend_2` | `zh` | `webui_base` / `s13_native` | 10 / 10 | `0.2067` / `0.1367` | — | CER `0.047` / `0.053` |
| `ascend_2` | `zh` | `webui` | 10 | **`0.3827`** `[0.354, 0.409]` | **`0.385`** `[0.310, 0.461]` | CER `0.137` `[0.067, 0.219]` |
| `ascend_2` | `zh` | `s13_clone` | 10 | `0.3388` `[0.306, 0.371]` | `0.383` `[0.324, 0.443]` | CER **`0.092`** `[0.036, 0.163]` |
| `ascend_2` | `en` | `real` / `c0` | 20 / 20 | `0.5566` / `0.5385` | — | WER `0.127` / `0.130` |
| `ascend_2` | `en` | `webui_base` / `s13_native` | 20 / 20 | `0.0961` / `0.1550` | — | WER `0.076` / `0.083` |
| `ascend_2` | `en` | `webui` | 20 | `0.3032` `[0.269, 0.336]` | **`0.468`** `[0.376, 0.560]` | WER `0.234` `[0.078, 0.435]` |
| `ascend_2` | `en` | `s13_clone` | 20 | **`0.3033`** `[0.271, 0.335]` | `0.387` `[0.307, 0.466]` | WER `0.254` `[0.133, 0.403]` |
| `bdl` | `en` | `real` / `c0` | 28 / 28 | `0.7953` / `0.7215` | — | WER `0.012` / `0.012` |
| `bdl` | `en` | `webui_base` / `s13_native` | 10 / 10 | `0.0045` / `0.0153` | — | WER `0.061` / `0.083` |
| `bdl` | `en` | `webui` | 10 | **`0.3598`** `[0.329, 0.389]` | **`0.496`** `[0.448, 0.534]` | WER `0.136` `[0.051, 0.239]` |
| `bdl` | `en` | `s13_clone` | 10 | `0.3523` `[0.321, 0.384]` | `0.477` `[0.431, 0.524]` | WER `0.159` `[0.055, 0.302]` |
| `bdl` | `zh` | `webui_base` / `s13_native` | 10 / 10 | `-0.0307` / `0.0433` | — | CER `0.022` / `0.105` |
| `bdl` | `zh` | `webui` / `s13_clone` | 10 / 10 | `0.0987` / **`0.3283`** | — | CER `0.095` / `0.223` |
| `rms` | `en` | `real` / `c0` | 28 / 28 | `0.7984` / `0.7027` | — | WER `0.003` / `0.015` |
| `rms` | `en` | `webui_base` / `s13_native` | 10 / 10 | `0.0536` / `0.0391` | — | WER `0.044` / `0.052` |
| `rms` | `en` | `webui` | 10 | **`0.2864`** `[0.264, 0.312]` | **`0.359`** `[0.332, 0.387]` | WER **`0.037`** `[0.000, 0.102]` |
| `rms` | `en` | `s13_clone` | 10 | `0.2207` `[0.187, 0.250]` | `0.274` `[0.235, 0.311]` | WER `0.139` `[0.080, 0.196]` |
| `rms` | `zh` | `webui_base` / `s13_native` | 10 / 10 | `0.0395` / `0.0567` | — | CER `0.022` / `0.105` |
| `rms` | `zh` | `webui` / `s13_clone` | 10 / 10 | `0.1314` / **`0.2062`** | — | CER `0.169` / `0.250` |
| `sparkle` | `zh` | `real` / `c0` | 6 / 6 | `0.8239` / `0.8232` | — | — |
| `sparkle` | `zh` | `webui_base` / `s13_native` | 10 / 10 | `0.3028` / `0.4189` | — | CER `0.022` / `0.105` |
| `sparkle` | `zh` | `webui` | 10 | `0.4428` `[0.425, 0.464]` | **`0.269`** `[0.247, 0.292]` | CER **`0.034`** `[0.008, 0.064]` |
| `sparkle` | `zh` | `s13_clone` | 10 | **`0.4699`** `[0.438, 0.500]` | `0.126` `[0.041, 0.223]` | CER `0.121` `[0.071, 0.169]` |
| `sparkle` | `en` | `webui_base` / `s13_native` | 10 / 10 | `0.1873` / `0.2194` | — | WER `0.009` / `0.017` |
| `sparkle` | `en` | `webui` / `s13_clone` | 10 / 10 | `0.2913` / **`0.4075`** | — | WER `0.034` / `0.108` |

### 4. 中英混排切换缝基线（`sf_seam`，30 句 / 59 个切换点）

| 管线 | 样品 `n` | ECAPA `spk_sim` [95% CI] | CER [95% CI] | `seam_level_db_p90` | `seam_f0_st_p90` | `seam_mcd_p90` |
|---|---:|---:|---:|---:|---:|---:|
| `real`（`sf_bilingual` heldout） | 20 | `0.8563` `[0.833, 0.877]` | `0.288` `[0.243, 0.330]` | — | — | — |
| `c0`（`sf_bilingual` heldout） | 20 | `0.7927` `[0.773, 0.810]` | `0.289` `[0.244, 0.334]` | — | — | — |
| `s13_native` | 30 | **`0.6467`** `[0.631, 0.661]` | `0.288` `[0.245, 0.336]` | **`23.5947 dB`** | **`2.7781 st`** | **`169.5646 dB`** |
| `webui_base` | 30 | `0.3194` `[0.305, 0.333]` | `0.231` `[0.165, 0.299]` | 跳过（*注*） | 跳过（*注*） | 跳过（*注*） |

*注*：`webui_base` 的 `LarynxStudioEngine.ClipRecord` 不暴露分段语种切换时间戳，且其默认底座为 BZNSYP 而非 SF 本人，故仅统计相似度与 CER，切换缝指标留给 P1a 主线 `s13_native` 对照。

### 5. 关键发现与诊断

1. **载体上限极高、纯文本克隆仍有半程可追**：所有目标的 `c0` 重合成都保持了 `0.539–0.823` 的高 ECAPA 相似度（接近真人异句的 `0.557–0.856`），证明 `TrueHarmEnv + larynx_v2` 载体完全足以承载本人音色；而当前纯文本克隆仅追回 **`22.8%–49.6%`** 差距（跨男/跨语种更低），远未触顶。
2. **跨语种方向普遍存在“音色损失 + 可懂度退化”双重瓶颈**：
   - `zh → en`（`ascend_17`、`ascend_2`、`sparkle`）：`s13_clone` 的英文相似度虽高于各自底座，但距 `ascend_17`/`ascend_2` 真人英文（`0.6463`/`0.5566`）仍差 `0.25–0.36`；且直接拿中文建档的谱形 delta 套到 Stage 13 英文段，导致英文 WER 从底座 `0.017–0.190` 显著恶化到 `0.108–0.329`。
   - `en → zh`（`bdl`、`rms`）：`webui` 切换中文 Stage 7 底座时相似度几乎归零（`0.0987`/`0.1314`）；`s13_clone` 保留了明显更高的音色相似度（`0.3283`/`0.2062`），但中文 CER 恶化至 `0.223`/`0.250`（底座仅 `0.105`），暴露出**单出口跨语种映射源不匹配与跨语种谱形偏移过大**的问题。
3. **Stage 13 切换点电平跳变过大**：`s13_native` 在 59 个中英零停顿/短停顿切换点上，电平 p90 跳变高达 **`23.59 dB`**、F0 跳变 p90 为 `2.78 st`，是 P1a 切换缝桥接的明确攻关目标。

### 6. 口径与注意事项

- **相对裁判原则**：ECAPA 与 Whisper 仅作同口径相对对比，不作绝对评价标准。
- **跨语种相似度基准**：ECAPA 嵌入对语种存在固有偏移（同人跨语种相似度通常低于同语种），因此 `ascend_17` / `ascend_2` 必须同时对比本人跨语种真录（`real`）与 `c0` 作为分母。
- **`sparkle` 口径**：6 句参考无官方转写文本，因此 `real` 与 `c0` 仅统计留一法 ECAPA 相似度（不计 CER）；合成测试使用 10 句固定中文与 10 句固定英文。
- **ASCEND 口语停顿词**：ASCEND 为自然双语对话，包含 `um`、`uh` 及中英连写等真实口语转写，导致 `real` 自身亦有约 `0.10–0.20` 的基准错率，对比时以 `synth` vs `real`/`base` 差值为准。
- **Stage 13 中文基准 CER 提示**：Stage 13 原生底座在固定中文 10 句上 `CER = 0.105`（高于 WebUI Stage 7 的 `0.022`），后续接入 WebUI 时需一并监控中文可懂度。

---

## P1 跨语种结果（M1）

### 1. 实现与架构变更

1. **P1a 语段响度均衡与接缝过渡（[renderer.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/renderer.py)、[native_rules.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/native_rules.py)）**
   - 新增 `SeamParams` / `DEFAULT_SEAM_PARAMS` 与 `return_events: bool = False`，仅在包含 2 种以上语言的句段生效（单语 `zh`/`en` 严格零改动）。
   - `_equalize_language_run_levels`：按整句主语种有声段中位响度平衡次语种语段电平，消除英文插词偏低 2–8 dB 的问题；`_bridge_language_seam`：基于切换点双侧有声边界做前轻后重 F0 平滑锚定、相邻有声电平过渡与仅限非清阻塞音边界的 `cep[1:18]` 余弦过渡。

2. **P1b 跨语种克隆与全字段 Stage 13 源档案（[build_sf_s13_source_profiles.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/build_sf_s13_source_profiles.py)、[xling_profile.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/xling_profile.py)、[adapter.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/adapter.py)）**
   - 构建全字段 Stage 13 SF 源档案 [sf_s13_zh_profile.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/sf_s13_zh_profile.json)（`f0_med=224.12 Hz`）与 [sf_s13_en_profile.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/sf_s13_en_profile.json)（`f0_med=224.85 Hz`），同语种片段直接启用完整 V9 路径（`trueharm_v9=True`）。
   - 基于独立开发集（`spk_1` / `spk_15` / `spk_24` / `slt`）多轮物理消融，跨语种片段采用 **分频段 V5 LSF（保护低阶 `lsf[0:6]` F1–F2 元音、强化高阶 `lsf[6:24]` 与残差 `res_w=0.80`、`k_top=4`、`cep[6:28]` 对比度恢复 `0.22`）+ 闭环 Mel-36 LTAS 对齐（`alpha_ltas=0.80`）**，并在 `synthesize_multilingual_native(..., xling_clone=True)` 中传递 `recommended_subharm_strength` 以保留男声次谐波质感。

3. **WebUI 引擎模式与主语言切换（[presets.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/pybot_webui/presets.py)、[engine.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/pybot_webui/engine.py)、[index.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/pybot_webui/static/index.html)）**
   - `VoiceParams` 新增 `engine_mode`（默认 `"studio"`，可选 `"multilingual_s13"`）与 `primary_lang`（默认 `"auto"`，可选 `"zh"` / `"en"` / `"ja"`），默认引擎行为零变化；`ja` 在 P2 前端未注册前会给出清晰 `ValueError`。

### 2. P1a 接缝指标对比（锁定 `sf_seam` 30 句 · 59 切换点 + 20 句单语回归）

| 指标 | P0 (`seam_params=None`) | P1a (`DEFAULT_SEAM_PARAMS`) | 成对变化 / 95% CI | 门禁状态 |
|---|---:|---:|---|---|
| 语段间有声响度差均值 (`|zh-en|`) | `5.1261 dB` | `0.2702 dB` | **`-94.7%`** (`-4.8559 dB`, `[-5.444, -4.230]`) | **PASS**（目标降 >=50%） |
| 严格有声切换电平跳变 p90 (`vL>=6 & vR>=6`) | `10.0977 dB` | `1.6228 dB` | **`-83.9%`** (`-5.7184 dB`, `[-7.016, -4.340]`) | **PASS**（严格有声边界大幅收口） |
| 有声切换电平跳变中位数 / p90 (`n=24/26`) | `7.1647 / 10.4763 dB` | `1.1442 / 9.1084 dB` | `-84.0% / -13.1%` (`-4.6445 dB`, `[-6.215, -2.870]`) | **PARTIAL**（中位数降 84%，全 finite-F0 p90 含弱浊尾降至 `9.11`） |
| 切换点 F0 跳变中位数 / p90 | `1.6029 / 3.2019 st` | `1.0534 / 2.7102 st` | `-34.3% / -15.4%` (`-0.2881 st`, `[-0.644, +0.214]`) | **PARTIAL**（中位数降 34%，p90 降 15.4%） |
| `sf_seam` CER / ECAPA `spk_sim` | `0.2882 / 0.6467` | `0.3148 / 0.6395` | `CER +0.0266 [-0.026, +0.078]` | **PASS**（CI 跨零） |
| 20 句纯 `zh`/`en` 无切换回归 (`Mel-LSD`) | — | **`0.0000 dB`** | `max_wav_diff = 0.0` | **PASS**（完美位一致） |

### 3. P1b 跨语种音色与可懂度对比（锁定 `xling_v1.json` · 5 目标 120 句）

| 目标说话人 | 语向 | P0 `s13_clone` (`sim / err`) | P0 `webui` (`sim / err`) | **P1 `s13_p1_xling` (`sim / err`)** | P1 `gap_closure` | P1 - P0 (`s13_clone`) 95% CI | `s13_native` 错率 |
|---|---|---:|---:|---:|---:|---|---:|
| `ascend_17` (女) | `zh -> en` | `0.2814 / 0.329` | `0.2707 / 0.278` | **`0.2883 / 0.3344`** | `0.3814` | `+0.0069 [-0.0104, +0.0239]` | `0.1904` |
| `ascend_2` (男) | `zh -> en` | `0.3033 / 0.254` | `0.3032 / 0.234` | **`0.3089 / 0.2931`** | `0.4014` | `+0.0057 [-0.0086, +0.0203]` | `0.0834` |
| `bdl` (男) | `en -> zh` | `0.3283 / 0.223` | `0.0987 / 0.095` | **`0.3193 / 0.2171`** | — | `-0.0091 [-0.0236, +0.0048]` | `0.1051` |
| `rms` (男) | `en -> zh` | `0.2062 / 0.250` | `0.1314 / 0.169` | **`0.2313 / 0.3201`** | — | **`+0.0250 [+0.0115, +0.0373]`** | `0.1051` |
| `sparkle` (女) | `zh -> en` | `0.4075 / 0.108` | `0.2913 / 0.034` | **`0.4309 / 0.0837`** | — | **`+0.0233 [+0.0103, +0.0363]`** | `0.0174` |
| **汇总 5 目标跨语种 (`n=70`)** | 跨语种 | — | — | — | — | **`+0.0092 [+0.0016, +0.0165]`** (vs `webui`: **`+0.0724 [+0.0509, +0.0948]`**) | `d_err vs s13`: `+0.0184 [-0.021, +0.058]` |

同语种对照补充：`sparkle (zh->zh)` `0.4700 -> 0.5276`（`+0.0576 [+0.0310, +0.0847]`），`rms (en->en)` `0.2207 -> 0.2749`（`+0.0542 [+0.0312, +0.0784]`）。

- **P1b 门禁结论（诚实口径）**：全 5 跨语种目标合并后 `s13_p1_xling` 显著优于 `s13_clone`（`+0.0092`, 95% CI 全正）与 `webui`（`+0.0724`, 95% CI 全正），其中 `rms` 与 `sparkle` 单项置信区间全正；但仅看 `ascend_17 + ascend_2 (zh->en)` 时提升为 `+0.0063 [-0.0048, +0.0179]`（跨越零点），且 5 目标平均跨语种错率较 `s13_native` 高 `+15.72 pp`（仍明显受单源克隆耦合限制，为 **PARTIAL**）。

### 4. 开发集物理上限洞察（指向 P3 音色追上限）

在非锁定开发集（`spk_1`、`spk_15`、`spk_24`）上的真声声码器 `C0` 对照测得：
- 直接从跨语种真录提取声学控制的声码器上限 **`c0_full` 可达 ECAPA `0.54–0.67`（平均 `0.5963`）**；
- 即使把真录 `log_env` 强制量化回 45 秒纯中文码本（`c0_zhcb_k5`），ECAPA 仍可达 **`0.4916`**；
- 而单源克隆管线受限于基声学 `F0` 韵律分布压缩（`f0_std` 减半）、`c0` 与合成 `log_env` 动态范围差异（`c_sd: 5.02 -> 2.83`）及 `VTLN/LSF` 对发音-音色耦合的制约，目前停在 `0.23–0.31`（`gap_closure ≈ 0.38–0.40`）。P3 将直接以拉高真实动态包络对比度与跨语种 `F0` 表达范围为突破口追击 `c0` 上限。

### 5. 盲听试听页（VOICE-CUE-12）

- 自包含盲听对比页：[voice-cue-12-p1-xling.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/voice-cue-12-p1-xling.html)（含 5 组随机盲序 A/B 样本、`-20 dBFS` 归一化、真声参考、C0 锚点与“都不像”选项，由 [build_voice_cue_12_p1.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/build_voice_cue_12_p1.py) 生成）。

---

## P1 英语电流感修复（EN Debuzz）

针对首轮 `VOICE-CUE-12` 盲听反馈（第 1 组 `coffee shop` 混读偏好修复前、其余英语反馈有“电流感”），定位并修复了 Stage 13 英语合成链路中的四项声学根因，保留全部音色相似度改进并重新跑通锁定评测（写入 `samples/p1_en_debuzz/`）。

### 1. 根因与定点修复

1. **英语单帧 F0 剧烈抖跳（[renderer.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/renderer.py)、[xling_profile.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/xling_profile.py)）**：`prosody_en_stage10.npz` 内置 `f0_qta_tau_ms=3.0 ms`（低于单帧 `5 ms`）与强清辅音微韵律导致原生英文单帧 `|ΔF0|` 常出现 `1.5–2.4 st` 跳变，经跨语种音域拉伸后进一步放大到最高 `3.0 st`。放弃全局低通（实测会压扁女声 ECAPA 相似度），改为在 `EnglishFrontend.plan_run` 与 `_clone_single_run` 末端部署 **定点 F0 斜率限幅器 `slew_limit_voiced_f0`**（前段阈值 `0.65 st/帧`、克隆后阈值 `0.70 st/帧`），仅松弛超限陡跳而完整保留全局音高起伏与 LSF 共振峰锐度。
2. **浊辅音孤立清音空洞与爆破音插值过冲（[knowledge_ipa_native.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/knowledge_ipa_native.py)、[native_rules.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/native_rules.py)）**：`en:b/d/dʒ` 等浊辅音偶发 1–2 帧 `1-0-1` 浊音跌落触发激励相位复位咔哒声，现自动插值修补浊音音素内部 1–2 帧空洞；同时对 `stop/affricate` 的 `cep[:24]` 改用线性相位插值并放宽浊塞音闭塞斜坡（`(u - 0.30) / 0.28`，闭塞衰减从 `6.5–7.0 dB` 调柔至 `4.5–5.0 dB`）。
3. **Stage 13 原生英语 2–12 kHz 过周期脉冲感（[native_rules.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/native_rules.py)）**：在不改动普通话常量的前提下，仅对 `ev.lang == "en"` 帧将物理 BAP 目标与下界提升至贴近 `C0` 真声的高频散粒比例（响音 target `[0.026, 0.190, 0.450, 0.840, 0.930, 0.960]`、浊阻塞音 `[0.060, 0.240, 0.500, 0.860, 0.940, 0.965]`）。
4. **混读英文过度增益（[renderer.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/renderer.py)）**：`_equalize_language_run_levels` 改用 `0.55 * median + 0.45 * p75` 计算有声核心响度并施加 `0.88` 阻尼（`run_level_max_boost_db=4.8 dB`、`run_level_uv_ratio=0.40`），避免被英文弱读元音拉低中位数后把 `coffee` 等重读元音推爆过响。

### 2. 修复前后对比指标（锁定 `xling_v1.json` + 全量回归）

- **纯语音学除电流与连贯性**：
  - 10 句固定原生 Stage 13 英语：`2.5–5 kHz` 脉冲峭度从 **`2.96`** 降至 **`2.47`**（`-16.6%`）、`5–8 kHz` 从 **`1.28`** 降至 **`1.03`**（`-19.5%`）、`2.5–5 kHz` 周期度从 **`0.373`** 降至 **`0.345`**；单帧 F0 跳变上限稳定为 `0.73 st`（`>1.0 st` 跳变为 **`0.0` 次**），孤立浊音空洞为 **`0.0` 次**。
  - 克隆英文频段脉冲峭度均同步下降：`ascend_2 en` `[2.22, 2.33, 0.89] -> [2.09, 2.27, 0.87]`、`sparkle en` `[0.61, 1.21, 1.12] -> [0.58, 1.17, 1.07]`、`ascend_17 en` `[0.80, 1.53, 0.93] -> [0.81, 1.48, 0.90]`。
- **P1a 混读接缝（`sf_seam` 30 句 · 59 切换点）**：
  - 语段响度差均值 **`1.1947 dB`**（对比 P0 `5.1304 dB`，配对降 **`-3.9357 dB`**）；严格有声切换跳变 p90 **`1.5491 dB`**（优于原 P1a `1.6228 dB`）；`sf_seam` CER 从 `0.3148` 改善至 **`0.3004`**；单语无切换 `Mel-LSD = 0.0000 dB`。
- **P1b 跨语种 ECAPA 与可懂度（对比原 `p1_xling`）**：

| 目标 | 语向 | P0 `s13_clone` `sim` | 原 `p1_xling` `sim / err` | **修复后 `p1_en_debuzz` `sim / err`** |
|---|---|---:|---:|---:|
| `ascend_17` (女) | `zh -> en` | `0.2814` | `0.2883 / 0.3344` | **`0.2922`** (`+0.0108` vs P0) / `0.3431` |
| `ascend_2` (男) | `zh -> en` | `0.3033` | `0.3089 / 0.2931` | **`0.3047`** (`+0.0015` vs P0) / `0.3247` |
| `bdl` (男) | `en -> zh` | `0.3283` | `0.3193 / 0.2171` | **`0.3189`** / `0.2445` |
| `rms` (男) | `en -> zh` | `0.2062` | `0.2313 / 0.3201` | **`0.2308`** (`+0.0245` vs P0) / `0.3072` |
| `sparkle` (女) | `zh -> en` | `0.4075` | `0.4309 / 0.0837` | **`0.4276`** (`+0.0201` vs P0) / `0.1416` |
| **汇总 5 目标 (`n=70`)** | 跨语种 | — | `d_s13 = +0.0092 [+0.0016, +0.0165]` | **`d_s13 = +0.0085 [+0.0009, +0.0163]`** (vs `webui`: **`+0.0717`**) |

- **全量回归**：[test_en_debuzz.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/tests/test_en_debuzz.py) 与既有全套测试共 **`159 passed, 1 skipped, 1 deselected`**（含 AST 零权重检查）。
- **聚焦英语盲听对比页**：[voice-cue-12-p1-en-debuzz.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/voice-cue-12-p1-en-debuzz.html)（由 [build_voice_cue_12_en_debuzz.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/build_voice_cue_12_en_debuzz.py) 生成，含第 1–5 组“修复前 vs 修复后”随机盲测对比）。

---

## P2 日语插件与声库（M2）

按既定零神经网络权重架构（运行时 `0.0 MB` NN 参数，`allow_pickle=False`）完成日语端到端支持：`pyopenjtalk-plus` + 东京高低音调核与降阶（P2a：`bdd905b`）、基于 JSUT `basic5000` 与 `r9y9/jsut-lab` 的 Stage 14 日语声学知识库与零泄漏评估集（P2b：`97a5f02`），以及日语/中日混读完整评测与盲听交付（M2）。

### 1. 语料隔离、前端插件与 Stage 14 知识库构建

- **零泄漏锁定验证集 [ja_v1.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/eval_sets/ja_v1.json)**（SHA-256: `aba264bcefe9c825eed8ef1a8cb1fd1b8833dd7b7a5190c762e273ac51bcb8ec`）：
  - `jsut_heldout`（`n=50`）：选自 `BASIC5000_4901..5000`（全部 100 条均写入 `excluded_train_ids`，训练流水线强制断言零交集）；
  - `multi_ja_targets`：JVNV 四位日语母语说话人（`F1`/`F2`/`M1`/`M2`，各 7 条 `regular` 注册音频 ~54–59s、14 条独立留出测试参考 + 15 句固定评测文本）；
  - `xling_zh_to_ja`：`Sparkle` 6 条中文参考 -> 15 句日语固定句；
  - `sf_ja_seam`：15 句中日混读句（覆盖假名自动切换与 `[ja]...[/ja]` 显式标签）。
- **日语前端与经验时长表（[ja_frontend.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/ja_frontend.py)、[build_ja_tokens.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/build_ja_tokens.py)）**：
  - 实现 `JapaneseFrontend`（`pyopenjtalk-plus` G2P、平板/头高/中高重音核 F0 轨迹、疑问句尾升调、促音 `cl` / 清化元音 `A/I/U/E/O` 处理、双向二阶 qTA 平滑 `tau=22ms` 与有声 F0 斜率限幅）；修复 `pybot_webui/splitter.py` 中 `detect_lang_tag` 对 `[ja]` 标记字母误判为 `"ja+en"` 及 [renderer.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/renderer.py) 句尾纯标点切片边界问题。
  - 从 `BASIC5000_0001..4900`（4,900 句、5000/5000 全量匹配 `.lab` 时间戳）提取 `292,053` 个日语声学 token，生成 `prosody_ja_tables.npz`（29 项日语经验音素时长表）与 `jsut_source_profile.json`（`F0=224.39 Hz`）。
- **Stage 14 多语种声库 [knowledge_sf_native_stage14_ja.npz](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/knowledge_sf_native_stage14_ja.npz)**（[build_sf_native_multilingual_kb.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/build_sf_native_multilingual_kb.py) `--with-ja`）：
  - 分层抽取 `42,694` 条纯正 JSUT token 经 DSP 映射到 SF 音色空间（`c0` 对齐 `+7.664`，保留 `q8_24` 共振峰对比度）并完整无损合并 Stage 13 全量 `zh:` / `en:` 表；总大小 **`42.614 MB`**（含 `ja: ctx_pns=1302`, `ctx_ps=38`, `ctx_base=28`, `w_pns=846`），同步构建 40 句 [sf_s13_ja_profile.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/sf_s13_ja_profile.json)（`F0=214.80 Hz`, `75.4s`）。

### 2. M2 锁定评测结果（[probe_p2_ja.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/probe_p2_ja.py) · 437 条离线裁判 + 20 句回归）

- **JSUT 留出测试集（`jsut_heldout`, `n=50`）**：
  - 真人参考 Whisper `ja` 基线 CER：**`0.1043`**（95% CI `[0.0716, 0.1436]`）；
  - **P2a（Stage 13 IPA 回退）**：`ja_fallback_rate = 1.0000`，Whisper `ja` CER = **`0.5878`**（`[0.4691, 0.7074]`）；
  - **P2b（Stage 14 日语声库）**：`ja_fallback_rate = 0.0000`（`50/50 sanity ok`），Whisper `ja` CER 降至 **`0.1506`**（`[0.1128, 0.1951]`）；
  - **配对 Bootstrap 净改善**：**`-0.4372`（-43.72 pp，95% CI `[-0.5485, -0.3323]`，严格排除零，**PASS**）**。
- **跨语种中 -> 日克隆（`Sparkle`, `zh -> ja`, `n=15`）**：
  - `base_s14`：`ECAPA spk_sim = 0.3095`，CER `0.0000`；
  - `clone_c0_legacy` (`xling_clone=False`)：`ECAPA spk_sim = 0.4085`，CER `0.0925`，`gap_closure = 0.1924`；
  - **`clone_p2b_xling` (`xling_clone=True, enroll=zh`)**：`ECAPA spk_sim = 0.4394`（95% CI `[0.4113, 0.4657]`，中位数 `0.4580`），CER 降至 **`0.0599`**（`[0.0142, 0.1206]`），`gap_closure = 0.2526`（全面优于旧版直映）。
- **多说话人日语克隆（JVNV 4 目标 × 15 句 = 60 句，`ja -> ja`）**：
  - `base_s14`：整体 `spk_sim = 0.0793`，CER `0.1694`；
  - `clone_c0_legacy`：整体 `spk_sim = 0.3555`（`F1=0.3801`, `F2=0.2594`, `M1=0.3734`, `M2=0.4092`），CER `0.2791`；
  - `clone_p2b_xling`：整体 `spk_sim = 0.3012`（`F1=0.3708`, `F2=0.2737`, `M1=0.2494`, `M2=0.3109`），CER 略优至 **`0.2616`**（`60/60 sanity ok`）。注：JVNV `M1/M2` 同语种克隆上 `xling_clone` 桥接偏保守，将在 P3 音色追上限中结合跨性别 VTLN/LSF 优化继续提升。
- **中日混读无缝衔接（`sf_ja_seam`, `n=15`, 11 处边界切换）**：
  - `seam_level_db_p90` 由 `13.6273 dB`（P2a）降至 **`10.9604 dB`**（P2b），`seam_mcd_p90` 由 `94.0067` 降至 **`84.0602`**（`seam_f0_st_p90`: `1.3771 -> 1.4406 st`，`15/15 sanity ok`）。
- **中/英零回退校验（20 句固定句，Stage 14 vs Stage 13）**：
  - `zh_mel_lsd_max_db = 0.0 dB`、`en_mel_lsd_max_db = 0.0 dB`、`wav_max_abs_diff = 0.0`（**100% 位一致零回退，PASS**）。

### 3. 全量回归与盲听试听页（VOICE-CUE-12-P2-JA）

- **全量测试**：新增 [test_ja_plugin.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/tests/test_ja_plugin.py)，全仓测试 **`163 passed, 1 skipped, 1 deselected`**（含 [test_runtime_has_no_neural_imports.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/tests/test_runtime_has_no_neural_imports.py) 零权重门禁）。
- **自包含盲听对比页**：[voice-cue-12-p2-ja.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/voice-cue-12-p2-ja.html)（由 [build_voice_cue_12_p2_ja.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/build_voice_cue_12_p2_ja.py) 生成，含 5 组 `-20 dBFS` 随机盲序 A/B 样本与答案折叠对照）。

### 4. P2b-v2 静态后均衡尝试与盲听否决说明

- **实验尝试与否决结果**：针对初版混读 `seam_08` 音色差反馈，曾短时测试在 Stage 14 日语声库叠加静态 513-bin `lang_ltas_ja` 后均衡（`P2b-v2`）；虽然离线 `ECAPA(SF_ZH, JA)` 升至 `0.5736`，但在随机盲听 `voice-cue-12-p2-ja-timbre.html` 中被明确否决（第 2 组不敌 `P2b-v1`，第 1、4 组不敌 `P2a`），同时导致锁定跨语种 `Sparkle zh -> ja`（`ECAPA 0.4394 -> 0.4292`、CER `0.0599 -> 0.1116`）、`JVNV` 克隆（`0.3555 -> 0.3398`）及混读接缝 `seam_f0_st_p90`（`1.44 -> 3.97 st`）回退。
- **处理决策**：已完整回退 `P2b-v2` 静态后均衡并保留 **`P2b-v1`** 作为 M2 正式基线，直接转入 P3 从真实动态声道/声门/全帧池检索追击音色上限。

---

## P3 音色追上限（M3）

### 1. 因果定位与核心内核（Split-Band Mel-CORAL OT）

- **因果根因发现**：`speechbrain/spkrec-ecapa-voxceleb` 前端执行句级均值归一化（CMN，`InputNormalization(norm_type="sentence", std_norm=False)`），会在嵌入提取阶段消去静态长期平均谱（LTAS）偏移；说话人身份辨识高度依赖 **CMN 不变的中高频 Mel-DCT 微分协方差结构** 与清晰共振峰动态调谐。
- **合成域源侧全量声学画像（`P3a`）**：为 Stage 13/14 基础音色建立 `zh`/`en`/`ja` 三语种合成域全帧声学池（[sf_s13_zh_profile.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/sf_s13_zh_profile.json)、[sf_s13_en_profile.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/sf_s13_en_profile.json)、[sf_s13_ja_profile.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/sf_s13_ja_profile.json) 及其 `allow_pickle=False` `_pool.npz`，各 4,095 / 4,091 / 4,096 帧）。
- **分频段 Mel-DCT 协方差最优传输（[xling_profile.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/xling_profile.py) `_apply_mel_coral_ot` & `_coral_transform_rel`）**：
  - **跨语种路径（`r4_d4_k10`）**：保留 `Mel[0:4]`，对 `Mel[4:10]` 仅施加轻权重 covariance OT（`alpha_lo = 0.20`），对 `Mel[10:42]` 施加 VTLN 对齐后 full-covariance CORAL OT（`alpha_hi = 0.78, reg = 0.60`），经 `_LO_BP` 护栏还原并严格逐帧能量守恒；
  - **同语种精修（`P3c / r9_same_gentle`）**：因果分解实验（`spk_1 + spk_24` `zh`/`en`）测得仅替换 `C0.log_env` 即可将 `ECAPA` 由 `0.3255` 推至 `0.5403`（`+0.2148`），而更换 `C0 bap/源/F0` 无益（`0.2808 / 0.2796 / 0.3103`）；且对角相对收缩正则 `_coral_transform_rel(reg_rel=0.35)` 搭配同语种 **`d0=8, split_k=12, alpha_lo=0.14, alpha_hi=0.72`** 可完整保护 `Mel[1:8]` F1-F2 与辅音咬字，将 Dev `zh->zh` CER 由 `0.1704` 压至 `0.1539`（优于基线 `0.1613`）；
  - 当目标缺乏 `voiced_pool`（或压缩码本 `< 24` 帧）时平滑回退至码本路径或安全跳过（零 NaN/Inf）。

### 2. 无泄漏非锁定 Dev 消融与选型（[probe_p3_dev.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/probe_p3_dev.py) · 5 说话人 / 69 句 / 51 条 `C0` 锚点）

Dev 集严格隔离锁定评测说话人与文本（使用 `ASCEND spk_1/15/24`、`slt`、`ssb0073` 及 `JSUT BASIC5000_4801..4806`）。第 1–9 轮关键消融结果如下：

| 实验标签 | 关键改动 | `gap_closure` | `xling_gc` / `same_gc` | `ECAPA sim` | Whisper `asr_err` | `kurt_2.5_5k` | 结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `baseline` | `P2b-v1` 基线 | `0.2801` | `0.2603` / `0.2919` | `0.2512` | `0.1831` | `14.9349` | 对照基线 |
| `axis1_xling_coral` | 跨语种全帧池 CORAL-Viterbi | `0.2362` | `0.1433` / `0.2920` | `0.2060` | — | `30.3884` | 否决（帧跳破坏音质） |
| `r2_coral_clean` | 纯净 CORAL 帧检索 | `0.1999` | `0.1777` / `0.2132` | `0.2006` | — | `16.7212` | 否决 |
| `axis2_dynbap` | 帧级动态 BAP 注入 | `0.2814` | `0.2639` / `0.2920` | `0.2524` | — | `17.2650` | 否决（抬高电音峭度） |
| `r2_chest_ltas` | 静态胸腔 + 全谱 LTAS 补偿 | `0.2797` | `0.2606` / `0.2912` | `0.2519` | — | `15.0310` | 否决（被 CMN 抵消） |
| `r3_e5_cand` | Mel-CORAL + S13 源 + F0 IQR 拉伸 | `0.3451` | `0.3417` / `0.3471` | `0.3015` | `0.2697` | `13.8393` | 否决（中文声调 CER 恶化） |
| `r4_d4_k10` | `d0=4, d1=42, split_k=10, a_lo=0.20, a_hi=0.78, reg=0.60` | `0.3278` | `0.3078` / `0.3398` | `0.2856` | `0.1950` | `13.6034` | 初版 M3 默认 |
| `r5_d4_a84` | `d1=44, a_hi=0.84, reg=0.55` | `0.3315` | `0.3105` / `0.3442` | `0.2884` | `0.2204` | `13.5673` | 否决（ASR 超限） |
| `r7_same_d8_xl_d4_asr` | 相对正则 `reg_rel=0.12, d1=48` | `0.3464` | `0.3102` / `0.3682` | `0.2951` | `0.2300` | `12.6355` | 否决（`c_sd=2.79` 伤 ASR） |
| `r7_rel15_d4_asr` | 相对正则 `reg_rel=0.15, d0=4, d1=48` | `0.3440` | `0.3099` / `0.3645` | `0.2944` | `0.2372` | `12.6816` | 否决（ASR 恶化） |
| `r9_cov_boost` | `r4_d4_k10` + `mu_ot` 方差校准 (`0.50`) | `0.3299` | `0.3059` / `0.3443` | `0.2866` | `0.2023` | `13.4360` | 否决（ASR 略升） |
| **`r9_same_gentle` (`P3c`)** | **跨语种沿用 `r4_d4_k10`；同语种 `_coral_transform_rel(reg_rel=0.35, d0=8, k=12, a_lo=0.14, a_hi=0.72)`** | **`0.3282`** | **`0.3078` / `0.3404`** | **`0.2843`** | **`0.1890`** | **`13.5075`** | **最终默认（全面帕累托支配 `r4`）** |

- **Stage 14 JSUT->SF 日语声库 Dev 门禁结果（`kb_s14_p3_cand.npz` vs `P2b-v1`）**：
  - 未克隆 `sf_ja`（`BASIC5000_4801..4820`, `n=20`）：`ECAPA(SF_ZH, JA) 0.5447 -> 0.5600`（`+0.0153`），CER `0.1365 -> 0.1281`；
  - 混读接缝（`n=5`）：`seam_f0_p90 10.5610 -> 7.9250 st`，`seam_lvl_p90 19.7710 -> 20.6897 dB`（`+0.92 dB`）；
  - `ssb0073 zh->ja`（`n=6`）：`ECAPA 0.3685 -> 0.3653`（`-0.0032`），CER `0.2294 -> 0.2001`。
  - 按门禁条款（`ssb0073 zh->ja` ECAPA 未增反降且混读电平跳变略升），丢弃候选 KB 并完整保留冻结的 `P2b-v1` Stage 14 日语声库，确保对日语基底零扰动。

### 3. M3 锁定评测结果（`P3c` 默认 · [probe_p3_xling.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/probe_p3_xling.py) · 2,000 次配对 Bootstrap）

- **冻结集完整性校验**：`xling_v1.json`（SHA-256 `512c483d...`）与 `ja_v1.json`（LF SHA-256 `aba264bc...`）均验证零修改。
- **`xling_v1.json` 配对提升（P3c vs P1 `p1_en_debuzz` & P0 `p0_baseline`）**：

| 指标集合 | P1 / P2b-v1 | P3c (`r9_same_gentle`) | 配对净差 Δ (95% Bootstrap CI) | 门禁 |
| :--- | :---: | :---: | :---: | :--- |
| 全部 120 项 `ECAPA spk_sim` (vs P1) | `0.3299` | **`0.3657`** | **`+0.0358` `[+0.0288, +0.0432]`** | **PASS**（CI 严格 > 0） |
| 全部 120 项 `ECAPA spk_sim` (vs P0) | `0.3193` | **`0.3657`** | **`+0.0464` `[+0.0362, +0.0565]`** | **PASS** |
| 90 项有 `C0` 锚点 `gap_closure` (vs P1) | `0.3799` | **`0.4514`** | **`+0.0715` `[+0.0529, +0.0905]`** | **PASS**（CI 严格 > 0） |
| 90 项有 `C0` 锚点 `gap_closure` (vs P0) | `0.3568` | **`0.4514`** | **`+0.0946` `[+0.0687, +0.1220]`** | **PASS** |
| 跨语种方向 70 项 `ECAPA spk_sim` (vs P1) | `0.3101` | **`0.3429`** | **`+0.0328` `[+0.0234, +0.0415]`** | **PASS** |
| 跨语种方向 `gap_closure` (n=40 锚定项) | `0.3906` | **`0.4570`** | **`+0.0664` `[+0.0339, +0.0985]`** | **PASS** |
| 全部 120 项 Whisper `asr_err` (vs P1) | `0.2129` | `0.2319` | `+0.0190` `[-0.0156, +0.0545]` | PASS（CI 含 0；跨语种 `-0.0016`） |

  - 分目标亮点：`ascend_17 zh->en`（`gc 0.3907 -> 0.4495`）、`ascend_2 zh->en`（`gc 0.3904 -> 0.4644`）、`bdl en->zh`（`sim 0.3189 -> 0.3573`, CER `0.2445 -> 0.2100`）、`rms en->zh`（`sim 0.2308 -> 0.2887`, CER `0.3072 -> 0.2641`）、`rms en->en`（`gc 0.3447 -> 0.4401`, WER `0.1612 -> 0.1056`）、`sparkle en`（`sim 0.4276 -> 0.4552`）、`sparkle zh`（`gc 0.2646 -> 0.3767`, CER `0.1521`）；`ascend_17 zh` 与 `ascend_2 zh` 较初版 `P3` 继续下降（CER 分别 `0.1459 -> 0.1321` 与 `0.2316 -> 0.2298`），`bdl en` WER 由 `0.1623` 降至 `0.1447`（CI 含 0）。

- **`ja_v1.json` 配对提升（P3c vs `P2b-v1`, n=75）**：

| 指标 | P2b-v1 | P3c (`r9_same_gentle`) | 配对净差 Δ (95% Bootstrap CI) |
| :--- | :---: | :---: | :---: |
| 全部 75 项 `ECAPA spk_sim` | `0.2958` | **`0.3509`** | **`+0.0551` `[+0.0404, +0.0702]`** |
| 全部 75 项 `gap_closure` | `0.2574` | **`0.3377`** | **`+0.0803` `[+0.0594, +0.1016]`** |
| 全部 75 项 Whisper `ja` CER | `0.2750` | **`0.2207`** | **`-0.0544` `[-0.0930, -0.0211]`**（清晰度显著同步提升 -5.44 pp） |

  - 分目标提升：`F1`（`gc 0.2900 -> 0.4557`, `sim 0.3012 -> 0.4125`, CER `0.2626 -> 0.2451`）、`F2`（`gc 0.2117 -> 0.2684`, CER `0.2702 -> 0.2571`）、`M1`（`gc 0.3164 -> 0.3599`, CER `0.3709 -> 0.2668` [`-10.41 pp`]）、`M2`（`gc 0.3097 -> 0.4041`, CER `0.3599 -> 0.2428` [`-11.71 pp`]）、`Sparkle zh->ja`（`sim 0.4292 -> 0.4485`, `gc 0.1592 -> 0.2004`, CER `0.1116 -> 0.0914`）。

- **工程与安全门禁**：
  - 未克隆零不变性（20 句 `zh`/`en`，`target_profile=None`）：`zh_mel_lsd_max_db = 0.0 dB`、`en_mel_lsd_max_db = 0.0 dB`、`wav_max_abs_diff = 0.0`。
  - 防电音与 F0 平滑体检：`xling_120` 均值 `kurt_2.5_5k = 14.1410`, `max_df0_st = 0.9347`, `bap0_med = 0.1350`；`ja_75` 均值 `kurt_2.5_5k = 8.0429`, `max_df0_st = 0.6786`, `bap0_med = 0.0542`。
  - 单元测试与零权重门禁（[test_p3_timbre_ceiling.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/tests/test_p3_timbre_ceiling.py)、[test_runtime_has_no_neural_imports.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/tests/test_runtime_has_no_neural_imports.py)）：现行套件 `--ignore=legacy -k "not test_end_to_end_http_workflow"` 为 `168 passed, 1 skipped, 1 deselected`（`test_stage10_bilingual.py::test_antiblur_and_dynamic_naturalness_forensics` 末段出现 `med_rtf = 0.0642 > 0.06` 墙钟耗时瞬时抖动，单独重跑 [test_stage10_bilingual.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/tests/test_stage10_bilingual.py) **`22 passed in 49.38s`**；`test_p3_timbre_ceiling.py` + `test_runtime_has_no_neural_imports.py` 专项校验 100% 通过）。
- **M3 盲听试听页（已用 `P3c` 刷新）**：[voice-cue-12-p3-ceiling.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/voice-cue-12-p3-ceiling.html)（由 [build_voice_cue_12_p3.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/build_voice_cue_12_p3.py) 生成，含 5 组 `-20 dBFS` 随机盲序 A/B 样本 + 真人参考 + `C0` 锚点，页面不含答案，盲测键值存放在 gitignored `samples/p3_ceiling/blind_key.json`）。

---

## P4 韩语插件（M4）

### 1. 零依赖韩语前端与语料准备（P4a / P4b）

- **零神经韩语前端（[ko_frontend.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/ko_frontend.py) · `0.0 MB` 权重）**：
  - 实现 Unicode 韩文音节分解（`0xAC00..0xD7A3`）、汉字词数字规范化、标准韩语发音变化（`표준발음법`：腭化、ㅎ 送气/脱落、连音化、7 代表音收音中和与不除阻 `p_coda/t_coda/k_coda`、鼻音化、流音化、紧音化、语境浊化与 `ㅅ` 腭化），以及首尔 **K-ToBI** 重音短语韵律（强辅音起音 `H-H-L-H` vs 弱/响音起音 `L-H-L-H`、陈述句尾降调与疑问句尾升调）。
  - 统一接入 [renderer.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/renderer.py)（谚文自动识别与 `[ko]`/`[lang:ko]` 标签路由）、[pybot_webui](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/pybot_webui/engine.py)（`primary_langs` 新增 `ko`，[splitter.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/pybot_webui/splitter.py) 支持 `ko`/`zh+ko`/`ko+en`）以及 [judge_cli.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/judge/judge_cli.py)（Whisper `ko` + `CER`）。
- **KSS 零神经 GMM-HMM 对齐与 Stage 15 声库**：
  - [fetch_ko_corpora.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/fetch_ko_corpora.py) 下载 `Bingsu/KSS_Dataset`（含末尾分片共 `5,510` 句）与 `kresnik/zeroth_korean` `test` 分片（10 名说话人、`457` 句）；[build_ko_eval_set.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/build_ko_eval_set.py) 冻结零泄漏评测集 [ko_v1.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/eval_sets/ko_v1.json)（LF SHA-256 `e2906dd8...`，隔离 KSS 末 `100` 句，导出 `50` 句 `kss_heldout`、Zeroth `2` 女 `2` 男留出说话人、花火 `zh->ko` 15 句及中韩混排 `sf_ko_seam` 15 句）。
  - [build_ko_tokens.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/build_ko_tokens.py) 在非留出 `5,000` 条 KSS 训练句上运行纯 NumPy/SciPy 29 维特征 3-State 对角 GMM-HMM（4 轮 EM-Viterbi）强制对齐：`kept_utts=5000/5000 (dropped_anom=0)`，提取 `157,526` 个音素 token（元音中位有声率 `1.000`，清阻塞音 `0.233`），生成 [prosody_ko_tables.npz](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/prosody_ko_tables.npz)（`38` 项中位时长）与 [kss_source_profile.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/kss_source_profile.json)（`F0=260.61 Hz`）。
  - [build_sf_native_multilingual_kb.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/build_sf_native_multilingual_kb.py) `--with-ko` 原封复用 Stage 14 `zh/en/ja` 全部表项，将 `41,365` 个 KSS token 映射至 SF 音色（`shift=+2.171`），产出 [knowledge_sf_native_stage15_ko.npz](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/knowledge_sf_native_stage15_ko.npz)（`55.97 MB`, `allow_pickle=False`）；[build_sf_ko_profile.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/build_sf_ko_profile.py) 验证 `dev10` `10/10` 通过且 `ko_fallback_rate=0.0000`，产出 [sf_s13_ko_profile.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/sf_s13_ko_profile.json) 与 [sf_s13_ko_pool.npz](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/sf_s13_ko_pool.npz)（`4,087` 帧）。

### 2. M4 锁定评测结果（`eval_sets/ko_v1.json` · [probe_p4_ko.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/probe_p4_ko.py)）

| 评测任务 | `P4a`（Stage 14 零韩语） | `P4b`（Stage 15 + `P3c`） | 变化 / 95% 配对 CI | 门禁 |
| :--- | :---: | :---: | :---: | :--- |
| **`sf_kss_50` Whisper `ko` CER** | `0.5654` `[0.4967, 0.6373]` | **`0.2130` `[0.1572, 0.2780]`** | **`-0.3524` (`-35.24 pp`) `[-0.4285, -0.2762]`** | **PASS**（CI 严格 < 0） |
| `sf_kss_50` `ko_fallback_rate` | `1.0000` | **`0.0000`** | `-1.0000` | **PASS**（`< 0.05`） |
| `sf_ko_seam` (`n=15`, 25 切换) | `lvl_p90 15.6187 dB`<br>`f0_p90 0.3487 st`, `mcd 125.13` | **`lvl_p90 7.4506 dB`**<br>`f0_p90 0.8277 st`, `mcd 106.15` | 电平跳变降 **`-52.3%`** | **PASS** |
| **`multi_ko_targets` (4 人 × 15)** | `sim 0.1365 -> 0.3495`<br>`gc 0.3201`, `CER 0.6681` | **`sim 0.1925 -> 0.4342`**<br>**`gc 0.3848`**, **`CER 0.3745`** | `Δsim +0.2418` `[+0.2036, +0.2777]`<br>`gc [0.3318, 0.4326]`, CER **`-29.36 pp`** | **PASS**（CI 严格 > 0） |
| **`sparkle zh -> ko` (`n=15`)** | `sim 0.3868`, `gc 0.1197`<br>`CER 0.5277` | **`sim 0.4936` `[0.4630, 0.5228]`**<br>**`gc 0.3828` `[0.3275, 0.4364]`**, **`CER 0.4166`** | `sim +0.1068`, `gc +0.2631`, CER `-11.11 pp` | **PASS** |
| **相对 Stage 14 零回归 (`zh/en/ja`)** | — | **`0.0 / 0.0 / 0.0 dB` Mel-LSD** | 严格 `< 0.05 dB`（完全无损） | **PASS** |

- 分说话人克隆（Zeroth-Korean 留出 2 女 2 男，`P4b + P3c`）：
  - `zeroth_121`（女）：`base 0.2633 -> 0.3856`, `gc 0.2262`, `CER 0.4002`
  - `zeroth_147`（女）：`base 0.1660 -> 0.3136`, `gc 0.2443`, `CER 0.3345`
  - `zeroth_104`（男）：`base 0.2037 -> 0.4434`, `gc 0.4327`, `CER 0.3460`
  - `zeroth_118`（男）：`base 0.1367 -> 0.5943`, `gc 0.6471`, `CER 0.4172`
- **M4 盲听试听页**：[voice-cue-13-p4-ko.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/voice-cue-13-p4-ko.html)（由 [build_voice_cue_13_p4_ko.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/build_voice_cue_13_p4_ko.py) 生成，含 5 组 `-20 dBFS` 随机盲序 A/B 样本，页面不含答案，盲测键值存放在 gitignored `samples/p4b_ko/blind_key.json`）。
- **验证与单测**：
  - 专项验证（[test_ko_plugin.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/tests/test_ko_plugin.py)、[test_ja_plugin.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/tests/test_ja_plugin.py)、[test_p3_timbre_ceiling.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/tests/test_p3_timbre_ceiling.py)、[test_runtime_has_no_neural_imports.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/tests/test_runtime_has_no_neural_imports.py)）：**`15 passed in 19.63s`**。
  - 全量活跃测试（`pytest --ignore=legacy -k "not test_end_to_end_http_workflow"`）：**`173 passed, 1 skipped, 1 deselected in 181.35s`**（零失败，运行时 AST 确认 `0.0 MB` 神经权重）。

---

## M4.5 同钟少样本检验、包络分组分解与元音接缝保护（`7b3e42f`）

- **同钟少样本音色与个人对比残差（[paired-timbre-arctic.md](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/paired-timbre-arctic.md)）**：在冻结 CMU-ARCTIC（`6` 位训练读者 144 段共 `46,964` 帧、2 位开发读者、测试目标 `bdl`/`rms` 各 20 句共用同一英语音素时钟）上，12 句建档的“个人对比修正”（减去训练读者平均修正后应用半强度）使 `target_sim` 由 `0.252 -> 0.271`（`+0.0187`, 95% CI `[+0.0162, +0.0209]`, `20/20` 提升）、`margin` 由 `0.179 -> 0.206`（`19/20` 提升），`Mel-LSD` 为 `7.329 dB`（P3c 基线 `7.269`；完整无对比修正虽把 `Mel-LSD` 压到 `7.003 dB` 但将 `target_sim` 拉降至 `0.180`，揭示“均方谱逼近与判别式声纹方向可分离”）。
- **C0 包络分组消融（[c0-envelope-groups.md](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/c0-envelope-groups.md)）**：在 BDL/RMS 40 段 C0 真值时钟上按 Mel-DCT 分组替换测得：完整 `C0` `3.124 dB`（`0/40 > 4 dB`、`ECAPA 0.722`），单换粗谱形 `Mel[1..7]`（`4.990 dB`）或中阶谱形 `Mel[8..23]`（`4.423 dB`）均使 `40/40` 录音突破 `4 dB`（且两者贡献了 `88.7%` 的全换新增误差、`8–23` 对声纹相似度损耗最大 `0.605` vs `1–7` `0.629`），而保留真人 `1–23` 仅预测 `24+` 时 `40/40` 全部维持在 `4 dB` 以下（均值 `3.566 dB`、`ECAPA 0.660`）。
- **英语元音间隙保护（[vowel_hiatus.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/vowel_hiatus.py)）**：针对 *hyena* 连读断裂定位出 `/aɪ/ -> /i/` 能量低谷与叠置谱变抖动，新增 opt-in `protect_english_hiatus=True`（默认 `False`），使 BDL/RMS 同音钟无提示转写均准确识别 *hyena*。

---

## M5 原生中/韩清晰度修复与 ArticulatoryGMMOT（`d193ae7`）

### 1. 原生中/韩清晰度定向修复（`0.0 MB` ML、`allow_pickle=False`）

- **中文声学精修（[knowledge_ipa_native.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/knowledge_ipa_native.py)、[native_rules.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/native_rules.py)）**：新增 `_ZH_TAPER_24` 与 `_ZH_BELL_W`（在 `cep[6:22]` 恢复 `+0.14` 余弦钟形共振峰锐度）、对普通话塞音/塞擦音及稀疏父表回退加设 Ridge `c0` 钳位（防止过平滑压暗爆发音）、保留 `zh:{p,t,k}` 末 `1..3` 帧浊释放尾以传递 F2 locus 线索、跳过多余 `-11 dB` 机械闭塞削峰、并将静默边界 `sil_mask` 淡入淡出收窄为单帧 `-6.0/-5.0 dB`。
- **韩语音系与强制对齐重建（[schema.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/schema.py)、[ko_frontend.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/ko_frontend.py)、[build_ko_tokens.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/build_ko_tokens.py)）**：新增元音/响音间 `ㅎ` 弱化浊音 `[ɦ]`（`20–36 ms`）、属格助词 `ㅢ -> e`、韵尾与清阻塞音时长钳位（`coda [35,68] ms`, `uv_stop/affr [35,92] ms`）；在 `build_ko_tokens.py` 对 `*_coda` / `uv_stop` 改用紧致 3 子状态对齐并隔离清音浊尾溢出（`5,000/5,000` KSS 训练句提取 `157,526` token），重打包 [knowledge_sf_native_stage15_ko.npz](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/knowledge_sf_native_stage15_ko.npz)（`56.03 MiB`, `41,812` KO token）与 `sf_s13_ko_{profile.json,pool.npz}`（`F0=222.96 Hz`, `4,090` 帧）。
- **独立 `zh/ko/en/ja` 原生验证与 opt-in GMM-OT**：`ArticulatoryGMMOT`（[gmm_ot.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/gmm_ot.py)）经 Dev 消融留作 opt-in（`DEFAULT_XLING_CLONE_CONFIG` 延续 `P3c`）。独立离线裁判测得 `zh_10` CER **`0.1056 -> 0.0286`**（`-72.9%`），`en_10` WER `0.0091`、`ja_15` CER `0.1577` 零回退。

### 2. M5 全锁定评测对比（vs M4, 2,000 次配对 Bootstrap）与盲听页

| 评测子集 (`n`) | 指标 | M4 | M5 | 配对差 Δ (M5-M4) / 95% CI |
|---|---|---:|---:|---|
| `xling_v1` (`120`) | ECAPA `spk_sim` / `asr_err` | `0.3657` / `0.2319` | **`0.3670`** / **`0.2127`** | `+0.0012` / **`-0.0192`** `[-0.0344, -0.0033]` |
| `xling_v1 en->zh` (`20`) | CER (`bdl, rms`) | `0.2371` | **`0.1712`** | **`-0.0658`** `[-0.1146, -0.0152]` |
| `ko_v1 sf_kss_50` (`50`) | CER (`fallback=0.0`) | `0.2130` | **`0.1486`** | **`-0.0645`** `[-0.1307, -0.0064]` |
| `ko_v1 multi_ko` (`60`) | CER / `spk_sim` | `0.3745` / `0.4342` | **`0.3490`** / `0.4158` | `-0.0255` / `-0.0184` |
| `ko_v1 sparkle zh->ko` (`15`) | CER / `spk_sim` | `0.4166` / `0.4936` | **`0.3243`** / **`0.4998`** | `-0.0923` / `+0.0062` |
| `ja_v1` (`75`) | `spk_sim` / CER | `0.3509` / `0.2207` | `0.3498` / `0.2305` | `-0.0011` / `+0.0098` |

- 盲听试听页：[voice-cue-14-m5-xling.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/voice-cue-14-m5-xling.html)（由 [build_voice_cue_14_m5.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/build_voice_cue_14_m5.py) 生成，`6` 组 `-20 dBFS` 随机盲序 A/B）。

---

## M6 原生男声四语种底座与纯 DSP 多基底路由（`7f1ac01`）

### 1. Stage 16 男声声库与路由架构

- **Stage 16 男声四语种声库（[build_male_multilingual_kb.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/build_male_multilingual_kb.py)）**：以非锁定中文男声 `SSB1863`（`F0=141.90 Hz`）为锚点，合并 8 位非锁定 AISHELL-3 中文男声（`100,252` token）、3 位 CMU-ARCTIC 英文男声 `aew`/`jmk`/`ksp`（`44,000` token）、并经纯 DSP 音域声道映射接入非锁定 JSUT 日语（`40,405` token）与 KSS 韩语（`42,000` token），严禁与任何锁定评估集交集（`zero_leakage_verified=true`），产出 `knowledge_male_native_stage16.npz`（`53.85 MiB` / `56,465,057 B`, `allow_pickle=False`, 共 `226,657` token）及 `male_s16_{zh,en,ja,ko}_{profile.json,pool.npz}`。
- **纯 DSP 多基底路由器（[base_selector.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/base_selector.py)）**：`MultilingualBaseRouter` 仅用轻量白盒特征 `(log_F0, F1-F3, chest_band_rel_8, Mel-DCT[1..12])` 在 `"sf"` / `"male"` / `"auto"` 及未来 N-base 间做实时选择；`base_policy="auto"` 将 `ascend_2`/`bdl`/`rms`/`ja:M2`/`ko:104`/`ko:118` 路由至 `male_s16`，女声与 `ja:M1` 仍保持 `sf_female_s15`（与 M5 达成 `wav_diffs=0` 位一致零回归）。

### 2. M6 锁定评测结果（`base_policy="auto"` vs M5, `med_rtf=0.1113 <= 0.12`）

| 评测子集 (`n`) | 指标 | M5 (`sf`) | M6 (`auto`) | 配对差 Δ (M6-M5) / 95% CI |
|---|---|---:|---:|---|
| `xling_v1` 全量 (`120`) | `asr_err` / `spk_sim` | `0.2127` / `0.3670` | **`0.1509`** / `0.3497` | **`-0.0617 [-0.0864, -0.0374]`** / `-0.0172` |
| `xling_v1` 男声 (`70`) | `asr_err` | `0.2145` | **`0.1087`** | **`-0.1058 [-0.1457, -0.0657]`**（错率腰斩） |
| `xling_v1` 锚定 (`90`) | `gap_closure` | `0.4484` | **`0.4672`** | `+0.0187 [-0.0080, +0.0468]` |
| `ja_v1` 全量 (`75`) | `spk_sim` / `gc` / CER | `0.3498` / `0.3361` / `0.2305` | **`0.3563`** / **`0.3446`** / `0.2579` | **`+0.0065*`** / **`+0.0085*`** / `+0.0273` |
| `ko_v1 multi_ko` (`60`) | CER / 男声 `104/118` CER | `0.3490` / `0.3755` | **`0.2876`** / **`0.2653`** | **`-0.0614 [-0.1112, -0.0108]`** / **`-0.1102*`** |
| 女声 / `sf_kss_50` | `wav_diffs` | — | **`0`（完全不变）** | `0.0` |

- 全量活跃测试 `202 passed, 1 skipped`；盲听页 [voice-cue-15-m6-multibase.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/voice-cue-15-m6-multibase.html)（[build_voice_cue_15_m6.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/build_voice_cue_15_m6.py)）。

---

## M7 零样本说话习惯抽取与迁移（`f7dff7f`）

- **说话习惯建模（[speaking_habit.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/speaking_habit.py)）**：`SpeakingHabitProfile` 仅依赖 DSP 分帧特征（`0.0 MB` ML）从参考音频抽取语速/停顿比、跨句 `F0` 倾斜趋势、重音对比、以及强度-声门倾角耦合等韵律习惯，以紧凑短键序列写入 `VoiceCloneProfile`（单句 JSON 严守 `< 8192 B` 预算），并在合成阶段按默认 `habit_strength=0.35`（`[0.0, 1.0]`）调制 `LarynxControl`。
- **M7 锁定门禁（`base_policy="auto", habit_strength=0.35`）**：
  - **`paired_timbre` 锁定集（`bdl/rms`, `n=20`）**：`target_sim` 由 `0.2774 -> 0.2860`（**`+0.0087 [+0.0022, +0.0152]`**），`margin` 由 `0.1994 -> 0.2065`（**`+0.0071 [+0.0013, +0.0130]`**），`both_identified` 由 `0.90 -> 0.95`，仅增 `med_rtf 0.1348 -> 0.1363`（`+0.0015`）。
  - **四语种全集（`320` 项，`sanity_fail=0`, `med_rtf=0.1373`）**：`xling_90 gap_closure` 升至 **`0.4720`**、`xling_120 asr_err` **`0.1515`**、`ko_multi_60` CER 降至 **`0.2741`**、`sf_kss_50` 保持 `0` WAV 差异。
  - 盲听页 [voice-cue-16-m7-imitation.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/voice-cue-16-m7-imitation.html)（[build_voice_cue_16_m7.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/build_voice_cue_16_m7.py)）。

---

## M8 非神经容量缩放与 HQ 测试时闭环精修（`7955623`）

### 1. 非神经缩放场与闭环 DSP 精修

- **容量缩放音色场（[scaled_timbre_field.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/scaled_timbre_field.py)、[scaled_timbre_field_m8_n30.npz](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/scaled_timbre_field_m8_n30.npz)）**：用 `30` 位非锁定多语种说话人训练 `32` 软声学状态 + `48` 维固定种子 `RFF`（解析法闭式岭回归 `np.linalg.solve`，无神经网络权重，`436.2 KB` / `446,709 B`），并采用局部 `K=8` 近邻对比残差（`contrast_w=0.75`）与分频段清晰度钳位；`load_default_scaled_timbre_field()` 优先检查 `hq_packs/scaled_timbre_field_hq.npz`，未提供时回退内建 `n30` 模型。
- **闭环精修与组合护栏（[hq_refine.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/hq_refine.py)、[renderer.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/renderer.py)）**：暴露 `quality_tier: "realtime" | "hq"`，默认 `"realtime"` 保持与 M7 **100% 位一致（`0` WAV 差异）**；`"hq"` 运行缩放场 + `hq_refine`（反蜂鸣 `2.5–5 kHz` BAP 下限、`en/ja/ko` `<=0.70 st` F0 斜率限幅、严格线性功率守恒与接缝校验）。

### 2. 无泄漏 Dev 缩放曲线与组合调优（[probe_m8_scaling_curve.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/probe_m8_scaling_curve.py)）

| 配置标签 | `N_spk` / `n_states` / `RFF` | 模型体积 | 拟合耗时 | Dev `Mel-LSD` (dB) | Dev `ECAPA` | Dev `asr_err` | `med_rtf` |
|---|---|---:|---:|---:|---:|---:|---:|
| `p3c_base` | `0 / 0 / 0` | `0.0 KB` | `0.0 s` | `7.5864` | `0.3199` | `0.2407` | `0.0222` |
| `n6_k32_rff48` | `6 / 32 / 48` | `149.2 KB` | `0.335 s` | `7.5971` | **`0.3324`** | `0.2664` | `0.0275` |
| `n15_k32_rff48` | `15 / 32 / 48` | `256.8 KB` | `0.781 s` | `7.6064` | `0.3319` | `0.2522` | `0.0274` |
| `n30_k32_rff48` | `30 / 32 / 48` | `436.2 KB` | `1.515 s` | `7.6436` | `0.3303` | `0.2587` | `0.0274` |
| `n30_k16_rff48` | `30 / 16 / 48` | `255.2 KB` | `0.997 s` | `7.6374` | `0.3291` | `0.2828` | `0.0267` |
| `n30_k64_rff48` | `30 / 64 / 48` | `798.3 KB` | `2.842 s` | `7.6482` | `0.3309` | `0.2769` | `0.0285` |
| `n30_k32_rff0` | `30 / 32 / 0` | `416.1 KB` | `1.368 s` | `7.6441` | `0.3303` | `0.2548` | `0.0269` |
| `n30_k32_rff48_beta05` | `30 / 32 / 48` (`cw=0.50`) | `436.2 KB` | `1.489 s` | **`7.4345`** | `0.3193` | **`0.2124`** | `0.0276` |
| **`n30_cw075_g015_075_k8`（入选）** | `30 / 32 / 48` (`k=8, cw=0.75`) | **`436.2 KB`** | `1.546 s` | **`7.4923`** | **`0.3276`** | **`0.2231`** | **`0.0309`** |

- **M8 组合 Dev 调优结论（6 位非锁定 Dev 目标）**：`hq_beam_only` (`pw=0.45`) 会因上下文扩检拉高错率（`0.1828 -> 0.2396`）并降低相似度（`0.3312 -> 0.3236`），故默认 `eff_pw = 0.0`（保留显式 `prior_weight > 0` opt-in）并将缩放场叠加护栏设为 `g_lo=0.0, g_mid=0.60, g_hi=0.0` 配合 `hq_refine`（`iters=0` 防双推与防电音护栏），在 Dev 上同时将 `Mel-LSD` 由 `6.9424 -> 6.9149`、`ECAPA` 由 `0.3312 -> 0.3370`（`med_rtf = 0.1140`）。

### 3. M8 锁定门禁对比（`quality_tier="hq"` vs M7 `realtime` / M6 / M5 / M4）

`320` 项锁定 `hq` 评测 **`sanity_fail = 0`**、**`med_rtf = 0.1097`**（远低于 `<= 0.35` 预算，`p90_rtf = 0.1500`）；`paired_timbre` `m8_hq`（40 项）`med_rtf = 0.1161`；全量活跃测试 **`215 passed, 1 skipped`**（AST `1 passed`）。

| 评测集 (`n`) | 指标 | M8 `hq` | vs M7 `realtime` (95% CI) | vs M6 / M5 / M4 |
|---|---|---:|---|---|
| `paired_timbre` (`20`) | `Mel-LSD` (dB) | **`6.3109`** | **`-0.0728 dB`** (`6.3837`) | — |
| `paired_timbre` (`20`) | `target_sim` | **`0.2949`** | **`+0.0089 [+0.0024, +0.0146]`** (`0.2860`) | — |
| `paired_timbre` (`20`) | `margin` | **`0.2219`** | **`+0.0154 [+0.0101, +0.0206]`** (`0.2065`) | — |
| `xling_120` (`120`) | `asr_err` / `spk_sim` | **`0.1477`** / **`0.3532`** | `-0.0038` / `+0.0038` (`0.1515 / 0.3495`) | vs M4: `asr -0.0842*` (`0.2319`) |
| `xling_male` (`70`) | `spk_sim` | **`0.2934`** | **`+0.0063 [+0.0004, +0.0125]`** (`0.2870`) | — |
| `xling_90` (`90`) | `gap_closure` | **`0.4790`** | `+0.0070` (`0.4720`) | `0.4672 / 0.4484 (+0.0306*) / 0.4514` |
| `ja_75` (`75`) | `spk_sim` / `gc` / CER | **`0.3617`** / **`0.3479`** / **`0.2644`** | **`+0.0103*`** / **`+0.0120*`** / `-0.0080` | `0.3563 / 0.3498 / 0.3509` |
| `ko_sf_kss_50` (`50`) | CER | **`0.1486`** | `0.0000` (`0` WAV diffs) | vs M4: **`-0.0645*`** (`0.2130`) |
| `ko_multi_60` (`60`) | `spk_sim` / CER | **`0.3576`** / **`0.2709`** | **`+0.0164*`** / `-0.0033` | vs M4: CER **`-0.1036*`** (`0.3745`) |

- 盲听试听页：[voice-cue-17-m8-scaling.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/voice-cue-17-m8-scaling.html)（[build_voice_cue_17_m8.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/build_voice_cue_17_m8.py)）。

---

## M9 工程集成、百人 Stage-2 工具链与终版盲听（`hq_packs` + WebUI + Final Showcase）

1. **Stage-2 百人多语种缩放包构建器（M9a：[fetch_multispk_scaling_corpora.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/fetch_multispk_scaling_corpora.py)）**：
   - 支持从外部获取并校验 `VCTK`（EN）、`AISHELL-3`（ZH）、`JVS`（JA）与 `Zeroth-Korean train`（KO），通过硬零泄漏过滤器（强制剔除 `42` 个锁定说话人别名、`100` JSUT + `100` KSS 留出条目与 `444` 句锁定文本）生成 `exp_20_pybot_larynx/multilingual/hq_packs/scaled_timbre_field_hq.npz`（`allow_pickle=False`、`0.0 MB` ML，已 `.gitignore`；默认仓内不预置，回退 `scaled_timbre_field_m8_n30.npz`）。
   - 本地 `42` 位非锁定说话人干跑 `--check-local --dry-run` 已验证 `zero_leakage_verified=true`；需联网扩展至 100+ 说话人时在允许访问外部网络的本机环境执行：
     ```powershell
     D:\Anaconda\python.exe -B exp_20_pybot_larynx/multilingual/fetch_multispk_scaling_corpora.py --fetch --corpora vctk aishell3 jvs zeroth_korean --proxy http://127.0.0.1:7892 --build-hq-pack
     ```
2. **WebUI 多语种 M9 控制项（M9b：[presets.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/pybot_webui/presets.py)、[engine.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/pybot_webui/engine.py)、[index.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/pybot_webui/static/index.html)）**：
   - `studio` 模式保持 100% 向后兼容；`multilingual_s13` 模式新增 `quality_tier`（`realtime | hq`）、`base_voice_policy`（`auto | female_sf | male_s16`）与 `habit_imitation_strength`（`0.0–1.0`，默认 `0.35`），并在合成列表标注实际应用的 `base_id` 与 `quality_tier`。
3. **全系列盲听入口索引（M4.5–M9）**：
   - **M5（Stage 15 中/韩清晰度修复）**：[voice-cue-14-m5-xling.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/voice-cue-14-m5-xling.html)
   - **M6（男声 Stage 16 + 自动多基底路由）**：[voice-cue-15-m6-multibase.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/voice-cue-15-m6-multibase.html)
   - **M7（零样本说话习惯迁移）**：[voice-cue-16-m7-imitation.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/voice-cue-16-m7-imitation.html)
   - **M8（非神经容量缩放 + HQ 闭环精修）**：[voice-cue-17-m8-scaling.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/voice-cue-17-m8-scaling.html)
   - **M9 终版跨代盲测（M4/P3c 基线 vs M8/M9 `hq` 7 组全语种对照）**：[voice-cue-18-m9-final.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/voice-cue-18-m9-final.html)（由 [build_voice_cue_18_m9.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/build_voice_cue_18_m9.py) 生成，`6,725,260 B`，盲测答案键保存于 gitignored `exp_20_pybot_larynx/samples/m9_final/blind_key.json`）。

---

## M10–M13 外部开源标尺对标、280 人局部分段专家、深韵律与四音区 Opt-In（100% ZH+EN；JA/KO 零改动冻结）

> **核心不变量**：`0.0 MB` 神经网络权重（`test_runtime_has_no_neural_imports.py` 持续 `1 passed`），`allow_pickle=False`，严守 zero-leakage；`JA`（`75` 句）与 `KO`（`125` 句）在 M11/M12/M13 所有门禁中均维持 **`0/200` WAV 差异**（完全冻结）。完整分析与逐人逐项指标见 [zh-en-ceiling-and-tts-benchmark.md](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/zh-en-ceiling-and-tts-benchmark.md)。

1. **M10 外部开源 TTS 云端横评（[run_m10_kaggle.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/cloud/kaggle_m10_ext_tts/run_m10_kaggle.py) + [score_m10_outputs.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/bench_external/score_m10_outputs.py)）**：
   - Kaggle 端成功产出 **`piper`**（CPU 非克隆：`210/210`, `244.46 MB`, `med_rtf=0.0613`, `paired_timbre target_sim=0.0643`, `xling_120 spk_sim=0.1344`, `zh_cer=0.0977 / en_wer=0.0765`）与 **`f5_tts`**（T4 `cuda_fp16` 零样本标尺：`210/210`, `4,286.27 MB`, `2,478.72 MB` VRAM, `med_rtf=0.6603`, `xling_120 spk_sim=0.6116`, `zh_cer=0.0373 / en_wer=0.0870`, `paired_timbre target_sim=0.6816`, `switch_margin=1.2191`）；`kokoro` 与 `openvoice_v2` 在 Kaggle 因 `misaki[zh,en]` 安装失败与缺少 `python3-venv` 未产出 (`0/210`)。
   - **`PyBot C0` (`0.7224`, `switch_margin=1.2880`) 超越 `F5-TTS` (`0.6816`, `1.2191`)**：证明 `TrueHarmEnv + larynx_v2` 纯 DSP 声码器本身无音色天花板短板，差距全部来自文本预测音色/韵律/音区端。
2. **M11 Stage-17 四音区 ZH+EN 原生底座（[build_zhen_multiregister_bases.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/build_zhen_multiregister_bases.py) + [base_selector.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/base_selector.py) — Opt-In）**：
   - 基于 `AISHELL-3 + VCTK + LibriTTS-R` 529 位非锁定说话人在 Kaggle 纯 DSP 构建 `zhen_male_bass`（`111.17 Hz`）、`zhen_male_baritone`（`141.91 Hz`）、`zhen_female_alto`（`194.85 Hz`）、`zhen_female_bright`（`235.72 Hz`）四底座。虽然 `sparkle EN`（`0.4239 -> 0.5053`）与 `ascend_17 ZH`（`0.3177 -> 0.3590`）音区对齐明显拉高，但多说话人池化仍使 `xling_120 asr_error` 由 `0.1477` 升至 `0.2413`（`paired_timbre target_sim` `0.2949 -> 0.2228`），因此默认 `base_policy="auto"` 保持 `sf`/`male` 清晰双底座，四音区保留为 opt-in `auto_multiregister` / `bass|baritone|alto|bright`。
3. **M12 280 人局部分段闭式岭专家（[local_expert_field.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/local_expert_field.py) — 晋升为默认 `hq`）**：
   - 在 `hq_packs/local_experts_zhen_200spk.npz`（`1.72 MB`, `allow_pickle=False`, `K=24` 调音专家 × `280` 非锁定 ZH+EN 说话人：`aishell3=141, vctk=108, libritts_r=31`）联合放开 `Mel[1..7]` + `[8..23]` 对比残差，在严格锁定门禁全面胜过 M9（`med_rtf=0.1240 <= 0.28`, `0/200` JA/KO 差异）：
     - `xling_120 spk_sim`：**`0.3532 -> 0.3613`**（**`+0.0080`**, 95% CI **`[+0.0063, +0.0096]`**），`xling_90_gc`：**`0.4790 -> 0.4996`**（**`+0.0206`**, CI `[+0.0162, +0.0254]`），`asr_error` `0.1477 -> 0.1532`（CI 含 0）。
     - `paired_timbre`：**`both_identified 0.95 -> 1.00`**、`margin` **`0.2219 -> 0.2290`**（**`+0.0071`**, CI `[+0.0043, +0.0098]`；`rms` `0.1359 -> 0.1509`）、`switch_margin` `0.4438 -> 0.4580`、`Mel-LSD` **`6.3101 -> 6.3001 dB`**。
4. **M13 深韵律 / 10 分位 F0 CDF / 动态声门模仿（[speaking_habit.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/speaking_habit.py) + [renderer.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/renderer.py) — Opt-In `deep_habit=True`）**：
   - 开启 `deep_habit=True`（`hs=0.35`, `med_rtf=0.2364`）创下 PyBot 最高零样本相似度记录：`paired_timbre target_sim` **`0.2985`**（vs M12 `0.2931`）、`xling_120 spk_sim` **`0.3625`**、`xling_90_gc` **`0.5046`**，且 `xling_zh CER` 降至 **`0.0973`**；但因 `xling_120 asr_error` 相比 M12 上升 `+0.0065`（`0.1532 -> 0.1596`，超过 `+0.003` 默认晋升线），按晋升规则保留 `deep_habit=False` 为默认、`deep_habit=True` 为 opt-in。
5. **M10–M13 系列盲听页索引（全部去剧透 `-20 dBFS`）**：
   - **M10 外部标尺对照（`PyBot M9 / C0 / Real / F5-TTS / Piper`）**：[voice-cue-19-ext-benchmark.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/voice-cue-19-ext-benchmark.html)
   - **M11 v4 四音区门禁**：[voice-cue-20-m11-multiregister.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/voice-cue-20-m11-multiregister.html)
   - **M12 280 人局部分段专家门禁**：[voice-cue-21-m12-experts.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/voice-cue-21-m12-experts.html)
   - **M10–M13 六系统终极盲听对决（`Real / F5-TTS / Piper / M9 / M12 / M13`）**：[voice-cue-22-m13-showdown.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/voice-cue-22-m13-showdown.html)（答案键 `exp_20_pybot_larynx/samples/m13_locked/blind_key_showdown.json`）

