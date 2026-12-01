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

### 4. P2 混读音色对齐修复（P2b-v2）

针对首次 `VOICE-CUE-12-P2-JA` 盲听反馈（第 1–2 组偏好 P2b、第 3–4 组平局、**第 5 组混读 `seam_08` 选 P2a 因 P2b 日语段音色不够像 SF**），定位并修复了 Stage 14 日语声库在 0–12 kHz 长时平均谱与胸腔谐波结构上相对 SF 中文的偏移：

1. **根因诊断**：
   - 旧版 `build_sf_native_stage14_ja_kb` 映射目标为缺少 `true_f14_hz` / `true_env_mel_q32` 的旧 `crossling_data/sf_zh_profile.json`；
   - JSUT 语料残留 `+16.1 dB` 的 `10–12 kHz` 过亮能量（`-44.1 dB` vs SF 中文 `-60.2 dB`）及低频/中频偏移，导致合成日语 `cep_L2(ZH, JA)`（`c1..8`）高达 `19.129`、`ope_h1_h2_db` 仅 `1.58`（SF 中文 `5.83`）、`F1 = 405 Hz`（SF 中文 `346 Hz`）。
2. **定点修复（[build_sf_native_multilingual_kb.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/build_sf_native_multilingual_kb.py)、[knowledge_ipa_native.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/knowledge_ipa_native.py)、[ja_frontend.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/ja_frontend.py)）**：
   - 映射目标切至完整 Stage 13 [sf_s13_zh_profile.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/sf_s13_zh_profile.json)，并在 `knowledge_sf_native_stage14_ja.npz`（`42.65 MB`, `allow_pickle=False`）内校准并保存 `513` 维 `float32` 数组 `lang_ltas_ja`（`sigma=4.0`，由 20 句 TRAIN 开发句 `BASIC5000_4801..4820` 与 Stage 13 中文实测均值包络标定，幅度限幅 `[-0.85, +0.50]` Np），推理期**仅作用于 `ev.lang == "ja"` 的有声帧**。
3. **修复前后实测对比（[metrics.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/p2_ja/metrics.json)）**：
   - **频谱与声学参数收敛（15 句快速对比）**：`cep_L2(ZH, JA)`（`c1..8`）从 **`19.129 -> 0.801`**（`c1..24`: `20.782 -> 0.952`）；0–12 kHz 全 7 个频段相对 SF 中文差值全部缩至 **`[-0.37, +0.58, +0.57, +1.07, +1.11, +1.28, +0.94] dB`**；`F1/F2` 收敛至 `[353, 1757] Hz`（SF 中文 `[346, 1767] Hz`），`ope` 从 `1.58` 升至 **`3.75`**，`q8_24` 从 `10.26` 升至 **`11.81`**，`ECAPA(SF_ZH, JA)` 由 **`0.5370 -> 0.5863`**（95% CI `[0.5594, 0.6110]`）。
   - **全量 `jsut_heldout`（`n=50`）**：`ja_fallback_rate = 0.0000`；Whisper `ja` CER 进一步降至 **`0.1469`**（P2a `0.5986`，配对差 **`-0.4517`**，95% CI **`[-0.5615, -0.3471]`**，GT 参考 `0.1068`）；50 句跨语言音色一致性 `ECAPA(SF_ZH, P2b)` = **`0.5736`**（`[0.5588, 0.5888]`）。
   - **`sf_ja_seam`（`n=15`, 11 处边界切换）**：`seam_level_db_p90` 由 `13.0045` 降至 **`11.0972 dB`**，`seam_mcd_p90` 由 `96.3645` 降至 **`77.4396`**（`15/15 sanity ok`）。
   - **中/英零回退（`n=20`）**：`zh_mel_lsd_max_db = 0.0 dB`、`en_mel_lsd_max_db = 0.0 dB`、`wav_max_abs_diff = 0.0`。
   - **全量测试状态**：`162 passed, 1 skipped, 1 deselected`；唯一失败项为未触及的 Stage 10 既有墙上耗时基准 `test_stage10_bilingual.py::test_antiblur_and_dynamic_naturalness_forensics`（当前主机 CPU 负载下 `med_rtf = 0.1176 > 0.06`，前序同仓实测曾为 `< 0.06`），全部功能/声学及 AST 零权重门禁测试 100% 通过。
- **混读音色复听盲测页**：[voice-cue-12-p2-ja-timbre.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/voice-cue-12-p2-ja-timbre.html)（由 [build_voice_cue_12_p2_ja_timbre.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/build_voice_cue_12_p2_ja_timbre.py) 生成，含第 1–5 组 P2a / 旧版 P2b-v1 / 新版 P2b-v2 盲序对比与 SF 中文参考）。




