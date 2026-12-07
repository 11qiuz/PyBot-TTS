# C5 生产债务治理与跨语种缺陷审计报告（Phase 1）

## 1. 运行时代码解耦完成（`CURRENT.md §4`）

在不移动、不重命名、不修改任何现有冻结研究脚本（遵循 [CURRENT.md](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/CURRENT.md) §6 的 SHA256 协议锁定要求）的前提下，已完成现役运行时代码与 `probe_*` / `verify_*` 研究脚本的完全解耦：

- **新建正式库模块**：[calibration_utils.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/calibration_utils.py)（`0.0 MB` ML，无任何 `probe_*` / `verify_*` 导入），提供与原研究实现逐位等价的 `read_wav_24k`、`rms_norm`、`active_slice`、`measured_controls`、`FrameMap`、`frame_map`、`alignment_features`、`output_shape`、`build_calibration_model`。
- **已切换至正式库的 5 个现役文件**：
  - [english_voice.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/english_voice.py)
  - [zh_output_calibration.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/zh_output_calibration.py)
  - [bilingual_id_common.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/bilingual_id_common.py)
  - [prosody_style.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/prosody_style.py)
  - [unit_selection.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/unit_selection.py)
- **自动化守卫**：[test_c5_runtime_decoupling.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/tests/test_c5_runtime_decoupling.py) 通过 AST 扫描确认现役入口、WebUI 与核心多语种/克隆模块（含函数内惰性导入）**零 `probe_*` / `verify_*` 导入**，并验证全部分离函数与冻结研究脚本在 `1e-12` 精度内数值一致。

---

## 2. `sf_seam`（30 句中英混读，锁定 `CER = 0.3026`）取证拆解

针对 [fixed_seam/judge.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/m13_locked/fixed_seam/judge.json) 中的 `m12_hq_sf_seam`（30 句）离线复核与内存控制流跟踪（零 WAV 落盘）：

| 指标 / 维度 | 实测数值 | 说明与根因 |
|---|---:|---|
| **锁定原始 CER** | **`0.3026`** | Whisper 输出大量繁体中文（`這個`、`腳本`、`電腦`、`錯誤`），而参考文本为简体 |
| **繁转简归一化 CER** | **`0.1444`** | **52.3%（`-0.1582`）的 CER 来自繁简书写体不对齐**（评测记分器假阳性膨胀） |
| **纯中文段（繁转简后）CER** | `0.0918` | 其余误差主要发生在中英切换前后与嵌入式英文词汇 |
| **嵌入式英文词召回率** | **`25 / 42` (`59.5%`)** | 17 个高频词被 ASR 识别失败：`Python, deadline, sync, blue, latency, debug, mode, GitHub, demo, speaker, ID, trip, timeout, baseline, backup, API, JSON` |

**三大真实物理与前端缺陷**：
1. **嵌入式英文响度严重偏低（`-4.93 dB` / 有声 `-5.35 dB`）**：在 `synthesize_multilingual_native(..., quality_tier="hq", base_policy="auto")` 实际渲染帧上，即便开启了 `SeamParams.run_level_eq=True`（上限 `+4.8 dB`），英文音段均值仍比周围中文低 `5.35 dB`（最差达 `-14.03 dB`），导致英文短音词在连续汉语语流中被吞没（如 `latency -> VC`、`backup -> APP`、`demo -> M`）。
2. **SF 多语种音库缺少英文送气清塞音键（`pʰ / tʰ / kʰ`）**：`knowledge_sf_native_stage15_ko.npz` 的 `zh:` 前缀同时包含 `p/pʰ, t/tʰ, k/kʰ`，但英文前缀仅有未送气的 `p, t, k`（`pʰ=False, tʰ=False, kʰ=False`）。实测 `Python`、`timeout`、`speaker` 等词首重读清塞音无强送气爆破，直接导致 Whisper 将 `Python` 听成 `白號`（`/b/`）。
3. **混读英文缩写词 G2P 错误**：`en_frontend_v2.plan_en_v2` 对全大写缩写缺少缩写读音拦截，例如 `ID -> ɪ d`（导致 `speaker ID` 被听成 `stickerage`）、`JSON -> dʒ eɪ ɛ s oʊ ɛ n`（未停顿拼读也未按常规词读作 `dʒ eɪ s ɑ n`，被听成 `JSOA`）。

---

## 3. `xling_120` 英文子集（70 句，`m12_locked WER = 0.1882` / `m13_locked = 0.2041`）拆解

针对 [m12_locked/p3/judge_xling.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/m12_locked/p3/judge_xling.json) 与 [m13_locked/p3/judge_xling.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/m13_locked/p3/judge_xling.json) 及本地注册音频实测克隆诊断：

### 3.1 按说话人分布
| 说话人 | 样本数 | `m12` WER ↓ | `m13` (`deep_habit`) WER ↓ | 路由底座 | `m12` Spk Sim | 观察到的特征 |
|---|---:|---:|---:|---|---:|---|
| **`ascend_17`** | 20 | **`0.3291`** | **`0.4019`** | `sf`（女声） | 0.3353 | 口语填充词密集、中文专名/粘连词 OOV，且高基频/习惯迁移动作扩大了清晰度退化 |
| `ascend_2` | 20 | 0.1920 | 0.1748 | `male`（男声） | 0.4010 | 包含 `um so um`、`cv` 等口语短句 |
| `sparkle` | 10 | 0.1401 | 0.1589 | `sf`（女声） | 0.4319 | 全部为规范朗读英文句，但 `F0 = 281.7 Hz` 高音域下部分辅音可懂度下降 |
| `bdl` | 10 | 0.0984 | 0.0900 | `male`（男声） | 0.4104 | `F0 = 123.9 Hz`，较稳健 |
| `rms` | 10 | **0.0367** | **0.0267** | `male`（男声） | 0.2441 | `F0 = 95.0 Hz`，同一声学底座英文清晰度极高 |

### 3.2 按误差来源分类（`m12_locked` 70 句）
| 误差类别 | 句数 | 平均 WER ↓ | 占全部 EN 误差比例 | 典型例子 |
|---|---:|---:|---:|---|
| `standard_en_sentence` | 65 | `0.1483` | **73.2%** | 主要集中在 `ascend_17`（如 `unlimited time -> I'm limited to time`, `my the performance...`）与 `sparkle` |
| `short_disfluency_filler` | 2 | `0.8000` | **12.1%** | `um doing homework and um um unlimited uh exams`、`um so um`（`um/uh` 短填充词误识拉高句级 WER） |
| `chinese_proper_noun_oov` | 2 | `0.6667` | **10.1%** | `Guangzhou -> ɡ w æ ŋ z u`、`Guangdong -> ɡ w æ ŋ d ɔ ŋ`（用纯英文 G2P 硬拼汉语拼音地名） |
| `concat_token_oov` | 1 | `0.6000` | **4.6%** | `likeGuangzhou`（CamelCase 粘连词未切分且带中文专名） |

---

## 4. 下一步 C5 Phase 2 修复优先级（仅针对可验证、纯 DSP 确定性修复）

1. **P0 — `sf_seam` 嵌入式英文可懂度与响度修复**（纯确定性 DSP + 前端词表）：
   - 在 `multilingual/renderer.py` 放开或修正 `run_level_eq` 对短嵌入式英文音段的响度补偿上限与估算基准（当前 `-5.35 dB` 残差明显大于 `+4.8 dB` 限幅能力）；
   - 为 `en_frontend_v2.py` 补全常见大写技术缩写词规则（如 `ID -> AY1 D IY1`, `JSON -> JH EY1 S AA0 N` / 分字规范）及 CamelCase 边界拆分（修 `likeGuangzhou`）与常见中国城市英文拼写词条；
   - 修复多语种渲染对英文词首重读无声塞音 `/p, t, k/` 缺失送气段（`pʰ, tʰ, kʰ`）或声源送气/VOT 补偿问题（可利用现有 `zh:pʰ/tʰ/kʰ` 释放特征或 VOT 送气噪声机制，不引入任何 ML 权重）。
2. **P0 — 评测脚本 `tools/judge/judge_cli.py` 繁简规范化（仅作额外对照字段，不篡改锁定对比口径）**：
   - 在 CER 评估中增加繁简统一对照指标 `cer_simp`，防止 Whisper 繁简输出差异掩盖真实的 `0.1444` 声学与接缝误差。
3. **P1 — `ascend_17` / 女声跨语种克隆英文清晰度根因排查与保护**（针对 `xling_120` 占 73.2% 误差的常规句）。

---

## 5. 本轮产出与验证

- 审计脚本：[c5_xling_seam_audit.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/naturalness/c5_xling_seam_audit.py)
- 审计单测：[test_c5_xling_seam_audit.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/naturalness/test_c5_xling_seam_audit.py)
- 原始结果（gitignored）：[result.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/c5_audit/result.json)、[result.md](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/c5_audit/result.md)
