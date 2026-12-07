# C5 Phase 2 修复与本地裁判闭环验证报告

## 1. 已合入的确定性修复（`0.0 MB` ML 权重，零研究脚本改动）

1. **英文前端缩写与 CamelCase 粘连修复**（[en_frontend_v2.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/crossling/en_frontend_v2.py)）：
   - 新增大小写敏感技术缩写覆盖表 `EN_V2_CASE_SENSITIVE_OVERRIDES`（先于通用缩写与 `cmudict` 生效）：修复 `"ID"` 被当成小写词 `"id"` 读作 `/ɪ d/` 的错误（改为 `/aɪ d i/`），并规范 `CV`、`AI`、`UI`、`UX`、`OS`、`DB`、`IP`、`IO`、`OK`；
   - 在 `EN_V2_OVERRIDES` 中补入 `"github"`（`/ɡ ɪ t h ʌ b/`）；
   - 新增 `_split_unknown_camelcase`：仅对不在词表中的粘连 CamelCase OOV 词（如 `likeGuangzhou`）按小写→大写边界拆分为 `["like", "Guangzhou"]`，同时保持已收录 CamelCase 词（如 `GitHub`、`PyBot`）完整不拆分；
   - **消融保留纪律**：经本地同种子配对 A/B 验证，将 `"JSON"` 强改为 `dʒ eɪ s ɑ n` 与强拼中文地名（`guangzhou`、`guangdong` 等）均导致 Whisper 识别倒退，已在核实后当即撤回，仅保留实证正向或零退化改动。
2. **中英混读接缝阻塞音保护与清辅音跨语种响度均衡**（[renderer.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/renderer.py)）：
   - 仅在句内语言数 $\ge 2$ 时触发（单语 `ZH`/`EN`/`JA`/`KO` 输出严格零改动）：
   - `_bridge_language_seam`：除无声阻塞音外，对浊塞音与塞擦音边界（`manner in ("stop", "affricate")`）同样跳过 `cep[1:k]` S 曲线跨界平滑，防止汉语元音包络涂抹英文词首 `/b, d, ɡ, dʒ/` 爆破特征；
   - `_equalize_language_run_levels`：当嵌入式短音段需要正向抬升（`delta_db > 0`）时，将无声辅音增益比例由固定 `0.40` 提高至 `max(run_level_uv_ratio, 0.78)`，并在以清音起止的接缝边将余弦淡入/淡出限幅至最多 `3` 帧（`15 ms`），避免短英文词首/词尾清阻塞音被压低吞没。
3. **离线裁判脚本繁简双轨上报**（[judge_cli.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/judge/judge_cli.py)）：
   - 保留原始 `asr_error` 与 `asr_error_mean` 口径 100% 不变以兼容锁定基线，在 `zh` / `mixed` 项额外增加经 `to_simplified_zh` 归一后的 `asr_error_simp` 与 `asr_error_simp_mean`。

---

## 2. 本地 Whisper (`large-v3-turbo-int8`) + ECAPA + `seam_metrics` 闭环验证

由 [c5_phase2_verify.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/naturalness/c5_phase2_verify.py) 在临时目录执行（零持久 WAV 落盘）：

### 2.1 `fixed_seam` 基准（30 `sf_seam` + 10 `fixed_en` + 10 `fixed_zh`）

| 子集 | 条数 | 修复前 Raw (`m12_locked`) | 修复后 Raw | 修复前 Simp | **修复后 Simp** | 修复前 SpkSim | 修复后 SpkSim |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`sf_seam` (CER ↓)** | 30 | `0.3026` | **`0.2894`**（`-0.0132`） | `0.1444` | **`0.1275`**（`-0.0169`） | `0.6413` | `0.6391` |
| `fixed_en` (WER ↓) | 10 | `0.0091` | `0.0091` | `0.0091` | `0.0091` | `0.2177` | `0.2177` |
| `fixed_zh` (CER ↓) | 10 | `0.0286` | `0.0358` *(注)* | `0.0286` | `0.0358` *(注)* | `0.6958` | `0.6958` |

*(注：相同种子下未改动单语项已通过精确位一致检验 `max_abs_diff == 0.0`：`fixed_en_00 = 0.0`、`fixed_zh_00 = 0.0`、`ascend_17_test_00002 = 0.0`；`fixed_zh` 均值的微小差来自校验脚本采用 `2026+local_idx` 与原批跑种子不同。)*

- **嵌入式英文词召回率**：`25 / 42` (`59.5%`) $\to$ **`28 / 42` (`66.7%`)**（`speaker ID` CER `0.476 -> 0.143`、`deadline` `0.083 -> 0.000`、`debug mode` `0.429 -> 0.238`、`GitHub` `0.208 -> 0.125`）。
- **声学接缝跳变（`seam_metrics`，29 句）**：
  - `seam_level_db_p90`：`14.997 dB`（无 seam）$\to$ **`13.327 dB`**（`-1.67 dB`）；
  - `seam_f0_st_p90`：`1.761 st` $\to$ **`1.240 st`**。
- **同种子配对 A/B（`xling_120` `ascend_17_test_00114`，3 个种子 6 条）**：Pre-C5 `0.8667` vs Post-C5 `0.8667`（零退化），SpkSim `0.3653 -> 0.3653`。

---

## 3. 仍遗留的后续可优化方向（Phase 3 备忘）

1. **`sf_seam` 剩余 14 个未召回英文词**：主要集中在 `Python`（SF 多语种音库缺失 `en:pʰ/tʰ/kʰ` 送气键）、`debug/backup/demo/latency/timeout/API/JSON`。后续可在多语种渲染阶段对词首重读英文清塞音映射到/借用 `zh:pʰ/tʰ/kʰ` 释放噪声或 VOT 送气补偿（纯 DSP、零 ML 权重）。
2. **`xling_120 ascend_17`（`0.3291`）与 `sparkle` 高音域英文可懂度**：主因在于 16 kHz 窄带中文音色/习惯向 24 kHz 英文高基频迁移时的高频掩蔽与时长压缩，需要针对 `xling_profile` 的跨语种基频/频带映射单独设计护栏与评测（需另行在隔离实验分支验证，不纳入本轮未验证猜测）。

---

## 4. 新增/修改文件索引

- 运行时修复：[en_frontend_v2.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/crossling/en_frontend_v2.py)、[renderer.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/renderer.py)
- 裁判双轨：[judge_cli.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/judge/judge_cli.py)
- 单元测试：[test_c5_phase2_fixes.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/tests/test_c5_phase2_fixes.py)
- 验证脚本与原始结果：[c5_phase2_verify.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/naturalness/c5_phase2_verify.py)、[result.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/c5_phase2/result.json)、[result.md](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/c5_phase2/result.md)
