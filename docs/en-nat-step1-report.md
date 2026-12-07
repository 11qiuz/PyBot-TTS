# 独立修复验证与纯英文自然度第 1 步（4 组诊断对照）报告

## 一、两项前置独立修复核验

### 1. 多语种模式（`multilingual_s13`）「模仿基频音高」与「匹配语速节奏」开关修复
- **根因定位**：[engine.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/pybot_webui/engine.py) 调用 `synthesize_multilingual_native` 时未透传 `vp.clone_f0` 与 `vp.clone_rate`，同时 [xling_profile.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/xling_profile.py) 与 [renderer.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/renderer.py) 内将 `clone_f0` 硬编码为 `True`、且语速停顿始终按 `habit_strength=0.35` 固定路径缩放，导致开关前后 WAV 字节完全相同。
- **修复内容**：
  - [xling_profile.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/xling_profile.py)：为 `_clone_single_run` 与 `apply_xling_clone_to_control` 新增默认 `clone_f0: bool = True` 并透传至全部 3 处 `apply_clone_to_control`。
  - [renderer.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/renderer.py)：为 `build_multilingual_native_utterance` 与 `synthesize_multilingual_native` 新增 `clone_f0: bool | None = None`、`clone_rate: bool | None = None`（`None` 时保持现有 `params=None` 直调行为完全 bit-identical）；当 `clone_rate=True` 时按目标与底座的 `syllable_rate_hz`/`mean_pause_ms` 比例调整语速与停顿，当 `clone_rate=False` 时保持用户语速与停顿不受 `habit_strength` / `deep_habit` 覆盖；当 `clone_f0=False` 时跳过基频迁移与 CDF 移调。
  - [engine.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/pybot_webui/engine.py)：`multilingual_s13` 分支显式透传 `clone_f0=bool(vp.clone_f0)` 与 `clone_rate=bool(vp.clone_rate)`。
- **实测结果**（真实 `LarynxStudioEngine.synthesize_segment` + `bdl` 档案，`seed=123`）：
  - `clone_f0` 开关（固定 `clone_rate=False`）：`base_voice_policy="auto"` 下 `same_bytes=False`，`f0_median_hz` 从 `122.37 Hz -> 141.86 Hz`，时长保持 `3.450s -> 3.450s`；`base_voice_policy="female_sf"` 下 `same_bytes=False`，`f0_median_hz` 从 `123.91 Hz -> 227.63 Hz`，时长保持 `3.200s -> 3.200s`。
  - `clone_rate` 开关（固定 `clone_f0=True`）：`same_bytes=False`，时长由 `3.450s -> 3.085s`；加快/放慢档案呈严格单调变化（`fast 2.760s < off 3.450s < slow 4.040s`）。
  - 回归单测：[test_multilingual_clone_toggles.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/tests/test_multilingual_clone_toggles.py)（`3 passed`）。

### 2. C5 第 2/3 阶段 `result.json` 路径对齐与整词召回计分修复
- **根因定位**：[c5_phase3_verify.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/naturalness/c5_phase3_verify.py) 原读取不存在的 `c5_phase2/summary.json`（实际为 [result.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/c5_phase2/result.json)），导致 `part_a.json` 中 30 条逐句对照的 `phase2_hyp` / `phase2_cer_simp` 全为 `null`；同时 [c5_phase2_verify.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/naturalness/c5_phase2_verify.py) 的 `_en_word_recall` 原用子串 `w.lower() in hyp_low` 而非整词边界匹配。
- **修复与回填结果**（[fix2_regression.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/c5_phase3/fix2_regression.json)）：
  - 改为整词 ASCII 边界正则 `(?<![A-Za-z])word(?![A-Za-z])`（兼顾中文紧邻混排如 `"用Python写"`）。
  - 回填 `part_a.json` 前后对照：`null_phase2_hyp_count` 从 **`30/30 -> 0/30`**；Phase 2 `sf_seam` `cer_simp = 0.1275`（raw `0.2894`）；整词 EN 召回 `M12 / Phase 2 / Phase 3 = 25/42 -> 28/42 -> 28/42`（与当前子串口径一致，未见额外假阳性；单测已补充 `"API"` vs `"rapid"`、`"mode"` vs `"DevModel"` 边界用例）。
  - 回归单测：[test_c5_phase3_fixes.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/tests/test_c5_phase3_fixes.py)。

---

## 二、纯英文自然度第 1 步：BDL 10 句四组诊断对照

- **复跑命令**：
  ```powershell
  D:\Anaconda\python.exe -X utf8 -B -m tools.naturalness.en_nat_step1
  ```
- **核心设计**（[en_nat_step1.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/naturalness/en_nat_step1.py)）：
  - **严格 `0.0 MB` 运行时神经网络**；所有 4 组经由真实 Studio 英文入口（`LarynxStudioEngine.synthesize_segment` -> Stage 10 -> `english_phone_transform` -> `_render_larynx_v2`），固定同一 `bdl` 12 条注册档案、`seed=2026`、`clone_f0=True, clone_rate=False`，再于每句活跃语音区做 `-20.0 dBFS` 同响度对齐。
  - **入口与对齐核验**：`10/10` 全部通过 GMM 强制对齐（`0` 失败），`10/10` 音素序列与 `plan_en_v2` 1 对 1 吻合（`0` 元数据回退），`10/10` 实测走过 `build_stage10_en_control`，且入 `_render_larynx_v2` 的 `log_env/f0_hz/bap/voiced` 与变换返回值逐元素一致（`all_vocoder_entry_verified=true`）。
  - **四组说明**（具体见 [summary.md](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step1/summary.md) 与 [results.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step1/results.json)）：
    - `G0_base`：原 Studio Stage 10 BDL 底座。
    - `G1_delivery`：沿 F5 边界做 `put_on_clock` 迁移停顿与音素时长，叠加以 PyBot 句内中位数为锚的相对 F0 走势（10/10 句后验相关性达 `1.000`）与 `energy_delta` 相对强弱起伏（RMS 约 `4.65–6.41 dB`）。
    - `G2_transition`：按 `G0` 自身音素边界对齐，仅在 `[p,t,k,b,d,ɡ] -> vowel` 释放到元音起音窗口（`outside_env_max_diff = 0.0`）借用相对元音核心的谱形/BAP 变化，并限制帧级突增避免爆破声破音（`s10` 共 3 处中 `p->ɪ@34` 因元音核心清音按规则跳过）。
    - `G3_both`：在 `G1` 自身 `f5_spans` 边界上叠加相同局部塞音-元音过渡模块。
- **匿名试听包**（不暴露任何条件名称）：
  - 交互式盲听页（支持导出 JSON 评分）：[listen_blind.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step1/listen_blind.html)
  - 对应盲听音频目录：[audio](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step1/audio)
  - 解盲密钥（试听后再看）：[blind_key.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step1/blind_key.json)

---

## 三、第 1 步揭盲、等毫秒对照与 1b / 1c 因子拆解结论

1. **第 1 步 4 组盲听揭盲（`n = 10`）与等毫秒审计**
   - 揭盲选择：`G3_both` **6 / 10**、`G0_base` **3 / 10**、`G1_delivery` **1 / 10**、`G2_transition` **0 / 10**（含停顿/读法 `7:3`，双侧二项检验 `p = 0.172` 未显著）；听感反馈：*"每种句子有两种读法，分不出好坏"*。
   - **G2 vs G3 等毫秒配对审计**（[step1_g2_g3_audit.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step2_pilot/step1_g2_g3_audit.json)，32 对塞音→元音、`1` 对跳过）：`G2` 窗长 `58.4 ms`（RMS `6.242 dB`），`G3` 因 F5 语速略快而窗长更短（`52.0 ms`，RMS `6.417 dB`）；取 `min(G2, G3)` 固定等毫秒窗（`48.6 ms`）后两者局部 RMS 分别为 `6.277 dB` vs `6.349 dB`，证实 `G3` 并不存在节奏拉伸放大局部改动的问题。

2. **第 1b 步：发声器表现力上限 + 全音素内运动验证（[en_nat_step1b_diag.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/naturalness/en_nat_step1b_diag.py)，`5` 句 `DIAG_KEYS`）**
   - 同时钟 Mel-LSD vs `F5_raw`（[results.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step1b/results.json)）：`G3_both = 6.473 dB`、`D_motion = 5.800 dB`、`C0_F5 = 3.004 dB`；整句 Mel-LSD vs `F5_raw`：`G0_base = 6.083 dB`、`G3_both = 6.193 dB`、`D_motion = 5.680 dB`、`C0_F5 = 3.059 dB`。
   - 盲听揭盲（`n = 5`）：**`C0_F5` `4/5`**、`D_motion` `1/5`、`G0_base` `0/5`、`G3_both` `0/5`，且 **5/5 评价为接近 F5（`close_to_f5`）**——直接证明 PyBot 现役发声器 `_render_larynx_v2` 的表现力上限**不是瓶颈**。

3. **第 1c 步：谱形 vs `bap`/清浊拆解（[en_nat_step1c_split.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/naturalness/en_nat_step1c_split.py)，`5` 句 `DIAG_KEYS`）**
   - 为 `S_env_noglob`（`G1` 读法 + 去全局 LTAS 后的全音素相对耦合谱包络，保留原 `bap` 与清浊边界）与 `S_env_bap`（再加 F5 相对 `bap` 与清浊边界）；[results.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step1c/results.json) 实测同时钟 Mel-LSD vs `F5_raw`：`S_env_noglob = 4.109 dB`（有声全局 LTAS 偏移 **`0.000 dB`**）、`S_env_bap = 3.799 dB`、`C0_F5 = 3.004 dB`。
   - 盲听揭盲（`n = 5`）：**`S_env_noglob` `4/5` 第一**（同时击败 `C0_F5 0/5` 与 `S_env_bap 1/5`），`G0_base` **0/5 未进前二**。
   - 倒谱分带动力学分析：`G0_base -> S_env_noglob` 把活跃帧时间标准差在 `c1..7` 从 `7.34 -> 8.25 dB`（flux `2.01 -> 2.48 dB/fr`）、在 `c8..23` 从 `3.23 -> 4.19 dB`（flux `2.06 -> 2.30 dB/fr`）拉回接近 `F5_raw`（`8.16 / 4.84 dB`）。**锁定结论**：不应篡改全局 LTAS、`bap` 或 `voiced`，全部可听自然度收益集中在“连贯读法 + 去全局后的全音素上下文动态谱包络”。
