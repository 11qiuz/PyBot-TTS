# 纯英文自然度第 2 步（纯文本零权重候选）报告

## 一、实现与无泄漏训练（[en_nat_step2_candidate.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/naturalness/en_nat_step2_candidate.py)）

- **运行时权重**：严格 **`0.0 MB` 神经网络权重**，推理只读取新文本（`plan_en_v2` 语言学特征）、用户注册档案与离线拟合的纯 NumPy 线性脊回归参数表 [en_nat_step2_model.npz](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step2/en_nat_step2_model.npz)（压缩体积 `509.31 KB`）。
- **无泄漏拟合**：仅使用 `paired_timbre/data/split.json` 中 `aew / clb / jmk / ksp` 4 位训练说话人 × 24 句 = `96` 条记录；代码内显式断言与 `bdl / rms / dev / test / judge` 及第 1 步 `DEV_KEYS` 零重合。`96/96` 全部对齐拟合成功（`0` 对齐失败），生成 `dur`（词表 `300`）、`f0`（`300`）、`energy`（`300`）和 `shape`（`932`，5 相位 × 32 维 Mel-DCT）。
- **与 Step 1c 结论严格对齐**：推理侧在句内扣除清/浊全局 LTAS 均值（实测漂移 `<= 0.004 dB`），通过 `exchange_envelope` 保持逐帧功率与目标音色，同时 **100% 保留原有 `bap` 与清浊边界 `voiced`**；读法残差（时长对数比、F0 半音均值）均在句内零中心化，确保不侵占用户控速与控高指令。

## 二、BDL 10 句开发集客观诊断与可控性验证（[dev_eval.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step2/dev_eval.json)）

- **清晰度（Whisper WER）与音色（ECAPA SpkSim）**：
  - `Base`：WER **`0.0791`**，SpkSim **`0.2938`**；
  - `Cand_env`（仅去全局语境音素谱形 + 强弱）：WER **`0.0591`**（降低 `0.0200`），SpkSim **`0.3429`**（提升 `+0.0491`）；
  - `Cand_joint`（连贯读法 + 语境音素谱形）：WER **`0.0691`**（降低 `0.0100`），SpkSim **`0.3448`**（提升 `+0.0510`）。
- **用户指令可控性回归（`Cand_joint` 全部通过）**：
  - `speed` (`0.85 / 1.00 / 1.20`)：`bdl_a0051` 为 `4.460 / 3.815 / 3.225s`；`bdl_a0223` 为 `3.135 / 2.750 / 2.290s`；
  - `pause_scale` (`0.60 / 1.60`)：`3.775 -> 3.875s` 与 `2.710 -> 2.810s`；
  - `pitch_shift_st` (`-3.0 / 0.0 / +3.0`)：`103.89 / 123.54 / 146.92 Hz`（`6.0 st`）与 `104.55 / 124.33 / 147.86 Hz`（`6.0 st`）；
  - `pitch_range` (`0.70 / 1.30`)：`1.88 -> 3.79 st` 与 `1.83 -> 4.37 st`。
- **关键诊断提示（留待人耳仲裁）**：虽然两个候选使 Whisper 清晰度与 ECAPA 音色同时明显变好，且每帧注入了约 `2.9–3.2 dB` 语境谱形起伏，但无约束离线拟合在 `mel_lsd_vs_f5` 上仅比底座缩小 `~0.08 dB`（`6.244 -> 6.167 dB`），低于此前人工神谕 `S_env_noglob` 的幅度（`4.15 dB`）。

## 三、第 2 步开发集匿名盲听（10 句 × `A / B / C`）

- 匿名盲听页：[listen_dev_blind.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step2/listen_dev_blind.html)
- 盲听音频：[audio](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step2/audio)
- 解盲密钥：[blind_key.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step2/blind_key.json)

### v1 揭盲与定量根因诊断（结论：否决线性平均路线）
- **盲听揭盲**（`en_nat_step2_dev_answers.json`，`n = 10`）：**`9/10 tie`（听不出差别）**、`1/10 Base`（`p01`）、**`0/10 Cand_env`、`0/10 Cand_joint`**；最差标记为 `Cand_joint` 1 句（`p01`）、`Cand_env` 1 句（`p09`）、其余 8 句 `none`。
- **方差坍缩定量诊断**（`DIAG_KEYS` 5 句）：`F5_noglob` 真实目标残差幅度为 **`7.96 dB`**（`Human_noglob = 7.35 dB`），而 v1 Ridge 预测仅 **`1.80 dB`**（对 F5 `corr = +0.149, R² = +0.016`；对真人 `R² = +0.045`），per-IPA / 上下文均值 / 音素内运动三项分量 `R²` 均仅 `0.008–0.025`。甚至 `F5_noglob` 与同句 `Human_noglob` 之间的点对点 `R²` 也为 `-0.087`。**原因**：同一文本允许多种自然动态走法，MSE/Ridge 条件均值配合跨性别混训把有效动态压平。

---

## 四、v2 小规模零泄漏单音 Viterbi 拼接试点（[en_nat_step2_pilot.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/naturalness/en_nat_step2_pilot.py)，结论：停在审计门禁）

- **建库与零泄漏验证**（[bank_meta.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step2_pilot/bank_meta.json)）：复用 `clone/unit_selection.py`，从 `en_stage10_train_tokens.pkl` 取前 200 句确定性训练语料抽提 `8,194` 个质检纯音素真实耦合轨迹（保留音素内相对 `cep[0] + cep[1:64]` 联动，`pilot_lj200_bank.npz` `283.85 MB`，`allow_pickle=False`，`0.0 MB` ML，与 ARCTIC / LJSpeech heldout 零重叠）。
- **四组严格配对结果**（[pilot_audit.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step2_pilot/pilot_audit.json) 与 [summary.md](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step2_pilot/summary.md)，BDL 10 句同响度）：
  - 完整性与可控性：覆盖率 `1.000`、连续双音素命中率 `25.15%`、后渲染最大时漂 `0.0 s`、40/40 WAV  sanity 通过、`speed/pause_scale/pitch_shift_st/pitch_range` 100% 单调通过；无女声供体泄漏（`sim_bdl 0.3187` vs `Base 0.2938`，`bdl - lj +0.1582`）。
  - **触发叫停的三项负结果**：
    1. **读准翻倍退化**：Whisper 词错从 `Base` 的 **`0.0556 (5/90 edits)`** 恶化为 **`Viterbi_traj 0.1333 (12/90)`** 与 `Matched_mean 0.1444 (13/90)`（`Local_rev_placebo 1.5111 (136/90)`）；
    2. **后渲染目标动力学未恢复**：`Viterbi_traj` 原生空间虽将 `c8..23` 抬至 `4.14 dB`，但经完整 BDL 链路后仅剩 **`3.370 dB`**（vs `Base 3.252 dB`，远低于 `>= 4.0 dB` 目标），同时内部帧间跳变从 `0.940 -> 1.833 dB/fr`；
    3. **LJSpeech 10 句留出集误差恶化**：`env_rmse_db` `Base 10.004` < `Matched_mean 10.421` < `Viterbi_traj 12.056` < `Local_rev_placebo 14.482`（`motion_err_db`：`6.961 / 7.171 / 8.019 / 10.850`）。
- **决策**：按规范立即叫停，**不扩库、不出新盲听包**。

---

## 五、Studio 克隆压平定位与 5 档权衡表

通过逐级只读追踪，精准定位到 **`apply_clone_to_control(..., ceiling="release")`（[adapter.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/adapter.py#L1470-L1557)）内的 `v5_lsf_medoid`（128 码本 `k_top=5` softmax 平均 + `lsf_xfer=0.72`）** 会在克隆阶段吞掉上游约 33% 的共振峰动态：
- `apply_en_donor_transport` 对 `c8..23` 几乎零损（`4.14 -> 4.13 dB`）；`_render_larynx_v2` 直接重合成真人 LJSpeech 可保留 `95%`（`4.70 -> 4.47 dB`）；
- 但 `release` 克隆会把**真实无平滑人类 LJSpeech 录音**的 `c8..23` 从 **`4.47 dB` 直接压成 `3.45 dB`**（`q8 13.34 -> 12.17`）。

5 档只读权衡实测汇总（**Studio `Base` on 10 BDL `DEV_KEYS`** / **5 句 `Real_LJ -> BDL`**）：

| 模式 | `Base` `q8` / `c8..23` | `Base` WER | `Base` `sim_bdl` (`bdl-rms`) | `Real_LJ` `c8..23` | `Real_LJ` `sim_bdl` |
|---|---:|---:|---:|---:|---:|
| **`release_default`**（现役） | `12.63` / `3.28` | `0.0556` (5/90) | **`0.2939`** (`+0.1890`) | `3.45` | **`0.3081`** |
| `release_lsf0` | `12.88` / `3.42` | `0.0556` (5/90) | `0.2326` (`+0.1822`) | `3.76` | `0.2870` |
| **`v8`**（`lsf_xfer=0.30`） | **`13.73` / `3.77`** | `0.0556` (5/90) | `0.2612` (**`+0.2128`**) | `3.97` | `0.2880` |
| `baseline`（`lsf_xfer=0.0`） | `13.98` / `3.75` | `0.0889` (8/90) | `0.2150` (`+0.1607`) | `4.27` | `0.2412` |
| `release_coral_pool` | `12.84` / `3.70` | `0.0333` (3/90) | `0.1932` (`+0.1425`) | **`4.37`** | `0.2721` |

---

## 六、5 句 BDL 匿名对照：`Studio_release` vs `Studio_v8` vs `MultiS13_male_hq`

复跑脚本：[en_nat_step2_clone_ab.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/naturalness/en_nat_step2_clone_ab.py) · 盲听页：[listen_blind.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step2_clone_ab/listen_blind.html) · 客观摘要：[results.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step2_clone_ab/results.json)

| 版本（`0.0 MB` ML，`DIAG_KEYS` 5 句） | `q8` / `c8..23` (dB) | WER（编辑/45） | ECAPA `sim_bdl` (`bdl-rms`) | 盲听自然度胜（`n=5`） | 盲听音色稳/像 |
|---|---:|---:|---:|---:|---:|
| **`Studio_release`** | `12.249` / `3.230` | `0.0889` (4) | `0.3125` (`+0.1927`) | `1 / 5`（`k05`） | `0 / 5` |
| **`Studio_v8`** | `13.364` / `3.752` | `0.0889` (4) | `0.2680` (`+0.2012`) | **`0 / 5`** | `1 / 5`（`k01`） |
| **`MultiS13_male_hq`**（同性别 `male` / `hq`） | **`14.803` / `3.848`** | **`0.0444` (2)** | **`0.3737` (`+0.3139`)** | **`3 / 5`**（`k02, k03, k04`） | **`1 / 5`**（`k02`） |

*(其余 `tie`：自然度 `1/5` (`k01`)，音色 `3/5` (`k03, k04, k05`)；15/15 WAV 通过 sanity 检查。)*

**结论**：放开 `Studio_v8` 本身未能带来可听自然度提升（`0/5`）；将男声合成改为同性别原生男声多语种底座 `MultiS13_male_hq` 在 5 句盲听与三项客观轴（WER、ECAPA、动态）上首次同步给出正向信号。

---

## 七、收口状态与后续接续点

- **本轮收口**：不修改现役生产默认参数与日韩/冻结评测脚本；保留已验收的 Fix 1（多语种 `clone_f0`/`clone_rate` 开关）与 Fix 2（C5 Phase 2/3 路径与整词计分）；本地大缓存 `pilot_lj200_bank.npz` 暂留待查。
- **后续接续入口**：
  1. 近端零权重验证：为 `MultiS13_male_hq` 补齐 4 项用户可控性验证与 `auto_multiregister` / `deep_habit` 轻量对比，并用 `piper/render.py`（`en_US-arctic-medium`，`bdl=7` / `rms=1`）在非 ARCTIC 新句上建立固定音色外部自然度标尺；若开发集清晰过门，再进 **Step 3 独立 20 句 RULER-R1 盲听（`>= 15/20`）** 与 `RMS` 复验。
  2. 中长期技术约束：已证伪 **全局线性 Ridge 残差**（方差坍缩）与 **跨词音素级 Viterbi 碎拼**（WER 恶化），下一轮应围绕 **同性别底座（`MultiS13` / Stage 17）+ 短语/音节级连贯韵律** 推进，或由用户决策是否在独立分支评测轻量专用声学模型。
