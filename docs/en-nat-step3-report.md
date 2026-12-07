# 纯英文自然度第 3 步（量化诊断、P3 预筛与 RULER-R1 20 句正式盲听）报告

## 一、阶段 A：`c1..7` 逐级追踪与英文 Taper 反事实（[en_nat_step3_diag.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/naturalness/en_nat_step3_diag.py)）

- **输出**：[stage_a_taper_trace.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step3_diag/stage_a_taper_trace.json)
- **两句开发集 6 阶段轨迹（`c1..7` std / flux dB）**：
  - `bdl_a0051`：`5.597/1.903`（`0_pre_taper_medoid`）→ `5.186/1.461`（`1_post_taper_native`）→ `5.170/1.196`（`2_post_rules_pre_clone`）→ `5.819/1.572`（`3_post_clone_pre_hq`）→ `5.937/1.610`（`4_post_hq_pre_render`）→ `6.057/1.916`（`5_post_render_wav`）。
  - `bdl_a0286`：`6.467/1.863` → `6.233/1.578` → `6.256/1.247` → `6.871/1.726` → `6.972/1.770` → `7.138/1.999`。
  - HQ 低频守护严格干净：`voiced_changed = 0`、`bap_max_abs_diff = 0.0`、`f0_med_delta_hz = 0.0 Hz`、`hq_refine.iters = 0`。
- **5 句 `PILOT_5_KEYS` 单因子反事实与止损判定**：
  - `default_taper`：`c1..7 = 6.665 / 1.900 dB`，`c8..23 = 3.900 dB`，WER `5/45`，`sim_bdl = 0.3739`（`bdl-rms = +0.3140`）。
  - `zero_c1_7_taper`：`c1..7 = 6.820 / 2.001 dB`（std `+0.155 dB` 未达 `>= +0.36` 门槛；flux `+0.101 dB` 达标 `>= +0.065`），`c8..23 = 3.865 dB`，WER `5/45`，`sim_bdl = 0.3656`（`bdl-rms = +0.3055`）。
  - **结论**：`taper_primary_pass = False`；`0_pre_taper_medoid` 本身进入 taper 前低频起伏即偏低（`5.60 / 6.47 dB`），taper 并非主因。

---

## 二、阶段 B：`Fixed_Male_HQ` 正式交付入口可控性认证

- **输出**：[stage_b_controllability.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step3_diag/stage_b_controllability.json)
- **`apply_voice_params` 异常监控**：调用 `60` 次，**`0` 例异常**。
- **4 轴用户控件（无克隆 + 带 BDL 克隆，两句开发集全部通过）**：
  - `speed`（`0.85 / 1.0 / 1.20`）：严格单调缩短（`3.770 / 3.240 / 2.745 s` 与 `3.175 / 2.715 / 2.290 s`）。
  - `pitch_shift_st`（`-3 / 0 / +3`）：相邻档实测步长 **`+3.0000 ~ +3.0001 st`**（误差 `<= 0.0001 st`）。
  - `pitch_range`（`0.7 -> 1.3`）：有声 F0 `p90-p10` 展宽 **`+8.4459 / +10.0875 st`**（无克隆）及 **`+5.4840 / +5.7483 st`**（带 BDL 克隆）。
  - `pause_scale`（`0.6 -> 1.6`，`bdl_a0051`）：句内停顿从 **`12 -> 32` 帧（`+20` 帧 / `+100 ms`）**，总时长 `3.20 -> 3.30 s`。
- **单变量注册开关（`4.0 st` F0 对照、`+43.9%` 语速对照，频谱字段全同）**：
  - `clone_f0=False`：`0.0000 st` 泄漏；`clone_f0=True`：**`+3.4400 / +3.4403 st`** 方向正确移动。
  - `clone_rate=False`：`0.0%` 时长泄漏；`clone_rate=True`：**`+28.66% / +28.64%`** 时长缩短（在 `habit=0.35` 与 `habit=0.0` 下一致）。
- **运行时权重审计**：在包含评测环境 `pybot-eval-site` 运行时会因 `pyopenjtalk-plus` 机会主义检测而加载环境中安装的 `onnxruntime`；在不含评测依赖的纯净运行时下实测 `onnxruntime in sys.modules == False`，`torch / faster_whisper / speechbrain / transformers / ctranslate2` 全程均未加载，PyBot 运行时神经网络权重严格为 **`0.0 MB`**。

---

## 三、阶段 C：基线复现与单变量消融（5 句 Pilot + 5 句不相交 Dev，共 10 句）

- **输出**：[stage_c_ablation.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step3_diag/stage_c_ablation.json) · [summary.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step3_diag/summary.json)

| 臂 | 路由 `base_spec_id` | Pilot WER (45w) | Disjoint WER (45w) | Pooled WER (90w) | Pooled `sim_bdl` / `bdl-rms` | Pooled `c1..7` / `c8..23` | 控件抽检 | 门禁裁决 |
|---|---|---:|---:|---:|---:|---:|---|---|
| `Old_PyBot_Studio` | — | `4 (0.0889)` | `1 (0.0222)` | `5 (0.0556)` | `0.2939 / +0.1890` | `7.808 / 3.276` | — | 对照基线 |
| `Fixed_Male_HQ`（`habit=0.35`） | `male_s16` | `5 (0.1111)` | **`1 (0.0222)`** | `6 (0.0667)` | **`0.3799 / +0.3214`** | `7.017 / 3.838` | 全过 | **唯一推进候选** |
| `Route_AutoMultiReg_HQ` | `zhen_male_bass` | `8 (0.1778)` | `6 (0.1333)` | **`14 (0.1556)`** | `0.2923 / +0.2207` | `7.199 / 3.543` | **失败**（`clone_f0=False` 泄漏 `4.2833 st`） | **DISCARD** |
| `Fixed_Male_HQ_Habit0` | `male_s16` | `5 (0.1111)` | `2 (0.0444)` | `7 (0.0778)` | `0.3826 / +0.3108` | `7.048 / 3.827` | 全过 | **DISCARD** |
| `Fixed_Male_HQ_DeepHabit` | `male_s16` | `5 (0.1111)` | `2 (0.0444)` | `7 (0.0778)` | `0.3680 / +0.3084` | `7.041 / 3.836` | 全过 | **DISCARD** |

*(注：经波形对齐核验，`Fixed_Male_HQ` 在 `PILOT_5_KEYS` 的产出与第 2 步 `en_nat_step2_clone_ab` 落盘音频逐样本相关性为 `corr = 0.99999999+`，Pilot WER 差异 `2 -> 5` 源自直接测 `-18 dBFS float64` 与 `-20 dBFS` 16-bit PCM 在个别词上的 Whisper 解码临界跳变。)*

---

## 四、阶段 D（P3）：韵律驱动耦合包络预筛（[en_nat_step3_p3.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/naturalness/en_nat_step3_p3.py)）

- **输出**：[summary.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step3_p3/summary.json) · [p3_results.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step3_p3/p3_results.json)
- **纯训练集脱离校准（`aew/clb/jmk/ksp` 24/24 对齐）**：人类重读内容元音 vs 弱读/虚词元音中位对比 `delta_energy = +1.8918 dB`、`delta_shape = +0.3760 dB`（导出 `beta_energy_db = 0.851`、`alpha_shape = 0.24`）。
- **真人 BDL 与静态基线对照**：GMM 对齐后的真人 BDL 10 句均值为 `+2.9181 dB`（Pilot `+4.1616 dB`），而 `Base_Fixed_Male_HQ` 已达 **`+5.5166 dB`**（Pilot `+6.2152 dB`）。
- **4 变体门禁结果（`passing_variants = []`，全部淘汰）**：
  - `P3_A_rerank_primary`（默认 `taper` + 仅 `diagnostic_unary` 韵律重排）：Pooled WER 降至 **`3/90 (0.0333)`**、`sim_bdl = 0.3801`、Pilot 谱形靠拢真人 `4/5`、接缝比 `0.9884 / 1.0104`，但未抬升 Pilot `c1..7`（`6.661 / 1.890`）且能量靠拢 `1/5`，未通过门禁。
  - `P3_B_rerank_primary_lowtaper`、`P3_C_rerank_expanded_lowtaper`（`beam_width=24` 与 `beam_width=8` 输出完全相同）与 `P3_D_rerank_coupled_hh`：Pooled WER 退化至 `9–10/90`（`0.1000–0.1111`），Pilot `c1..7` std 最高仅达 `6.795 dB`（未达 `7.00 dB`），且下游 `v9_coral_viterbi` 引发 `0.13–0.28 dB` 最终 LTAS 漂移，全部未通过门禁。

---

## 五、阶段 E：BDL 20 句 RULER-R1 正式盲听门禁（[en_nat_step3_gate20.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/naturalness/en_nat_step3_gate20.py)）

- **盲听包与客观预检**（[objective_report.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step3_gate20/bdl/objective_report.json) · [listen_blind_bdl.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step3_gate20/listen_blind_bdl.html)）：
  - `20` 句完全未见非 ARCTIC RULER-R1 语句（`10` 短句 + `10` 长句），`40/40` `-20.0 dBFS` 等响度 WAV 通过 sanity 检查，`0.0 MB` 运行时权重。
  - `Old_PyBot_Studio` vs `Fixed_Male_HQ`：`q8_24 = 11.803 vs 14.451`、`c1..7 = 8.259/2.158 vs 7.751/2.058`、`c8..23 = 3.276 vs 3.837`、Whisper WER `0.1372 (31/226) vs 0.1947 (44/226)`、`sim_bdl = 0.3384 vs 0.4196`（目标-干扰差 `+0.2451 vs +0.3520`）。
- **人工盲听裁决**（[report.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step3_gate20/bdl/report.json) · [human.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_step3_gate20/bdl/human.json)）：
  - **裁决：`FAIL`** — 主测 **`12 / 20`（`60%`**, Wilson 95% CI `[39%, 78%]`，单侧二项 `p = 0.2517`，未达 `>= 15/20` 通过线）；短句 `6/10`、长句 `6/10`。
  - 重测一致率：**`2 / 4`**（`LJ015-0232`、`LJ018-0193` 一致；`LJ013-0226`、`LJ014-0207` 翻转；中位作答用时 `8.0 s/题`）。按规则不再消耗第二说话人（`RMS`）盲听。

---

## 六、根因定位与 P4 接续审计

- 通过复核 [build_male_multilingual_kb.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/build_male_multilingual_kb.py) 确认：现役 Stage 16 `male_s16` 英文底库（`44,000` tokens）由 **`aew`（美音）+ `jmk`（加拿大音）+ `ksp`（印度音）三位跨口音说话人混合提取**，并做 4F-PCHIP + LTAS 声道扭曲对齐至普通话锚点说话人 `SSB1863`。
- 后续保持严格 `0.0 MB` 运行时权重约束的正路为 **方案 P4**：先构建纯净单美音男声对照基线（去除跨口音混合与跨语种声道扭曲），并与离线 **F5-TTS** 单说话人高自然度语料所建同尺寸 `0.0 MB` 底库做盲测前硬门禁对比；当前本机无 CUDA GPU（`cuda: False`）且未安装本地 `f5_tts`，离线 F5 批量语料需经 Kaggle/云端 GPU 渲染后回收建库。
