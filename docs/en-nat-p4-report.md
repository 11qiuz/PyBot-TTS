# 纯英文自然度第 4 阶段（P4：纯英单说话人等量对照与离线 F5-TTS 教师蒸馏 + 双说话人 RULER-R1 盲听）报告

## 一、实验设计与合规边界（[en_nat_p4_bank.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/naturalness/en_nat_p4_bank.py)）

- **问题根因与实验目标**：针对第 3 步定位的 `male_s16` 混口音（`aew+jmk+ksp`）与 `SSB1863` 普通话声道弯折问题，在保持 **严格 `0.0 MB` 运行时神经网络权重**（仅 `allow_pickle=False` `.npz` 中位/原型/线性回归表）的前提下，于等句量（500 句）尺度对比三条纯英单美音男声路径：
  1. `real_aew_500`：CMU-ARCTIC 单一美式男声 `aew` 真人语料（`500` 句，`14,325` tokens，`7.406 MB`）。
  2. `f5_aew_500`：完全相同的 `500` 句 `aew` 文本，在 Colab `Tesla T4` GPU 上由离线 `F5TTS_v1_Base` 以独立参考句 `aew_aew-b0190`（`5.53 s`）合成的教师语料重提取建库（`495/500` sane，`13,907` tokens，`7.263 MB`）。
  3. `f5_ljs_500`：同规模 `500` 句不相交 LJSpeech 散文句由相同 `F5TTS_v1_Base` + 同一 `aew_aew-b0190` 参考合成并提取建库（`498/500` sane，`18,319` tokens，`8.194 MB`）。
- **零泄漏审计**：[split_audit.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_p4/split_audit.json) 锁定 `n_excluded_texts = 281`（覆盖 `bdl`/`rms`、全部 `DEV_KEYS`、`RULER_MANIFEST`、`RULER-R1`、`m15_lj_prosody` 及 `collect_locked_exclusions()`），硬校验 `zero_overlap_verified = true`；`ref_aew.wav` 与全部训练/评测文本互不相交。
- **教师离线生成资产**：[build_p4_colab_notebook.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/cloud/build_p4_colab_notebook.py)（Colab T4 生成 1,000 句，0 报错），[run_p4_f5_kaggle.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/cloud/kaggle_p4_f5_teacher/run_p4_f5_kaggle.py)。

---

## 二、五方等尺客观评测与可控性汇总（[comparison.md](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_p4/comparison.md) · [comparison.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_p4/comparison.json)）

| 系统 | PreTaper `c1..7`（`bdl_a0051`） | BDL DEV10 WER (ed) | BDL DEV10 `sim/mar` | BDL R1-20 WER (ed) | BDL R1-20 `c1..7` | BDL R1-20 `c8..23` | BDL R1-20 `sim/mar` | Ctrl |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Old_PyBot_Studio` | - | 0.0556 (5) | 0.2939 / 0.1890 | 0.1372 (31) | 8.259 / 2.158 | 3.276 / 2.232 | 0.3384 / 0.2451 | True |
| `Stage16_Male_HQ` | - | 0.0667 (6) | 0.3799 / 0.3214 | 0.1947 (44) | 7.751 / 2.058 | 3.837 / 2.114 | 0.4196 / 0.3520 | True |
| `P4_real_aew_500` | 5.798 / 1.887 | **0.0333 (3)** | 0.3687 / 0.2914 | 0.1372 (31) | 7.723 / 2.256 | 3.805 / 2.072 | **0.4445 / 0.3866** | True |
| `P4_f5_aew_500` | **7.361 / 2.275** | 0.0556 (5) | 0.3416 / 0.2557 | **0.1106 (25)** | 7.838 / 2.230 | 3.789 / 2.073 | 0.4078 / 0.3469 | True |
| `P4_f5_ljs_500` | 7.178 / 2.224 | 0.0889 (8) | 0.3568 / 0.2857 | 0.1239 (28) | 7.907 / 2.193 | 3.808 / 2.047 | 0.3990 / 0.3422 | True |

**RMS DEV10（76 ref words）**：
- `P4_real_aew_500`：`WER = 0.0658 (5)`，`sim_rms = 0.3069`（margin `+0.2488`），`c1..7 = 5.938 / 2.150`，`c8..23 = 3.170 / 1.913`
- `P4_f5_aew_500`：`WER = 0.0658 (5)`，`sim_rms = 0.3049`（margin `+0.2623`），`c1..7 = 5.769 / 2.004`，`c8..23 = 3.133 / 1.890`
- `P4_f5_ljs_500`：`WER = 0.1053 (8)`，`sim_rms = 0.3194`（margin `+0.2988`），`c1..7 = 5.915 / 2.060`，`c8..23 = 3.148 / 1.894`

**RMS RULER-R1 20 句客观预检（[summary.md](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_p4/blind_rms/summary.md) · [objective_report.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_p4/blind_rms/objective_report.json)）**：
- `Old_PyBot_Studio`：`q8 = 11.085`，`c1..7 = 6.964 / 2.054`，`c8..23 = 3.051 / 2.189`，Whisper WER `0.1460 (33/226)`，`sim_rms = 0.3627`（margin `+0.3517`）
- `P4_f5_aew_500`：`q8 = 12.804`，`c1..7 = 6.438 / 2.006`，`c8..23 = 3.333 / 2.004`，Whisper WER `0.1460 (33/226)`，`sim_rms = 0.3531`（margin `+0.2999`）

---

## 三、双说话人 RULER-R1 正式盲听门禁裁决（[en_nat_p4_listen.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/naturalness/en_nat_p4_listen.py)）

| 说话人 | 评测题组 | 主对胜率 | Wilson 95% CI | 二项检验 `p` | 短 / 长句 | 重复一致性 | 裁决 | 报告文件 |
|---|---|---:|---:|---:|---:|---:|---|---|
| **BDL** | `f5_vs_studio`（`P4_f5_aew_500` vs `Old_PyBot_Studio`） | **`20 / 20`**（100%） | `[83.9%, 100.0%]` | `p1 = 9.54e-7` | `10/10` / `10/10` | **`4 / 4`**（100%） | **PASS** | [bdl report.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_p4/blind_bdl/report.json) |
| **BDL** | `f5_vs_real`（`P4_f5_aew_500` vs `P4_real_aew_500`） | `9 / 10`（90%） | `[59.6%, 98.2%]` | `p2 = 0.0215` | `4/5` / `5/5` | `0 / 2` | — | [bdl human.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_p4/blind_bdl/human.json) |
| **RMS** | `f5_vs_studio`（`P4_f5_aew_500` vs `Old_PyBot_Studio`） | **`20 / 20`**（100%） | `[83.9%, 100.0%]` | `p1 = 9.54e-7` | `10/10` / `10/10` | **`4 / 4`**（100%，中位 `3.7 s/对`） | **PASS** | [rms report.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_p4/blind_rms/report.json) |
| **双说话人合计** | 正式门禁累计 | **`40 / 40`**（100%） | — | — | `20/20` / `20/20` | **`8 / 8`**（100%） | **双门禁 PASS** | — |

---

## 四、结论

1. 去除多口音混合与 `SSB1863` 中文弯折后，`P4_real_aew_500` 立即修复了 Step 3 的 R1-20 错词回退（`0.1947 -> 0.1372`）并将 ECAPA BDL 相似度升至 `0.4445`。
2. 相同 500 句文本下，离线 `F5TTS_v1_Base` 单说话人蒸馏库 `P4_f5_aew_500` 在进入 taper 前即具备明显更高的低阶倒谱动态（`c1..7 = 7.361 / 2.275` vs `5.798 / 1.887`），R1-20 WER 降至全场最低 **`0.1106 (25/226)`**，且通过 `BDL + RMS` 双说话人 **`40 / 40`**（`100%`）RULER-R1 盲听门禁，决定将其按纯英单语路由（`male_en_p4`）接入生产 `male_s16` 英文通道，保持现有中/日/韩与混语路径及 `0.0 MB` 运行时权重不变。
