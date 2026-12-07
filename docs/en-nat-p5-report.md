# 纯英文自然度第 5 阶段（P5：纯英单说话人女声 `lnh` + 离线 F5-TTS 教师蒸馏 + 双女声 RULER-R1 盲听）报告

## 一、实验设计与合规边界（[en_nat_p5_female_bank.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/naturalness/en_nat_p5_female_bank.py)）

- **实验目标**：为默认女声 `sf` 建立与 Stage P4 男声同等规范的纯英语单一美式女声声学基座（`sf_en_p4` 前身），严格满足 **运行时 `0.0 MB` 神经网络权重**（仅 `allow_pickle=False` `.npz` 中位/原型/线性回归表）与 `warped_to_zh = false`，避免普通话弯折与跨口音混合导致的清晰度损伤。
- **训练 / 评测说话人完全不相交**：
  - 训练集 / F5 教师参考源：CMU-ARCTIC 单一美式女声 **`lnh`**（真实 24 kHz 中位基频 `184.85 Hz`；全量 500 句，独立参考句 `lnh_lnh-b0191`，`5.16 s`）。
  - 离线教师合成：Colab `Tesla T4` GPU 运行 `F5TTS_v1_Base` 生成全部 `500/500` 句（[build_p5_female_colab_notebook.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/cloud/build_p5_female_colab_notebook.py)），0 报错；本地重新构建为 `knowledge_f5_lnh_500.npz`（`13,393` tokens、`12,931` strict tokens、`7.219 MB`）。
  - 未见评测说话人：CMU-ARCTIC 美式女声 **`clb`**（6 句注册）与 **`slt`**（6 句注册）。
- **零泄漏审计**：[split_audit.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_p5_female/split_audit.json) 锁定 `n_excluded_texts = 287`（覆盖 `clb`/`slt` 注册、`DEV_KEYS`、`RULER-R1`、`m15_lj_prosody` 及 `collect_locked_exclusions()`），硬校验 `zero_overlap_verified = true`。

---

## 二、已定位并验证的两处女声（`sf`）WER 根因

1. **Colab 导出脚本 `peak` 校验变量过期误标 `85/500` 句**：
   [build_p5_female_colab_notebook.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/cloud/build_p5_female_colab_notebook.py#L94-L99) 对 `peak > 0.98` 缩放后未重算 `peak`，导致 85 条正常语料被记为 `sanity_ok: False`。修复本地 FLAC 实测校验与模板后，全量 **`500 / 500`** 句有效入库。
2. **`bid == "sf"` 在跨语种分支忽略纯英源特征池并缺少 F1–F2 清晰度保护**（[xling_profile.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/xling_profile.py#L810-L836)）：
   - 当 `use_synth_source_for_xling = False`（默认）时，`bid == "sf"` 回退到中文基座 `_load_xling_source_profile("en")`，忽略新注入的英语源池；
   - 且未像 `male` 分支那样在默认配置下施加 Mel[1..7] F1–F2 清晰度保护（`strength_scale=0.86, mel_coral_d0=8, mel_coral_split_k=12, mel_coral_alpha_lo=0.05, mel_coral_alpha_hi=0.72`）。

---

## 三、7 组对照消融客观评测与可控性汇总（[wer_diagnosis.md](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_p5_female/wer_diagnosis.md) · [comparison.md](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_p5_female/comparison.md)）

| 系统 | Xling 模式 | PreTaper `c1..7` | CLB DEV10 WER (ed) | CLB R1-20 WER (ed) | CLB R1 `c1..7` | CLB R1 `sim_clb/mar` | SLT DEV10 WER (ed) | SLT `sim_slt/mar` | Ctrl (8/8) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `studio_base` | `-` | - | 0.1556 (14) | 0.1681 (38) | 8.991 / 2.269 | 0.4376 / 0.5246 | 0.0889 (8) | 0.0853 / -0.1788 | True |
| `stage15_sf_hq` | `raw_sf` | 8.330 / 2.686 | 0.2556 (23) | 0.2655 (60) | 9.374 / 2.392 | 0.4472 / 0.5370 | 0.2333 (21) | 0.1120 / -0.1106 | True |
| `real_lnh_500` | `raw_sf` | 6.588 / 1.952 | 0.2778 (25) | 0.2876 (65) | 8.905 / 2.565 | 0.4472 / 0.4125 | 0.2778 (25) | 0.2066 / 0.0160 | True |
| `real_lnh_500` | `male_parity` | 6.588 / 1.952 | 0.1222 (11) | **0.1549 (35)** | 9.050 / 2.451 | **0.4764** / 0.4151 | 0.1111 (10) | 0.2587 / 0.0325 | True |
| `f5_lnh_500` | `raw_sf` | 7.425 / 2.265 | 0.1222 (11) | 0.2345 (53) | 8.950 / 2.519 | 0.4285 / 0.4069 | 0.1111 (10) | 0.1769 / -0.0396 | True |
| `f5_lnh_500` | `src_only` | 7.425 / 2.265 | **0.0444 (4)** | 0.1947 (44) | 9.266 / 2.462 | **0.5047 / 0.4543** | 0.1000 (9) | **0.3047 / +0.1016** | True |
| **`f5_lnh_500`** | **`male_parity`** | 7.425 / 2.265 | **0.0556 (5)** | **0.1593 (36)** | **9.159 / 2.410** | **0.4749 / 0.4331** | **0.0444 (4)** | **0.2644 / +0.0113** | **True** |

**等响度（`-20.0 dBFS`）RULER-R1 20 句客观预检（[blind_clb/summary.md](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_p5_female/blind_clb/summary.md) · [blind_slt/summary.md](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_p5_female/blind_slt/summary.md)）**：
- **CLB**：`P5_f5_lnh_500` `WER = 0.1549 (35/226)`（持平 `Old_PyBot_Studio` `0.1549`）、`sim_clb = 0.4749`（高于 `studio 0.4376`）、`c1..7 = 9.304 / 2.384`（高于 `studio 9.025 / 2.267`）。
- **SLT**：`P5_f5_lnh_500` `WER = 0.1283 (29/226)`（优于 `studio 0.1504 (34/226)`）、`sim_slt = 0.3028` / `margin = +0.0409`（大幅优于 `studio 0.0738 / -0.1816`）。

---

## 四、双女声 RULER-R1 正式盲听门禁裁决（[en_nat_p5_listen.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/naturalness/en_nat_p5_listen.py)）

| 说话人 | 评测题组 | 主对胜率 | Wilson 95% CI | 二项检验 `p` | 短 / 长句 | 重复一致性 | 决策中位耗时 | 裁决 | 报告文件 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **CLB** | `P5_f5_lnh_500` vs `Old_PyBot_Studio` | **`20 / 20`**（100%） | `[83.9%, 100.0%]` | `9.54e-7` | `10/10` / `10/10` | `3 / 4`（仅 `r0`/`p05` `LJ011-0250`） | `4.2 s` | **PASS** | [clb report.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_p5_female/blind_clb/report.json) |
| **SLT** | `P5_f5_lnh_500` vs `Old_PyBot_Studio` | **`20 / 20`**（100%） | `[83.9%, 100.0%]` | `9.54e-7` | `10/10` / `10/10` | **`4 / 4`**（100%） | `3.2 s` | **PASS** | [slt report.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/en_nat_p5_female/blind_slt/report.json) |
| **女声合计** | 双门禁累计 | **`40 / 40`**（100%） | — | — | `20/20` / `20/20` | **`7 / 8`**（87.5%） | — | **双门禁 PASS** | — |

---

## 五、结论

1. 在严格 `0.0 MB` 运行时权重与 `warped_to_zh = false` 约束下，单一美式女声 F5 教师库 `P5_f5_lnh_500` 配合 `bid == "sf"` 英语分支源对齐与 Mel[1..7] 保护，将 `CLB R1-20` WER 从 `0.2876` / `0.2345` 降至 `0.1593`（`DEV10 0.0556`、`SLT DEV10 0.0444`），全部 8 项 Stage B 控制项通过。
2. 在未见女声 **`clb` + `slt`** 上通过 **40 / 40（100%）** RULER-R1 盲听门禁，与 Stage P4 男声（`bdl` + `rms` 40 / 40）共同构成双性别纯英语零权重基座（`sf_en_p4` + `male_en_p4`），准备仅针对 `resolved_base == "sf" and route_lang == "en"` 合入生产，保持中文、日韩与中英混读原路径完全不变。
