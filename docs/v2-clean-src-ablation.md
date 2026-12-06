# V2 清洁声源合成消融（4 开关拆解 + Route A 阶段性总结）

## 目标与方法

在 [V1b](v1-vocoder-audit.md) 中，同时关闭 `synthesize_larynx_v2` 4 项声源/相位修饰后的 `pybot_c0_clean_src` 对 `pybot_c0` 取得 `6/8 (75%)` 盲听胜率。V2 在同一组 8 句 `m17_vowel_trajectory/reference_control` 探针上拆开这 4 个开关做单因子消融（`c0_no_lf`、`c0_no_disp`、`c0_no_apmod`、`c0_no_jitshim`），同时检验整套清洁声源在文本直出 Stage 10（`stage10_clean_src` vs `baseline`）上的表现。

复现脚本与单测见 [tools/naturalness/v2_clean_src_ablation.py](../tools/naturalness/v2_clean_src_ablation.py) 与 [tools/naturalness/test_v2_clean_src_ablation.py](../tools/naturalness/test_v2_clean_src_ablation.py)。

## UTMOS22 与 Mel-LSD 客观结果（8 句全量）

| Mode | UTMOS22 Mean (SD) | Δ vs PyBot C0 | Mel-LSD ↓ |
|---|---:|---:|---:|
| pybot_c0_clean_src | 2.828 (0.429) | +0.103 | 2.747 |
| c0_no_apmod | 2.823 (0.381) | +0.098 | 2.698 |
| c0_no_lf | 2.783 (0.375) | +0.058 | 2.777 |
| c0_no_disp | 2.782 (0.379) | +0.057 | 2.772 |
| c0_no_jitshim | 2.777 (0.422) | +0.052 | 2.758 |
| pybot_c0 | 2.725 (0.382) | +0.000 | 2.758 |
| baseline | 2.146 (0.253) | -0.579 | 6.964 |
| stage10_clean_src | 1.941 (0.266) | -0.784 | 7.027 |

- 文本直出 Stage 10 清洁声源（`stage10_clean_src - baseline`）：UTMOS22 **-0.206**。

## 人工盲听结果（40 主对 + 5 换边重复题）

> [!WARNING]
> **信度声明**：本次盲听重复题一致率为 **2/5**，中位答题耗时 **10.3 s/pair**（`10252.0 ms`）。仅 `r2`（`c0_no_apmod_vs_c0`）与 `r3`（`c0_no_jitshim_vs_c0`）两次一致；`r0`/`p05`（`c0_no_lf_vs_c0`，`LJ022-0196`）、`r1`/`p08`（`c0_no_disp_vs_c0`，`LJ038-0111`）和 `r4`/`p33`（`stage10_clean_vs_base`，`LJ005-0193`）均发生翻转，说明单开关改动接近人耳可分辨阈值。

| Contrast (Target vs Base) | Wins / N | Rate [Wilson 95%] | One-sided p | UTMOS22 Δ |
|---|---:|---:|---:|---:|
| c0_no_lf_vs_c0 (`c0_no_lf` vs `pybot_c0`) | 2/8 | 25% [7%, 59%] | 0.9648 | +0.058 |
| c0_no_disp_vs_c0 (`c0_no_disp` vs `pybot_c0`) | 3/8 | 38% [14%, 69%] | 0.8555 | +0.057 |
| c0_no_apmod_vs_c0 (`c0_no_apmod` vs `pybot_c0`) | 5/8 | 62% [31%, 86%] | 0.3633 | +0.098 |
| c0_no_jitshim_vs_c0 (`c0_no_jitshim` vs `pybot_c0`) | 5/8 | 62% [31%, 86%] | 0.3633 | +0.052 |
| stage10_clean_vs_base (`stage10_clean_src` vs `baseline`) | 5/8 | 62% [31%, 86%] | 0.3633 | -0.206 |

## Route A（V1 + V1b + V2）阶段性结论

1. **UTMOS22 给出的 `world_c0 - pybot_c0 (+1.089)` 大幅落差主要是评测伪影**：[V1b](v1-vocoder-audit.md) 在同一 WORLD 合成器上证实人耳 **7/8（88%）偏好 PyBot 分析端**（`world_c0` 仅 `1/8`），尽管 UTMOS22 给 `world_c0` 打高 `+0.858`。
2. **纯 DSP 合成端微调已达边际收益递减，不修改运行时默认参数**：V1b 中 `pybot_ana_world_syn` 与 `pybot_c0_clean_src` 均仅达到不显著的 `6/8 (p = 0.1445)`；V2 拆单开关后无一项超过 `5/8`（`no_lf` `2/8`、`no_disp` `3/8` 反向偏弱，`no_apmod` 与 `no_jitshim` 仅 `5/8`），且在文本直出 Stage 10 上 `stage10_base_world_syn`（V1 `2/4`）与 `stage10_clean_src`（V2 `5/8`、重复题翻转）均未带来明显自然度跃迁。
3. **主战场回到控制侧（Route B）**：此前人耳达到 100% 显著一致的差距均位于控制侧（[RULER-R3](ruler-r3.md) `full_envelope` 胜 `full_level` `8/8, p = 0.0039`；[RULER-R2](ruler-r2.md) `full_source` 胜 `clock` `4/4`）。M15–M17 仅建模了元音内部轨迹，下一步应转向**辅音、音素边界协同发音的整句谱包络（`shape × level`）与全句声源轨迹（F0 / voicing / bap）**的诊断与纯 DSP 建模。
