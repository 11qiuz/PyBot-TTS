# V1 声码器与 C0 上限拆解（WORLD 2×2 + 盲听对照）

## 目标与方法

在确定 `PyBot C0 (2.725) → Human (4.385)` 存在 `+1.660` UTMOS22 落差后，V1 以纯 DSP 声码器 `pyworld==0.3.5`（仅安装于离线评测环境 `.venvs\pybot-ruler-site`，不进入运行时）作为参考系，在 [RULER-R2](ruler-r2.md) 同一组 8 句 `m17_vowel_trajectory/reference_control` 探针（4 短 + 4 长）上做分析端（Analyzer）与合成端（Synthesizer）2×2 拆解、单特征替换、合成器声源物理消融，以及文本直出 Stage 10（`baseline`）挂接 WORLD 合成端的对照实验。

复现脚本与单测见 [tools/naturalness/v1_vocoder_audit.py](../tools/naturalness/v1_vocoder_audit.py) 与 [tools/naturalness/test_v1_vocoder_audit.py](../tools/naturalness/test_v1_vocoder_audit.py)。

## UTMOS22 与 Mel-LSD 客观分解（8 句全量）

| Mode | UTMOS22 Mean (SD) | Δ vs PyBot C0 | % of C0→Human Cliff | Mel-LSD ↓ |
|---|---:|---:|---:|---:|
| human | 4.385 (0.049) | +1.660 | +100.0% | — |
| world_c0 | 3.814 (0.253) | +1.089 | +65.6% | 2.595 |
| world_ana_pybot_syn | 3.678 (0.301) | +0.953 | +57.4% | 2.640 |
| w_syn_pybot_env | 3.596 (0.222) | +0.871 | +52.5% | 2.548 |
| w_syn_pybot_f0 | 3.209 (0.496) | +0.484 | +29.1% | 2.889 |
| pybot_c0_bap05 | 3.031 (0.467) | +0.306 | +18.4% | 2.515 |
| pybot_ana_world_syn | 2.956 (0.435) | +0.231 | +13.9% | 2.886 |
| w_syn_pybot_bap | 2.948 (0.359) | +0.223 | +13.4% | 2.930 |
| pybot_c0_clean_src | 2.828 (0.429) | +0.103 | +6.2% | 2.747 |
| pybot_c0_zero_disp_mod | 2.812 (0.377) | +0.087 | +5.3% | 2.729 |
| pybot_c0 | 2.725 (0.382) | +0.000 | +0.0% | 2.758 |
| baseline | 2.146 (0.253) | -0.579 | -34.9% | 6.964 |
| stage10_base_world_syn | 2.020 (0.171) | -0.705 | -42.5% | 6.932 |

- `human - pybot_c0` 总落差：**+1.660**；`world_c0 - pybot_c0`：**+1.089**
- 纯合成端替换（`pybot_ana_world_syn - pybot_c0`）：**+0.231**
- 纯分析端替换（`world_ana_pybot_syn - pybot_c0`）：**+0.953**
- 文本直出 Stage 10 替换 WORLD 合成端（`stage10_base_world_syn - baseline`）：**-0.126**

## 人工盲听结果（20 主对 + 4 换边重复题）

> [!WARNING]
> **信度声明**：本次盲听重复题一致率为 **1/4**，中位答题耗时 **9.3 s/pair**（`9339.0 ms`），且每组仅 `N = 4`（双边中单侧最低 `p = 0.0625`）。因此 V1 盲听结果属于**探索性/强信号假说生成**，不能作为正式 RULER-R1 通过门禁。

| Contrast (Target vs Base) | Wins / N | Rate [Wilson 95%] | One-sided p | UTMOS22 Δ (sampled / all 8) |
|---|---:|---:|---:|---:|
| world_c0_vs_pybot_c0 (`world_c0` vs `pybot_c0`) | 3/4 | 75% [30%, 95%] | 0.3125 | +1.012 / +1.089 |
| human_vs_world_c0 (`human` vs `world_c0`) | 4/4 | 100% [51%, 100%] | 0.0625 | +0.626 / +0.571 |
| pybot_ana_world_syn_vs_pybot_c0 (`pybot_ana_world_syn` vs `pybot_c0`) | 4/4 | 100% [51%, 100%] | 0.0625 | +0.186 / +0.231 |
| world_ana_pybot_syn_vs_pybot_c0 (`world_ana_pybot_syn` vs `pybot_c0`) | 0/4 | 0% [0%, 49%] | 1.0000 | +0.848 / +0.953 |
| stage10_world_vs_baseline (`stage10_base_world_syn` vs `baseline`) | 2/4 | 50% [15%, 85%] | 0.6875 | -0.090 / -0.126 |

4 道换边重复题明细：
- `r1` / `p11`（`pybot_ana_world_syn_vs_pybot_c0`，`LJ022-0196`）：**一致**，两次均选 `pybot_ana_world_syn`（含重复共 5/5）。
- `r0` / `p02`（`world_c0_vs_pybot_c0`，`LJ010-0105`）：不一致，`p02` 选 `pybot_c0`，`r0` 翻选 `world_c0`（含重复 4/5 偏向 `world_c0`）。
- `r2` / `p13`（`world_ana_pybot_syn_vs_pybot_c0`，`LJ005-0193`）：不一致，`p13` 选 `pybot_c0`，`r2` 翻选 `world_ana_pybot_syn`（含重复仅 1/5 偏向 `world_ana_pybot_syn`）。
- `r3` / `p16`（`stage10_world_vs_baseline`，`LJ038-0111`）：不一致（后半段随机插入顺序使 `r3` 出现在 `p16` 前 2 题）；该组总体呈 50/50 无差别。

## 关键发现与声学诊断

1. **UTMOS22 与人耳在“分析端 vs 合成端”上发生完全反转（继 RULER-R2 `full_source` 之后的第二个反例）**：
   UTMOS22 给出 `world_ana_pybot_syn` `+0.953`（占 `57.4%` 落差）而 `pybot_ana_world_syn` 仅 `+0.231`（`13.9%`），看似“PyBot 合成端接近 WORLD、瓶颈主要在分析端”。但盲听结果恰恰相反：人耳 **4/4（含重复 5/5）** 偏好 `pybot_ana_world_syn`，却 **0/4（含重复 1/5）** 拒绝 `world_ana_pybot_syn`。因此**绝不能按 UTMOS22 单独优化声码器或分析端**。
2. **为什么 `world_ana_pybot_syn` 被人耳 0/4 拒绝**：
   对 8 句探针直接对比分析特征发现，`pyworld.harvest` 将 `73%–83%` 的帧判为浊音（`f0 > 40 Hz`），显著高于 PyBot 的 `39%–57%`；其中 `13%–23%` 的帧在 `d4c` 平均非周期性 `ap_mean > 0.95`（纯噪声段）仍被标记了 `f0 > 40 Hz`，且 `d4c` 在 1 kHz 频带的 `bap[1]` 为 `0.18–0.31`（PyBot 为 `0.51–0.65`）。把这种过度判浊、低非周期性的控制送入 `synthesize_larynx_v2`，会激活过多的 `voiced_sample_gate`、次基频 `ap_full` 衰减、`ap_glottal_mod` 以及高频 LF/相位弥散脉冲——UTMOS22 偏爱这种光滑谐波，而人耳感知为不自然/失真。
3. **为什么 `pybot_ana_world_syn` 4/4（含重复 5/5）胜过 `pybot_c0`**：
   两者使用完全相同的 PyBot `LarynxControl`（`f0`、`voiced`、`log_env`、`bap`），唯一区别在于合成器：`pyworld.synthesize`（纯最小相位脉冲 + 基音同步时域非周期叠加）对比 `synthesize_larynx_v2`（LF 声门相位 + 相位弥散 + AR 高频随机相位 + jitter/shimmer + `ap_glottal_mod` + 20 ms COLA STFT 噪声）。
4. **Stage 10 文本直出挂接 WORLD 合成端未见收益**：
   `stage10_base_world_syn` vs `baseline` 盲听 2/4（50%）、UTMOS22 `-0.090 / -0.126`，说明仅在 Stage 10 预测控制之上替换合成器无法抵消控制侧误差。

## V1b 28 对确认盲听结果（8 句全覆盖）

为解决 V1 主实验每组仅 `N = 4`、且有 `3/4` 重复题翻转导致的信度不足，V1b 直接复用 V1 已生成的 32 段音频，构建了 28 对盲听（每组覆盖全部 8 句探针；4 道换边重复题严格排在原题之后），复现脚本见 [tools/naturalness/v1b_confirm.py](../tools/naturalness/v1b_confirm.py) 与 [tools/naturalness/test_v1b_confirm.py](../tools/naturalness/test_v1b_confirm.py)。

- **听审信度**：重复题一致率 **3/4**（仅 `r3`/`p01` 在 `synth_world_vs_pybot` / `LJ005-0193` 出现 1 次翻转），中位答题耗时 **10.5 s/pair**（`10459.0 ms`）。

| Contrast (Target vs Base) | Wins / N | Rate [Wilson 95%] | One-sided p | UTMOS22 Δ |
|---|---:|---:|---:|---:|
| synth_world_vs_pybot (`pybot_ana_world_syn` vs `pybot_c0`) | 6/8 | 75% [41%, 93%] | 0.1445 | +0.231 |
| ana_world_vs_pybot_on_wsyn (`world_c0` vs `pybot_ana_world_syn`) | 1/8 | 12% [2%, 47%] | 0.9961 | +0.858 |
| clean_src_vs_pybot_c0 (`pybot_c0_clean_src` vs `pybot_c0`) | 6/8 | 75% [41%, 93%] | 0.1445 | +0.103 |

### V1b 工程结论与下一步

1. **PyBot 分析端不是首要瓶颈**：在完全相同的 WORLD 合成器下，人耳 **7/8（88%）偏好 PyBot 分析端**（`world_c0` 对 `pybot_ana_world_syn` 仅 `1/8`，`p_one_sided = 0.9961`），而 UTMOS22 却给 `world_c0` 打了 `+0.858` 的虚高分，彻底证实 V1 中 UTMOS22 对 `world_ana` 的偏好来自 `harvest` 过浊音与 `d4c` 低 `bap[1]` 的评分伪影。
2. **合成端声源清洁度追平 WORLD 合成端提升**：在完全相同的 PyBot `LarynxControl` 上，`pybot_ana_world_syn` 胜过 `pybot_c0` **6/8（75%）**；而仅关闭 `synthesize_larynx_v2` 的额外声源/相位调制（`pybot_c0_clean_src`：`glottal_mode="zero_phase"`、`phase_dispersion=False`、`ap_glottal_mod=0.0`、`jitter_frac=0`、`shimmer_frac=0`）同样对 `pybot_c0` 取得 **6/8（75%）** 胜率。
3. **下一步具体工程动作（先离线拆解消融，再过 RULER-R1 20 对门禁）**：在不动运行时代码的前提下，先在离线评测脚本中拆开 `pybot_c0_clean_src` 捆绑的 4 个合成器开关（`zero_phase` vs `parametric_lf`、`phase_dispersion=False`、`ap_glottal_mod=0.0`、`jitter/shimmer=0`），定位起决定作用的单一项/最小组合；若某单一清洁合成组合稳定胜出，再对 `pybot_c0`（并验证 Stage 10 `baseline` 文本直出）做正式 **20 对 RULER-R1 盲听门禁（需 `>= 15/20`）**，通过后再修改 `exp_20_pybot_larynx` 运行时默认参数。
