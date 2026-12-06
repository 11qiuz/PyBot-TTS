# B1 控制侧区域与声源定位诊断

## 目标与方法

在确定声码器合成端已非主瓶颈（Route A 收尾）后，B1 回到控制侧，在 [RULER-R2](ruler-r2.md) 同一组 8 句 `m17_vowel_trajectory/reference_control` 探针上执行两项定位分析：

1. **包络区域消融与声源拆分**：在不相交的发音部位/方式掩码（`vowels`、`sonorants`、`obstruents`、`consonants`、`speech`、`pauses`）、边界/内部时间掩码（`boundaries` ±25 ms、`interiors`）与浊清掩码（`voiced_frames`、`unvoiced_frames`）上分别换入真实 `ref.log_env`，并将 `full_source` 拆分为 `src_f0_only`（保留底座清浊边界）和 `src_voicing_only`（保留底座 F0 曲线，仅对新增浊音帧插值 F0）。
2. **独立于 UTMOS22 的客观控制误差统计**：逐区域计算同钟底座 `clock` 相对真实参考 `ref` 的包络/能量 RMSE（dB）、各倒谱频段 RMSE（np）、清浊判定误判率（`V-Err%` / `False-V%` / `False-UV%`）、基频误差与分布（`F0 RMSE`、`Corr`、`Std Ratio`、`Bias`）以及 `BAP MAE`。

复现脚本与单测见 [tools/naturalness/b1_control_localize.py](../tools/naturalness/b1_control_localize.py) 与 [tools/naturalness/test_b1_control_localize.py](../tools/naturalness/test_b1_control_localize.py)。

## 1. UTMOS22 + Mel-LSD 区域与声源交换（8 句探针）

> [!NOTE]
> 如 [RULER-R2](ruler-r2.md) 已证实的，UTMOS22 对纯声源/清浊改动存在系统性负偏见（人耳盲听 `full_source` 4/4 胜 `clock`，但 UTMOS22 打分为 `-0.360`）。因此下表中声源类模式的客观控制误差（表 2）比 UTMOS22 更具物理指导意义。

| Mode | UTMOS22 Mean (SD) | Δ vs Clock | % of `full_envelope` Gain | Mel-LSD ↓ |
|---|---:|---:|---:|---:|
| c0 | 2.725 (0.382) | +0.970 | +112.9% | 2.758 |
| env_speech_only | 2.620 (0.183) | +0.865 | +100.7% | 4.070 |
| full_envelope | 2.614 (0.178) | +0.859 | +100.0% | 4.070 |
| baseline | 2.146 (0.253) | +0.391 | +45.6% | 6.964 |
| env_voiced_frames | 2.086 (0.279) | +0.331 | +38.6% | 5.382 |
| env_vowels | 2.036 (0.248) | +0.281 | +32.8% | 5.719 |
| env_unvoiced_frames | 1.968 (0.328) | +0.213 | +24.8% | 6.120 |
| env_obstruents | 1.918 (0.343) | +0.163 | +18.9% | 6.147 |
| full_shape | 1.870 (0.332) | +0.115 | +13.4% | 4.899 |
| env_consonants | 1.864 (0.381) | +0.109 | +12.7% | 5.733 |
| clock | 1.755 (0.321) | +0.000 | +0.0% | 6.941 |
| env_pauses | 1.749 (0.315) | -0.006 | -0.7% | 6.941 |
| env_boundaries_25ms | 1.683 (0.161) | -0.072 | -8.4% | 5.877 |
| env_sonorants | 1.681 (0.234) | -0.073 | -8.5% | 6.616 |
| src_f0_only | 1.659 (0.318) | -0.096 | -11.2% | 6.371 |
| env_interiors | 1.657 (0.216) | -0.098 | -11.4% | 5.337 |
| full_f0_voicing | 1.512 (0.186) | -0.243 | -28.3% | 6.404 |
| src_voicing_only | 1.466 (0.132) | -0.289 | -33.7% | 7.072 |
| full_source | 1.395 (0.130) | -0.360 | -41.9% | 6.446 |
| full_bap | 1.360 (0.089) | -0.395 | -46.0% | 6.980 |

## 2. 客观控制误差（`clock` vs `ref`，8 句均值）

| Region | Frame% | Env RMSE (dB) | Lvl RMSE (dB) | Cep1-9 (np) | Cep10-23 (np) | Cep24-63 (np) | V-Err% | False-V% | False-UV% | F0 (st) | BAP MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 100.0% | 15.57 | 13.33 | 6.221 | 2.889 | 1.496 | 15.1% | 13.3% | 1.8% | 4.92 | 0.231 |
| speech | 98.7% | 13.86 | 9.88 | 6.128 | 2.890 | 1.495 | 15.3% | 13.5% | 1.9% | 4.92 | 0.234 |
| vowels | 39.7% | 12.61 | 7.17 | 6.241 | 3.118 | 1.229 | 10.7% | 10.7% | 0.0% | 5.00 | 0.364 |
| sonorants | 13.4% | 11.01 | 7.93 | 5.502 | 2.773 | 1.229 | 21.9% | 21.9% | 0.0% | 4.10 | 0.413 |
| obstruents | 45.6% | 15.10 | 11.25 | 6.015 | 2.702 | 1.750 | 17.2% | 13.3% | 3.9% | 6.26 | 0.071 |
| consonants | 59.0% | 14.45 | 10.90 | 5.979 | 2.729 | 1.650 | 17.8% | 14.8% | 3.0% | 4.80 | 0.146 |
| boundaries | 43.2% | 12.22 | 8.23 | 6.013 | 2.788 | 1.461 | 17.3% | 14.1% | 3.2% | 4.88 | 0.253 |
| interiors | 55.4% | 14.91 | 10.90 | 6.205 | 2.963 | 1.520 | 14.2% | 13.4% | 0.8% | 4.97 | 0.221 |
| pauses | 1.3% | 63.32 | 78.30 | 11.052 | 2.715 | 1.502 | 0.0% | 0.0% | 0.0% | — | 0.005 |

- 整句共同浊音段基频统计：RMSE **4.92 st**，相关系数 Corr **0.331**，标准差比值 Std Ratio **0.552**，均值偏置 Bias **-0.24 st**。

## 关键发现

1. **包络收益 100% 位于语音帧内，且局部替换因边界跳变而崩溃**：
   - `env_speech_only` 拿到 `2.620 (+100.7%)`，而 `env_pauses` 为 `-0.7%`，说明停顿段几乎不贡献听感差距。
   - 只换元音（`env_vowels +32.8%`）加只换辅音（`env_consonants +12.7%`）仅合计 `45.5%`，丢掉了超过一半的**元音↔辅音连续能量/谱形协同过渡**；同样，只换 ±25 ms 边界（`-8.4%`）或只换内部段（`-11.4%`）都会破坏段间连续性而双双跌破 `clock`。
   - 误差覆盖全音素类别：占据 `45.6%` 帧长的 **阻擦音（obstruents）** 具有最高的语音段包络误差（`Env RMSE = 15.10 dB`、`Lvl RMSE = 11.25 dB`、`Cep24-63 = 1.750`），而 **元音（`39.7%`）** 同样有 `12.61 dB / 7.17 dB` 误差。这在结构上解释了为何只修元音的 M15–M17 无法逼近 `full_envelope`，未来包络模型必须对**元音 + 响音 + 阻擦音全语音段连续联合生成**并提升时间分辨率（参考 [M19 1b](../exp_20_pybot_larynx/samples/m19_coupled_envelope/diag_1b/result.md)：10-bin 保留 `76.1%` vs Stage 10 的 5-bin 仅 `40.3%`）。
2. **Stage 10 声源控制存在 3 个明确的大缺陷（此前 R2 盲听已证明人耳 `4/4` 偏好 `full_source` 胜过 `clock`）**：
   - **严重过浊音（语音段 `13.5%` False-V vs 仅 `1.9%` False-UV）**：元音 `10.7%` False-V / `0.0%` False-UV，响音 `21.9%` False-V / `0.0%` False-UV，阻擦音 `13.3%` False-V / `3.9%` False-UV（如 `LJ038-0111` 上 `base.voiced = 0.648`、`clock.voiced = 0.579` vs `ref.voiced = 0.473`），源于 `en_stage10_renderer.py` 对所有非清阻擦音硬设 `voiced=True`。
   - **F0 动态范围严重压缩**：平均音高无明显偏差（`-0.24 st`），但 `Std Ratio = 0.552`（音高起伏标准差仅为真人 LJSpeech 的 55%）、`Corr = 0.331`、`RMSE = 4.92 st`。
   - **BAP6 系统性尺度偏低**：元音 `BAP MAE = 0.364`、响音 `0.413`，源于 Stage 10 知识库按 `bap_scale=0.50` 提取（如 `LJ038-0111` 元音均值 `[0.131, 0.311, 0.361, 0.408, 0.458, 0.470]` vs `ref` `bap_scale=1.0` `[0.178, 0.536, 0.670, 0.786, 0.898, 0.909]`）。

## B2a 28 对声源三因子盲听结果（8 句全覆盖）

为定位 [RULER-R2](ruler-r2.md) 中人耳 `4/4` 偏好 `full_source` 究竟来自哪一项声源缺陷，B2a 直接复用 B1 与 R2 已有音频构建了 28 对盲听（24 主对 = 8 句 × 3 组 + 4 换边重复题，重复题严格排在原题后 ≥ 4 题），复现脚本见 [tools/naturalness/b2a_source_listen.py](../tools/naturalness/b2a_source_listen.py) 与 [tools/naturalness/test_b2a_source_listen.py](../tools/naturalness/test_b2a_source_listen.py)。

- **听审信度**：重复题一致率 **2/4**（`r0`/`p05` `src_f0_vs_clock` `LJ022-0196` 与 `r1`/`p12` `src_voicing_vs_clock` `LJ040-0037` 发生翻转），中位答题耗时 **10.6 s/pair**（`10597.0 ms`）。

| Contrast (Target vs Base) | Wins / N | Rate [Wilson 95%] | One-sided p | UTMOS22 Δ |
|---|---:|---:|---:|---:|
| src_f0_vs_clock (`src_f0_only` vs `clock`) | 4/8 | 50% [22%, 78%] | 0.6367 | -0.096 |
| src_voicing_vs_clock (`src_voicing_only` vs `clock`) | 3/8 | 38% [14%, 69%] | 0.8555 | -0.289 |
| src_bap_vs_clock (`full_bap` vs `clock`) | 2/8 | 25% [7%, 59%] | 0.9648 | -0.395 |

### B2a 结论与 Route B2b 聚焦方向

1. **单修任一声源子因子均未带来收益**：`src_f0_only`（4/8）、`src_voicing_only`（3/8）和 `full_bap`（2/8）无一超过 50%，说明 R2 中 `full_source`（4/4）的听感改善同样依赖 **`F0 × voicing × BAP` 三者耦合生效**（例如仅把 `BAP` 提高 `0.36–0.41` 而不消除 `clock` `13.5%` 的语音过浊音，反而让误浊音段更粗糙，`2/8`）；单调其中一个声源旋钮无法换取明确自然度提升。
2. **局部/单因子修补路线至此全部证伪**：纵观 [RULER-R3](ruler-r3.md)（`full_envelope` `8/8` vs 单修谱形/能量）、B1（`env_speech_only` `100.7%` vs 单修元音/辅音/边界）、[V2](v2-clean-src-ablation.md)（单开关 `≤ 5/8`）与 B2a（单声源 `≤ 4/8`），局部或单因子补丁均无法替代整体控制建模。
3. **下一步全力投入 B2b（全语音 10-bin 耦合 `log_env` 纯 DSP 预测）**：在冻结 LJSpeech 训练集上构建覆盖**元音 + 响音 + 阻擦音**的全语音 10-bin 耦合 `log_env` 预测器（0-MB 权重、全 64 维倒谱与跨音素边界连续过渡），先做留出集客观评测（包络 RMSE / Mel-LSD / UTMOS22），再在文本直出 Stage 10 时钟上接受正式 20 对 RULER-R1 盲听门禁（`≥ 15/20`）检验。
