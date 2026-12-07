# P1：同说话人重复朗读 Bayes 理论下界标定

## 1. 目标与方法边界

在单语英文纯 DSP 声学线确定后续方向之前，需要回答一个前提问题：**在相同文本与同一音素时间轴条件下，真实人声条件均值 $E[Y \mid x]$ 的理论最优 RMSE 下界（Bayes Floor）究竟是多少，当前 `s10_refclock` 与冻结 `C2-Text`（`c2_text_mlpg_3state`）距离该下界是否仍有显著工程余量？**

- **严格零禁区**：零神经网络、零 UTMOS22、零盲听、零 WAV 落盘、零运行时代码修改。
- **独立重复句筛选**：从 `LJSpeech-1.1/metadata.csv` 中筛选规范化英文词序列 $\ge 3$ 词且至少有 2 条录音的句型，剔除 8 kHz 波形归一化峰值互相关 $\ge 0.80$ 的伪重复片段以及 `plan_en_v2` 音素序列不一致的句对，并按 `en_stage10_train_tokens.pkl` 的 `train_ids` 严格标注训练集重叠。
  - 共发现 **10 个句型 / 36 条独立录音 / 102 个独立句对**（互相关淘汰 0 对、音素不一致淘汰 0 对）。
  - 其中 **7 个句型 / 72 个句对** 满足 `neither_in_train`（A 与 B 均未出现在 Stage 10 TRAIN 中），另将 10 个句型拆为 6 条非标题正文/小标题（`non_title_prose`）与 4 条 Warren Commission 标题（`warren_titles`）。
- **同一音素时钟对齐与 Bayes $\sqrt{2}$ 恒等式**：
  - 仅使用 GMM 强制对齐边界配合 `put_on_clock` 双向投影（$B \to A$ 与 $A \to B$），**严禁使用声学 DTW 对齐**，并在完全相同的共享有效语音掩码 `eval_mask = speech_mask & covered` 上评估（全集最小覆盖率 `covered_frac_min = 1.0000`）。
  - 对于同文本、同音素时钟下的两条独立真实朗读 $A, B$，若给定文本的不可预测随机朗读波动相互独立同分布，则：
    $$\mathbb{E}\big[\|A - B\|^2\big] = 2\,\mathbb{E}\big[\|A - \mathbb{E}[A \mid x]\|^2\big] \implies \text{RMSE}_{\text{Bayes}} = \sqrt{\frac{\text{MSE}(A, B)}{2}}$$
- **等句型加权与硬停止准则**：先在每个句型内平均句对指标，使 66 对的长标题与 1 对的正文句型具有同等权重（$1/P$），再按句型做配对 Bootstrap（$B = 10{,}000$，固定种子 `2026`）。仅当 `unseen_neither_in_train`（且 $\ge 5$ 个句型）与 `all_independent` 上 `gap(c2 - Bayes)` 的 95% 置信下界均 **$> 1.0\text{ dB}$** 时，才判定存在经证实的可挖掘余量。

## 2. 核心标定结果

### 2.1 汇总与子集对比（Envelope / Level / Shape RMSE，单位 dB ↓）

| 子集 | 句型数 / 句对数 | H-vs-H Env | **Bayes Floor** | `s10_refclock` | `c2_text_mlpg_3state` | `gap(c2 - Bayes)` [95% CI] |
|---|---:|---:|---:|---:|---:|---|
| **`unseen_neither_in_train`** | 7 / 72 | 12.92 | **9.13** | 11.60 | 11.31 | **+2.18 [+1.55, +2.79]** |
| `all_independent` | 10 / 102 | 13.55 | **9.58** | 11.83 | 11.56 | **+1.98 [+1.54, +2.46]** |
| `non_title_prose` | 6 / 6 | 13.46 | **9.52** | 11.88 | 11.51 | +1.99 [+1.33, +2.72] |
| `warren_titles` | 4 / 96 | 13.69 | **9.68** | 11.76 | 11.64 | +1.96 [+1.46, +2.56] |

### 2.2 正交分量与 6 类物理子事件拆解（主公平子集 `unseen_neither_in_train`）

| 分量 / 子事件 (dB RMSE ↓) | H-vs-H | Bayes Floor | `s10_refclock` | `c2_text` | `gap(c2 - Bayes)` [95% CI] | `Δ(s10 -> c2)` [95% CI] |
|---|---:|---:|---:|---:|---|---|
| `env`（总包络） | 12.92 | **9.13** | 11.60 | 11.31 | +2.18 [+1.55, +2.79] | +0.29 [-0.05, +0.63] |
| `env_no_utt_dc`（去句级直流） | 12.37 | **8.75** | 11.25 | 10.85 | +2.10 [+1.47, +2.69] | +0.40 [+0.09, +0.70] |
| `level`（帧级能量） | 8.54 | **6.04** | 7.78 | 7.73 | +1.69 [+1.02, +2.39] | +0.05 [-0.35, +0.46] |
| ├─ `utt_dc` | 3.70 | **2.62** | 2.83 | 3.20 | +0.58 [-0.23, +1.88] | -0.37 [-0.57, -0.18] |
| ├─ `phone_mean` | 5.76 | **4.08** | 5.29 | 5.18 | +1.11 [+0.48, +1.77] | +0.10 [-0.27, +0.52] |
| └─ `intra_phone` | 5.10 | **3.60** | 4.95 | 4.76 | +1.15 [+0.76, +1.53] | +0.20 [-0.09, +0.43] |
| `shape`（谱形） | 9.69 | **6.85** | 8.61 | 8.26 | +1.41 [+1.17, +1.64] | +0.35 [+0.22, +0.46] |
| ├─ `cep1_23` | 8.52 | **6.03** | 7.66 | 7.27 | +1.24 [+0.96, +1.50] | +0.39 [+0.25, +0.52] |
| └─ `cep24_63`（继承 S10） | 3.83 | **2.71** | 3.39 | 3.39 | +0.68 [+0.64, +0.73] | +0.00 [+0.00, +0.00] |
| `stops_closure` | 13.39 | **9.47** | 13.10 | 12.54 | +3.08 [+2.14, +4.09] | — |
| `stops_release_vot` | 15.78 | **11.15** | 14.67 | 11.82 | +0.66 [-0.70, +2.13] | — |
| `fricatives` | 12.59 | **8.90** | 10.61 | 11.62 | +2.72 [+1.44, +3.91] | — |
| `sonorants` | 12.57 | **8.89** | 10.67 | 10.73 | +1.84 [+0.56, +3.06] | — |
| `vowels_boundary` | 11.96 | **8.46** | 11.16 | 10.75 | +2.29 [+1.58, +3.10] | — |
| `vowels_interior` | 13.24 | **9.36** | 11.46 | 11.37 | +2.01 [+1.17, +3.02] | — |

### 2.3 F0 与 DTW Mel-LSD 对照

- **F0（`unseen_neither_in_train`）**：H-vs-H RMSE `3.85 st`，Bayes 下界 **`2.72 st`**（95% CI `[2.14, 3.19]`），`s10_refclock` `4.11 st`（`gap = +1.39 [+0.81, +1.85] st`，`Corr 0.524` vs 人声 `0.698`，`StdRatio 0.731`）。
- **DTW Mel-LSD（未除以 $\sqrt{2}$ 的原始对称值）**：`unseen` 子集上人声对人声 **`6.356 dB`**，`s10_refclock 6.579 dB`，`c2_refclock 6.392 dB`，`baseline_text 6.437 dB`，`c2_text 6.312 dB`；`all_independent` 上人声对人声 **`6.510 dB`**，`c2_text 6.332 dB`。
  - **关键物理发现**：这解释了为何全局 DTW Mel-LSD 看起来“已经接近饱和（6.3–6.5 dB）”，而同一音素时钟下的精确 `Env / Level / Shape` 仍清晰显示 **约 2.0–2.2 dB 的真实余量**——DTW 会用非线性时间规整吸收段内时序/边界与能量轮廓误差。

## 3. 结论与下一步决策

- **停机准则判定**：`HEADROOM_VERIFIED_RUN_PURITY_ABLATION`
  - `unseen_neither_in_train`（7 句型）`gap(c2 - Bayes) = +2.18 [+1.55, +2.79] dB`，95% 下界 `+1.55 > 1.0 dB`；
  - `all_independent`（10 句型）`gap(c2 - Bayes) = +1.98 [+1.54, +2.46] dB`，95% 下界 `+1.54 > 1.0 dB`；
  - 无论去不去句级直流（`env_no_utt_dc +2.10 [+1.47, +2.69]`）还是按正文/标题拆开（`+1.99` / `+1.96 dB`），余量均稳健存在，且主要集中在 **非直流能量（`phone_mean +1.11 dB`、`intra_phone +1.15 dB`）**、**`cep1:23`（`+1.24 dB`）** 以及 **`stops_closure`（`+3.08`）、`fricatives`（`+2.72`，C2 比 S10 反而倒退 1.01 dB）、`vowels_boundary`（`+2.29`）**。
- **后续动作约束**：虽然证实仍有约 2 dB 真实理论余量，但不应再重复无约束的特征调参。按既定路线，单语声学线若继续只允许一次以 **`purity_ok` 为单变量对照**的 `C2-Text` 干净消融（尤其检查训练集边界污染、擦音/清音门控与 `utt_dc`），若该消融仍不能显著缩小此 gap，则应果断冻结单语英文声学线并转向 C5 生产缺陷（`xling_120 en_wer 0.1882`、`sf_seam CER 0.3026`、`probe_*` 运行时耦合）。

## 4. 产物清单

- 脚本：[p1_human_bayes_floor.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/naturalness/p1_human_bayes_floor.py)
- 单测：[test_p1_human_bayes_floor.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/naturalness/test_p1_human_bayes_floor.py)
- 原始结果（gitignored）：[result.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/p1_human_bayes_floor/result.json)、[result.md](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/p1_human_bayes_floor/result.md)
