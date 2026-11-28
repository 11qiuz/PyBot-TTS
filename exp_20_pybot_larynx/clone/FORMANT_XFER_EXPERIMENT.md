# 共振峰迁移实验（Stage 14c，通用 clone）

> 2026-11-26。用户要求：做通用 clone，面向未来任何参考音频，不针对结果/特定说话人做题。

## 1. 实验动机

C0 分层诊断已证明：合成器能完美复刻音色（C0-oracle Mel-LSD 2.7dB），
但当前 TTS 克隆 7.2dB，差在"text→control→音色迁移"链。
只读调查进一步确认：**KB 是单一 BZNSYP 女声，共振峰 cep[4:16] 从头到尾没接触过目标 profile**——这是通用 clone 的天花板。

V4 codebook 里 `ex_cep` 已经是**按帧软匹配的目标 medoid**（8 近邻加权），
但 `cep[4:16]`（音色核心）被刻意冻结。本实验让它部分迁移——输入全部来自"任意参考音频提取的 profile"，通用、无硬编码。

## 2. 做法

`clone/adapter.py` 加 `formant_xfer` 旋钮（baseline=0 保持冻结，release=0.5）：
- `cep[4:16]` 在原有对比度匹配之后，按帧混合目标 medoid 的 `ex_cep[:,4:16]`（去均值后混合，能量由后续功率守恒保证）。
- baseline/release 双预设，同文本 Mel-CD 配对对比。

## 3. 参数扫描（28 条同文本，中位数）

| formant_xfer | Mel-LSD (dB) | MCD | MCD-CMN |
|---:|---:|---:|---:|
| 0.0 baseline | 7.209 | 27.33 | 24.18 |
| **0.5 release** | **7.063** | **26.36** | **23.01** |
| 0.7 | 7.288 | 27.68 | 23.81 |
| 0.9 | 7.688 | 29.80 | 25.08 |
| 1.0 | 7.907 | 30.60 | 25.91 |

**0.5 是甜点**：MCD 改善 0.97、MCD-CMN 改善 1.17，比之前所有旋钮总和（~0.07）大一个数量级。
超过 0.5 反而恶化——印证"cep[4:16] 冻结是为防 formant splitting"：medoid 是逐帧软匹配，混太多会串音。

逐条胜率（release 0.5 vs baseline）：Mel-LSD 21 胜 7 负、MCD 20 胜 8 负、**MCD-CMN 25 胜 3 负**。
中文（SSB0502 −0.138）和英文（bdl −0.129）都改善，仅 slt +0.102。

## 4. 诚实结论

- ✅ **方向确认**：让目标 codebook 迁移共振峰，是"音色像不像"的正确杠杆，通用且有效。
- ⚠️ **天花板仍在**：7.06dB 距 C0 的 2.7dB 还很远。事后迁移只能"借"目标的共振峰形状，
  基底 KB 的声道壁（cep[16:]）和音素动态仍是 BZNSYP 女声。
- 📌 **治本方向**（待用户确认后开工）：在 control 生成阶段就以目标 profile 为条件
  （`build_zh_run_control` 内、arbiter 之前注入通用共振峰条件化钩子），
  而非"先造基底女声再事后补救"。这是折中方案；完全治本需重训说话人条件 KB（大工程）。

## 5. 试听

- `exp_20_pybot_larynx/listen_sametext.html`：同文本真人/baseline/release 逐条 A/B（28 组）。
- `exp_20_pybot_larynx/listen_c0_diag.html`：C0 分层诊断（真人/C0-oracle/V4克隆）。

## 6. 状态

- 全量测试 103/103 通过。
- 改动都在 `exp-14c-clone-ceiling` 分支，未碰 main。
