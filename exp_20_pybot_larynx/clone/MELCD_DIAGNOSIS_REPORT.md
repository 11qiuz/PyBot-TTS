# 同文本 Mel-CD 克隆诊断报告（回应"指标找错了"）

> 用户 2026-11-26 反馈两点：①网页不好比 ②怀疑之前指标找错了。本轮据此重做评估。
> 结论：**两点反馈都对**。

## 1. 之前指标为什么不可信

`verify_clone.py` 用的是：F0/tilt/HNR **单点误差** + 4 路说话人分类命中率。
问题：
- 分类命中率已经饱和（clone_1shot/3shot 的 `acc_all`=100%），**完全没有区分度**；
- F0/tilt/HNR 各管一个标量，而"像不像"是**频谱包络整体形状**，这些标量代理不了；
- 之前 HNR 误差的"退步"（1.228→1.314 dB）就是这个错误指标产生的误导信号。

项目里其实早有正确指标（`judge.evaluate_utterance` 的 Mel-LSD / MCD，Stage5/7/13 都在用），clone 验证却没用。

## 2. 新评估方法（同文本 Mel-CD）

`clone/verify_clone_melcd.py`：
- **强制同文本**：只对有真实文本的目标做（SSB0502/1593 用 extended 索引，bdl/slt 用英文 manifest）。让合成器说真人音频的**原句**，再做 DTW 对齐的 Mel-LSD/MCD。文本不同则 Mel-CD 无意义——这正是旧盲听页"不好比"的根因（真人 Ref 说 heldout 第 4 句，克隆说"今天天气真好"，文本对不上）。
- 严格零泄漏：前 3 句提 profile，其余句做同文本测试。
- 28 条样本（SSB0502×13 + SSB1593×13 + bdl×1 + slt×1）。

## 3. 结果：release 净赢，但英文反向

逐条配对（release − baseline，负数=release 更接近真人=更像）：

| 指标 | 中位差 | 均值差 | 胜/负 (共28) |
|---|---:|---:|---:|
| **Mel-LSD (dB)** | **−0.0152** | −0.0076 | **20 胜 / 8 负** |
| **MCD (dB)** | **−0.0717** | −0.0591 | **20 胜 / 8 负** |
| MCD-CMN (dB) | −0.0624 | −0.0535 | 21 胜 / 7 负 |
| F0-MAE (st) | −0.0004 | −0.0034 | 16 胜 / 12 负 |
| HNR (dB) | −0.0113 | −0.0402 | 16 胜 / 12 负 |

按说话人看 Mel-LSD（baseline → release）：

| 说话人 | baseline | release | 变化 |
|---|---:|---:|---:|
| SSB0502 (女) | 7.4284 | **7.3973** | −0.031 ✅ |
| SSB1593 (女) | 6.8037 | **6.7636** | −0.040 ✅ |
| bdl (男英) | 7.5428 | 7.6060 | +0.063 ❌ |
| slt (女英) | 7.8348 | 7.9520 | +0.117 ❌ |

**解读**：
- 总中位数几乎不动（7.2093→7.2393）是因为**中文改善被英文恶化抵消**——逐条配对才看得见真相（20:8）。
- 之前"HNR 误差退步"是错误指标；在正确的 Mel-CD 上，HNR 迁移那条线 release 反而略好（均值 −0.04）。
- **中文克隆确实更像了；英文克隆变差**——这与 14c 改动里 w_tilt/VTLN 放宽主要按中文基准确定的假设一致，英文需要单独标定。

## 4. 新盲听页（同文本 A/B）

`exp_20_pybot_larynx/listen_sametext.html`（28 组）：
- 每条固定给一句真人文本，下面三条同句音频：**真人 Reference / baseline 克隆 / release 克隆**，直接切换，无需猜谜；
- 每条标注 Mel-LSD 数值，绿色=该条更优。
- 这解决了旧页"文本不同、4 选 1 打乱、答案折叠"导致的不好比问题。

## 5. 下一步建议

1. 先用新页听中文（SSB0502/1593）和英文（bdl/slt），确认 release 在中文是否真的更像；
2. 若确认：把 HNR 那条线保留（Mel-CD 上是净收益），但为**英文路径单独收紧** w_tilt/VTLN（或给 adapter 加语言感知参数）；
3. 若英文改善优先：回退英文侧到 baseline preset。

## 6. 复现

```powershell
$py = "D:\Anaconda\python.exe"
$env:PYBOT_CEILING = "baseline"; & $py exp_20_pybot_larynx/clone/verify_clone_melcd.py
$env:PYBOT_CEILING = "release";  & $py exp_20_pybot_larynx/clone/verify_clone_melcd.py
Remove-Item Env:\PYBOT_CEILING
& $py exp_20_pybot_larynx/clone/build_melcd_ab_page.py
```
