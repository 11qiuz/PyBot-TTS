# Stage 14C 相似度天花板消融实验报告

> 分支：`exp-14c-clone-ceiling`（不碰 main）
> 环境：`D:\Anaconda\python.exe`（3.13.9 / numpy 2.3.5 / scipy 1.16.3）
> 全量测试：103/103 通过

## 1. 本轮做了什么

在 11/26 新思路（Stage5 clone V3/V4 流形 + Stage13 KB）基础上，针对"克隆不够像"做第一批可回退的消融改动。
所有旋钮集中在 `adapter.py::_CEILING_PRESET`，通过 `apply_clone_to_control(..., ceiling=...)` 切换：

- `ceiling="baseline"`：恢复改动前行为（HNR 完全不迁移、VTLN 死区 0.04 / 收缩 180、w_tilt 0.12–0.32、BAP[0] 顶 0.08）
- `ceiling=None/"release"`（默认）：放开旋钮（VTLN 死区 0.015 / 收缩 90、w_tilt 0.20–0.45、BAP[0] 顶 0.16、新增 HNR 迁移）

`verify_clone.py` 支持 `PYBOT_CEILING=baseline|release` 环境变量，输出分别落盘：
`clone_results_baseline.json` vs `clone_results.json`（release）。

## 2. 顺带修复（历史遗留，非新思路问题）

端到端验证脚本此前跑不起来，根因是 legacy 语料索引里存了失效的绝对路径 / manifest 相对路径基准错误：
- `legacy/exp_v8_timbre_clone/eval_multilingual_corpus.py`：`_load_zh_5speakers` 对 extended 索引的绝对路径做 checkout 内重建
- `exp_20_pybot_larynx/clone/verify_clone.py`：EN manifest 路径补 `legacy/` 基准

## 3. 消融对比（baseline → release）

### 普通话 5 说话人（严格零泄漏，20 次/条件）

| 指标 | clone_1shot | 变化 | clone_3shot | 变化 |
|---|---:|---:|---:|---:|
| 说话人相似度 margin_all ↑ | 2.4938 → **2.5618** | +0.068 ✅ | 2.2995 → 2.3079 | +0.008 ≈ |
| 音色相似度 margin_4d ↑ | 0.2233 → 0.2174 | −0.006 ≈ | 0.3345 → **0.3527** | +0.018 ✅ |
| timbre4d 识别率 ↑ | 0.85 → 0.85 | — | 0.75 → **0.80** | +0.05 ✅ |
| All 识别率 ↑ | 1.00 → 1.00 | — | 1.00 → 1.00 | — |
| F0 误差 (st) ↓ | 0.408 → **0.385** | −0.023 ✅ | 0.171 → **0.148** | −0.023 ✅ |
| Tilt 误差 ↓ | 0.267 → **0.246** | −0.021 ✅ | 0.272 → 0.297 | +0.025 ⚠️ |
| **HNR 误差 (dB) ↓** | 1.882 → 1.990 | **+0.108 ❌** | 1.228 → 1.314 | **+0.086 ❌** |
| RTF | 0.0497 → 0.0511 | +0.0014 | 0.0505 → 0.0517 | +0.0012 |

跨语种 F0 误差中位：0.180 → 0.175 st（略好）；最大 0.329 → 0.310（略好）。

### 结论（诚实版）

- ✅ **确认改善**：3-shot 音色识别率、音色相似度 margin_4d、F0 误差、跨语种 F0——说明 VTLN 死区/收缩 + w_tilt 放宽方向是对的。
- ❌ **未达目标**：新增的 HNR 迁移让 **HNR 客观误差变差了 0.09–0.11 dB**。目标说话人 HNR 呈两极（男声 ~10.7、女声 ~15.7，基底 14.7），BAP/jitter 的映射尺度把气声量推过了头，或 1-shot prompt 的 HNR 估计本身噪声大。
- ⚠️ 3-shot tilt 误差略升，与 w_tilt 放宽后的方向冲突有关。

**净判断**：release preset 在"说话人身份相似度"上小幅胜出，但在 HNR 维度退步。这是可接受的实验中间态，不是最终答案——下一步应针对 HNR 映射做参数扫描（减小 hnr_w_gain），或干脆把 HNR 迁移单独关掉再对比，隔离出 VTLN/w_tilt 的净收益。

## 4. 试听

- 盲听对照台（由最后一次 release 运行生成）：`exp_20_pybot_larynx/listen_clone.html`

## 5. 复现命令

```powershell
$py = "D:\Anaconda\python.exe"
# baseline
$env:PYBOT_CEILING = "baseline"; & $py exp_20_pybot_larynx/clone/verify_clone.py
# release
$env:PYBOT_CEILING = "release";  & $py exp_20_pybot_larynx/clone/verify_clone.py
Remove-Item Env:\PYBOT_CEILING
# 单元测试
& $py -m unittest discover -s exp_20_pybot_larynx/tests
```
