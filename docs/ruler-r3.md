# RULER-R3：整句包络 2×2 拆解（谱形 × 逐帧能量）

2026 年 12 月 6 日。[RULER-R2](ruler-r2.md) 已确认 `full_envelope`（真人谱形 + 真人逐帧能量）在人耳上压倒性胜过 `clock`（4/4）、`full_shape`（4/4）与 `full_source`（7/8, *p* = 0.0352）。RULER-R3 在同一组 8 句探针上补齐 **2×2 析因第四格 `full_level`（底座谱形 + 真人全句逐帧能量）**，以及拆开有声段（`level_voiced`）与清音段（`level_unvoiced`）能量，用人耳盲听（32 对 = 28 主对 + 4 左右互换重复题）与 UTMOS22 交叉验证：**究竟是"单加逐帧能量"就够了，还是必须"谱形 + 逐帧能量联合耦合"？**

## 听众校验

32 对盲听，中位决策时间 **9.8 s/对**（9,763.5 ms）。重复题前后一致率 **3/4**；唯一不一致的对（`r0/p04` `LJ038-0111`）位于听感接近平局的 `level_vs_shape` 组内。

## 2×2 析因与盲听结果

### 人耳盲听对照（本次 R3 + 对应 R2 锚点）

| 对比（目标 vs 对照） | 胜场 / N | 胜率 [Wilson 95%] | 单侧 *p* | UTMOS22 Δ（抽样 / 全8句） | 来源 |
|---|---:|---:|---:|---:|---|
| `env_vs_level`（`full_envelope` vs `full_level`） | **8/8** | **100%** [68%, 100%] | **0.0039** | +1.138 / +1.138 | R3 |
| `env_vs_shape`（`full_envelope` vs `full_shape`） | **4/4** | **100%** [51%, 100%] | 0.0625 | +0.664 / +0.744 | R2 |
| `level_vs_clock`（`full_level` vs `clock`） | **2/4** | 50% [15%, 85%] | 0.6875 | −0.190 / −0.279 | R3 |
| `level_vs_shape`（`full_level` vs `full_shape`） | **3/8** | 38% [14%, 69%] | 0.8555 | −0.394 / −0.394 | R3 |
| `voiced_vs_unvoiced_level`（`level_voiced` vs `level_unvoiced`） | **1/4** | 25% [5%, 70%] | 0.9375 | −0.312 / −0.200 | R3 |
| `level_voiced_vs_clock`（`level_voiced` vs `clock`） | **2/4** | 50% [15%, 85%] | 0.6875 | −0.198 / −0.287 | R3 |

### 2×2 格子全貌（8 句 UTMOS22 均值 + 人耳偏好路径）

| 谱形 \ 逐帧能量 | 底座逐帧能量 | 真人逐帧能量 |
|---|---|---|
| **底座谱形** | `clock`：UTMOS22 **1.755** | `full_level`：UTMOS22 **1.476**（vs `clock` 人耳 **2/4**） |
| **真人谱形** | `full_shape`：UTMOS22 **1.870**（vs `full_level` 人耳 5/8；vs `vowel_shape` 1/4） | `full_envelope`：UTMOS22 **2.614**（vs `full_level` **8/8** *p*=0.0039；vs `full_shape` **4/4**） |

## 结论与 M19 精确工程目标

1. **交互作用占压倒性主导，单因子都不行**：
   - 只把真人逐帧能量套在底座谱形上（`full_level`），人耳相对 `clock` 只有 **2/4（50%）**，相对 `full_shape` 只有 **3/8（38%）**；把能量拆成仅浊音段（`level_voiced`）或仅清音段（`level_unvoiced`）同样只有 2/4 和 1/4。
   - **只有把「真实谱形」与「与之匹配的真实逐帧能量」同时放到一起（`full_envelope`）**，才能在 `full_level` 之上再拿 **8/8（100%, *p* = 0.0039）**、在 `full_shape` 之上拿 **4/4（100%）**，UTMOS22 也从 1.476 / 1.870 跃升到 **2.614**（协同交互增益 **+1.023**）。
2. **为什么之前的 M16–M18 全部无效**：
   - M16 只改元音谱形而锁死底座逐帧功率（落在类似 `full_shape` 的方向，丢掉了与能量包络的耦合）；
   - M17/M18 只调单类能量或清音局部能量而不协同调整整句谱形（落在类似 `full_level` / `level_unvoiced` 的方向）。
   - 人耳听的是**对数谱包络作为整体（即未剥离能量的完整 513 维 `log_env` 动态：音节/音素边界的起落、辅音阻塞—爆破—过渡段的能量与频谱倾斜联动）**，而不是把功率和谱形拆开各自微调。
3. **M19 的明确目标**：
   - **建模对象必须是完整的时频包络状态（`log_env` = 谱形 + 能量同条生成）**，而非独立预测功率再乘到底座谱形上，或固定功率只改谱形；
   - **范围必须是跨音素/音节过渡的全句连续序列**（R2 中不改能量时 `full_shape` 仅 1/4 胜 `vowel_shape`，一旦连同能量一起换入 `full_envelope`，则 8/8 压倒 `full_level`）；
   - 验收继续严格执行 RULER-R1 门禁：**独立 20 对盲听 A/B（≥ 15/20 胜）**，不以 Mel-LSD 或单向 UTMOS22 替代。

## 复跑

命令与文件说明见 [tools/naturalness/README.md](../tools/naturalness/README.md#ruler-r3-整句包络-2x2-拆解)。结果位于 `exp_20_pybot_larynx/samples/ruler_r3_envelope/`（`built.json`、`utmos22.json`、`listen_spec.json`、`human.json`、`report.json`）。
