# Stage P7 / P8 客观门禁评测归档（`0.0 MB` 权重）

本目录保存 `Stage P7` 各阶段（Phase 1 → Phase 3.8）、`Stage P8` 中文独白（Phase 3 v3）及 `Track X1` 中英双语混读桥接的**纯文本客观门禁报告（`*.json` / `*.md`）**，从原本被 `.gitignore` 忽略的 `exp_20_pybot_larynx/samples/` 中迁入版本库，确保每个结论都可在干净仓库内追溯核查。

## 目录索引

- `zh_nat_p7/`：
  - `p7_phase1_eval.{json,md}`：Stage P7 Phase 1 基线与线性先验评测
  - `p7_phase2_eval.{json,md}`：Stage P7 Phase 2 声道与底库原型路由评测
  - `p7_phase3_eval.{json,md}` / `p7_phase35_eval.{json,md}` / `p7_phase36_eval.{json,md}` / `p7_phase37_eval.{json,md}` / `p7_phase38_eval.{json,md}`：Phase 3 → 3.8 清晰轨迹（`clean_traj`）、A 计权响度稳定、清辅音平滑逐代消融与长短句门禁报告
- `zh_nat_p8/`：
  - `p8_phase3_eval.{json,md}`：Stage P8 v3（`p8_full`）vs `p7_clean_traj` 四目标（`welt`、`ssb0073`、`sparkle`、`ssb0005`）长句物理门禁与相似度/CER 汇总
  - `p8_xling_eval.{json,md}`：Track X1 中英混读（24 句：`welt`、`ssb0073`、`sparkle`）`p8_full_x1` vs 传统 P3c 对比

## 默认预设说明

- 虽然 `p8_full` 在 `p8_phase3_eval`（综合分 `0.3888` vs `0.3817`、CER `0.1526` vs `0.1659`、`welt drop18 3→0`）及 `p8_xling_eval`（`sim_target 0.4477→0.5062`、`drop18 51→0`）中多项客观指标更优，但 `p8_phase3_eval` 中 `all_gates_ok` 仍为 `False`（`ssb0005` `sim_target` 从 `0.5516` 降至 `0.5210`），且**尚未完成 20 对人工盲听及声门二次压缩（Track 3C 与 8C 叠加）去重消融**。
- 因此默认克隆增强预设当前保持保守的 `clean_traj`（P7.3.8），`p8_full` 作为实验选项保留供选用与对比评测。
