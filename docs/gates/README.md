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
  - `p8_v4_ablation_eval.{json,md}`：#12 声门/响度/倾斜消融 5 方案对比（`p7_clean_traj`、`p8_v3_current`、`p8_v4_dedup`、`p8_v4_dedup_raw_rd`、`p8_v4_dedup_tilt_uv`）
  - `p8_v4_glottal_audit_eval.{json,md}`：Bug A（Track 3C `glot_nosub` + `s_glot`）与单通 `singlepass` `rd_std` 实测审计

## 默认预设与 #12 消融实测结论

- **默认预设暂保持 `clean_traj`（P7.3.8）**：当前生产 `p8_v3_current` 在长故事物理听感上明显优于 `clean_traj`（`welt_story sim 0.5887 vs 0.5592`，`drop18 0 vs 3`；`sparkle_story sim 0.6836 vs 0.6731`），但在 4 说话人短句综合分上仍略低于 `clean_traj`（`0.3780 vs 0.3836`，主因 `ssb0005` `0.5252 vs 0.5516`）。
- **#12 声门去重实测**：直接捕获 `synthesize_larynx_v2` 的真实 `rd` 序列证实 Track 8C 确将 `rd_std` 压缩了约 47%（`0.1245 → 0.0663`，`rd_p90_p10` `0.3097 → 0.1649`），而 `singlepass`（单通响度/边界 + 保持中位数漂移对齐 `rd`）可将 `rd_std` 100% 恢复至 `0.1245`（`0.3098`）。但各声门去重/高频补偿变体在客观 CER 上均未优于现网 `p8_v3_current`（`0.1659` vs `0.1681–0.1991`），故未盲目改动现网 `zh_p8_*.py`，而是生成 `20 对（p8_full vs clean_traj）+ 4 对（p8_current vs p8_singlepass）` 盲听页交由人工听感最终裁决。
