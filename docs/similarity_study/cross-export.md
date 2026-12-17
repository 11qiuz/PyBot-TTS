# SV5 导出兼容

原评分和音频核验完成后，首次导出在 observations.enrich 中遇到 Invalid panel。原三组的清单路径函数不认识独立 SV5 的名称。原始评分包及冻结文件保持不动。用 cross_export 作为单独导出入口，仅在当前进程将 crossing 解析到 SV5 已锁定并验过的 crossing.json，其他名称交回原函数。依然逐条执行声学清单、文件、测量和版本检查，产物记录在 cross-export.json。原有 198 条同时和历史 SV1 的逐项读数、汇总做一致性验证。
