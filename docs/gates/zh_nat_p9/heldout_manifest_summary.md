# Stage P9 冻结开发集与留出集清单（10s / 30s / 60s 参考分档）

- 生成时间：`2026-12-10T11:00:18.500217+00:00`
- 零泄漏审计：`nested_tiers_ok=True`, `ref_eval_disjoint_ok=True`, `real_pool_zero_leakage_ok=True`, `heldout_not_in_p7_prior_ok=True`
- 排除文本总数：`313`；Phase 1 平行语料池锁定排除说话人数：`54`

| 目标 | 分割 | 性别 / 路由 | 风格 / 来源 | F0 中位 (Hz) | 10s 实长 (条) | 30s 实长 (条) | 60s 实长 (条) | `eval_real` 条数 | `real_bank_pool` (L4r) | `f5_prompt` (sha256前10) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `welt` | `dev` | male / `male_s16` | game_dubbing | 103.0 | 10.4s (6) | 32.5s (12) | 63.5s (19) | 12 | 0 | `welt_hf_5058_SideX_sys1_welt_102` (`3f294340f6`) |
| `ssb0073` | `dev` | male / `male_s16` | read_aishell3 | 134.2 | 11.2s (4) | 30.1s (9) | 63.7s (17) | 12 | 0 | `SSB00730014` (`246d9c6bfe`) |
| `sparkle` | `dev` | female / `female_sf` | game_dubbing | 285.0 | 10.4s (6) | 22.0s (cap) (12) | 22.0s (cap) (12) | 12 (LOO) | 0 | `sparkle_s4_e` (`6a0bb03068`) |
| `ssb0005` | `dev` | female / `female_sf` | read_aishell3 | 248.4 | 13.1s (2) | 32.0s (6) | 59.1s (cap) (12) | 8 | 0 | `SSB00050010` (`7705986807`) |
| `ssb0139` | `heldout` | male / `male_s16` | read_aishell3 | 137.2 | 12.4s (3) | 31.3s (8) | 63.4s (16) | 12 | 457 | `SSB01390003` (`a6b7de8864`) |
| `ssb0966` | `heldout` | male / `male_s16` | read_aishell3 | 136.6 | 14.4s (3) | 30.4s (7) | 63.7s (15) | 12 | 374 | `SSB09660003` (`8c34a4ef93`) |
| `ssb0578` | `heldout` | female / `female_sf` | read_aishell3_north | 237.2 | 11.8s (3) | 34.7s (10) | 61.7s (20) | 12 | 0 | `SSB05780012` (`186bbd9640`) |
| `ssb1125` | `heldout` | female / `female_sf` | read_aishell3_south | 238.5 | 11.9s (5) | 31.1s (11) | 54.1s (cap) (20) | 12 | 0 | `SSB11250006` (`e405a55122`) |
| `neuvillette` | `heldout` | male / `male_s16` | game_dubbing | 91.4 | 10.5s (2) | 32.2s (6) | 63.1s (12) | 12 | 500 | `neu_vo_ARLQ003_4_neuvillette_08_cd99fd81413fb5e6` (`f4da011416`) |
| `ascend_spk17` | `heldout` | female / `female_sf` | conversational_ascend | 198.0 | 13.0s (3) | 30.6s (7) | 61.5s (14) | 12 | 0 | `ascend_spk17_zh_test_00007` (`b1c432a5e6`) |
