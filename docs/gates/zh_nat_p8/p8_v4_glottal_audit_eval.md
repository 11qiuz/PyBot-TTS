# Stage P8 Bug A（Track 3C `glot_nosub` + `s_glot`）与单通声门去重 3 方案审计

## 3 方案 4 说话人均值与故事门禁总表
| 方案 | 综合分 | `mean_sim` | `mean_margin` | `mean_cer` | `rd_std` | `rd_p90_p10` | `welt` | `ssb0073` | `sparkle` | `ssb0005` | `welt_story(drop18)` | `sparkle_story(drop18)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `p7_clean_traj` | 0.3836 | 0.4885 | +0.0978 | 0.1637 | 0.1245 | 0.3097 | 0.4343 | 0.3914 | 0.5768 | 0.5516 | 0.5592(3) | 0.6731(0) |
| `p8_v4_nosub` | 0.3742 | 0.4828 | +0.1034 | 0.1703 | 0.0663 | 0.1649 | 0.4402 | 0.3967 | 0.5691 | 0.525 | 0.5887(0) | 0.6836(0) |
| `p8_v4_nosub_singlepass` | 0.3733 | 0.482 | +0.1029 | 0.1703 | 0.1245 | 0.3098 | 0.4362 | 0.396 | 0.5708 | 0.5251 | 0.5872(0) | 0.6846(0) |

## 故事长句物理听感细节
| 样本 | `crest_db` | `para_aw_rng` | `j6_aw` | `syl_aw_sd` | `drop18` | `drop24` | `realism_ok` | `loudness_ok` | `sim_tgt` |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|
| `welt_p7_clean_traj` | 14.78 | 1.62 | 0 | 1.09 | 3 | 0 | True | True | 0.5592 |
| `sparkle_p7_clean_traj` | 14.56 | 1.27 | 7 | 2.63 | 0 | 0 | True | True | 0.6731 |
| `welt_p8_v4_nosub` | 14.55 | 1.9 | 0 | 1.35 | 0 | 0 | True | True | 0.5887 |
| `sparkle_p8_v4_nosub` | 14.53 | 1.3 | 6 | 2.44 | 0 | 0 | True | True | 0.6836 |
| `welt_p8_v4_nosub_singlepass` | 14.86 | 1.91 | 0 | 1.3 | 0 | 0 | True | True | 0.5872 |
| `sparkle_p8_v4_nosub_singlepass` | 14.52 | 1.34 | 7 | 2.43 | 0 | 0 | True | True | 0.6846 |
