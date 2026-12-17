# Stage P9 Phase 1 多说话人锚点蒸馏准备报告

- 锚点总数：**`75`**（男声 **`39`** 位 + 女声 **`36`** 位）
- 零泄露校验：与全部 10 个 P9 目标及锁定基线说话人交集 = **`0`**
- 男声参考 F0 分布（min / med / max）：`[95.6, 142.4, 210.2]` Hz
- 女声参考 F0 分布（min / med / max）：`[175.3, 227.4, 284.6]` Hz
- 年龄/口音分布：`age={'A': 2, 'B': 56, 'C': 13, 'D': 4}` | `accent={'north': 51, 'others': 1, 'south': 23}`
- 平衡句表 `bank150` 覆盖率（相对 `bank500`）：音素-声调 **`100.0%`** (`105/105`)，二元转移 **`100.0%`** (`570/570`)
- 计划生成总量：`75 × 150 = 11,250` 句
- 输入压缩包：`D:\ZaWu\PyBotTTS\.cache\colab_inputs\p9_phase1_anchors_bundle.zip` (`18.66 MB`)
- Colab 笔记本：`D:\ZaWu\PyBotTTS\.cache\colab\p9_phase1_anchors_teacher.ipynb`

## Colab 执行步骤
1. 将 `p9_phase1_anchors_bundle.zip` 上传至 Google Drive `MyDrive/pybot_p9/inputs/`（或直接拖到 Colab `/content/`）。
2. 在 Colab 打开 `p9_phase1_anchors_teacher.ipynb`（推荐选 **A100** 或 **L4** GPU）。
3. 如需分两次跑，在 Cell 1 设置 `SHARD_FILTER = "male"`（39 位）或 `"female"`（36 位）；留 `None` 则一次全跑。
4. 跑完后运行 Cell 3，下载 `p9_phase1_anchors_male.zip` 与 `p9_phase1_anchors_female.zip` 解压到 `D:/ZaWu/PyBotTTS/.cache/cloud_out/p9_phase1_anchors/`。
