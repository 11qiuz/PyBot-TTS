# HSR 角色长句音色 A/B（Stage 14c）

> 用户 2026-11-26："做点长句对比，目前有好一点。可以继续做 hsr 的对比，那个音色比较显著。"

## 1. 实验设计

- **文本**：《看不见的女朋友》安全节选（前两段，约 30s 量级，实际合成 12.57s，避开成人向内容）
- **角色**：Welt（男中低音 F0 108Hz / F1F2F3 382/1796/2761）、Sparkle（女高音 F0 280Hz / 634/1977/3937），音色差异显著
- **profile**：`pybot_webui/clone_profiles/hsr_{welt,sparkle}_zh.json`，从各 6 段游戏原声干声（52s/77s）提取，含 80 个真谐波 medoid 码本
- **唯一变量**：`ceiling` preset —— baseline（formant_xfer=0，冻结共振峰）vs release（formant_xfer=0.5，按帧迁移目标 codebook 共振峰）
- 同文本、同 profile、同 seed、同 engine 链，只有预设不同

## 2. 客观验证

目标 = profile 的 12 个发音锚点解码后的 cep[4:16] 均值。

| 角色 | baseline→目标距离 | release→目标距离 | 改善 |
|---|---:|---:|---:|
| Welt | 3.1745 | 3.0896 | +0.085 ✅ |
| Sparkle | 2.8953 | 2.7276 | +0.168 ✅ |

两个角色的长句共振峰都更接近目标 profile（release 更优），与短句 28 条实验（MCD-CMN 25:3 胜）一致。

## 3. 试听页

`exp_20_pybot_larynx/listen_hsr_long.html`：
- 每个角色一段 12.57s 长句，**真人音色锚点**（不同台词，仅供对照）+ baseline + release
- 标注 F0/F1/F2/F3、码本规模、RTF
- 玩法：先听真人锚点记住音色，再 A/B baseline vs release，比谁更像这个角色

## 4. 复现

```powershell
$py = "D:\Anaconda\python.exe"
& $py exp_20_pybot_larynx/clone/verify_hsr_long.py
```
