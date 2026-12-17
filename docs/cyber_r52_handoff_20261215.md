# 2026-12-15 普通话 R5.2 交接

在 PyBot-TTS 根目录双击 [run_r52.cmd](../run_r52.cmd)。单人朗读可以直接输入新句，双人对话按行交替，克隆可选已有开发声音或本地 WAV。旧启动器和原有默认预设保持原样。工作区上级 Downloads 中带 Lab 的试听是开发版本，不能对照正式成绩。

## 已完成并保存

- [正式评测与逐句证据](gates/cyber_r52/README.md)覆盖 162 句，2,754 条正式接口输出及 40 条既有 F5 对照。1,094 条含扩展测量。克隆两版均为 596 / 8,460，新增 40 句需注意原生旁白的转写退步。完整结果和负向例子都保留。
- [完整试听](../../Downloads/PyBotTTS-R5.2-20261215/Start.html)和[逐句对照](../../Downloads/PyBotTTS-R5.2-20261215/Review.html)可直接使用。[便携试听包](../../Downloads/PyBotTTS-R5.2-20261215/PyBotTTS-R5.2-Listen.zip)另含 210 条对照和 8 段短篇。[源码与报告恢复包](../../Downloads/PyBotTTS-R5.2-20261215/PyBotTTS-R5.2-Sources.zip)不含库、录音和评测模型，保留工作区目录关系、逐项 SHA-256 和复核说明。先解压到独立位置再对照。
- 63 项 Python 和 9 项 Node 交互测试通过。逐个核对试听材料和逐句对照页。自动化没有检查真实扬声器和浏览器本地文件权限。交互测试采用模拟设备与页面对象。
- 工具用法、重建和压缩包校验命令见[复核说明](../tools/naturalness/cyber_r52/README.md)。下一阶段的机制实验保持隔离，R5.2 的声音配置不随研究结果更改。

## 复现与中断恢复

北京时间 19:15:47 在首次生成 story40 前[冻结了合成输入](gates/cyber_r52/freeze.json)。摘要为 `02e72d0e197ba6bc776582dd87b190116eb92579a7a9f3944a2ca5d35add57bd`，同时校验 R5.1 版本。新增清单为四类各十句，保留作一次前瞻核验，和 window36 一样不用于调参。所有文本仍属于开发评估。

```powershell
D:\Anaconda\python.exe -B -m tools.naturalness.cyber_r52.freeze
D:\Anaconda\python.exe -B -m tools.naturalness.cyber_r52.run render --workers 2
D:\Anaconda\python.exe -B -m tools.naturalness.cyber_r52.run checks quality w2v physics mos --workers 4
D:\Anaconda\python.exe -B -m tools.naturalness.cyber_r52.run report
```

命令从仓库根目录运行。工作区的 `.cache/cyber_r52` 保存逐条进度，已存在的样本会核对文本、说话人、种子、版本、格式和音频哈希。先等旧进程退出，避免两个进程写同一组。合成进程不加载神经模型。评分依赖本机原有离线模型、资源与开发材料。

## 本轮变化

- 原生朗读和克隆共同修正了相邻音节的基频边界判定，之前取到的是浊音概率。对低能量擦音做选择性保护。
- 原生朗读恢复元音局部变化。对话与强调使用 TRAIN 短语相对于字调预测的起伏。轻声模式在保留声调和辅音的同时调整气声。
- 克隆根据合成音的实测谐波、能量与气声对参考统计量作修正。参考音频仍仅用于建档。不把真人波形、残差或逐帧相位拼进合成结果。
- 双人对话由两个独立接口交替发声，按首尾安静时长补足停顿。每句保留原有采样点。
- 完整套件 63 项测试通过，含隐藏窗口与模拟设备。正式入口三档原生声与选中实验输出共 66 条逐采样点相同。实验记录在 `.cache/cyber_r5/next`，不可拿选型成绩代替正式接口成绩。
- 不修改歌唱与表演模块，不读封存测试数据，不用 F5 拟合。F5 仅有旧 DEV10 的四人同文样本。保留已有工作区更改和所有旧版本。
