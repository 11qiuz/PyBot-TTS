# SV4　冻结离线评分方法

## 范围和先后顺序

本轮仅测开发声线。合成、听评抽题和打分分别运行。SV1、SV2、SV3 的文本、处理和种子先锁定，评分只读该组全部落盘并核验后的输出。不同组可并行，绝不按打分、转写或偏好挑选替代刺激、训练或调整合成。听评编号在 SV1 中已登记。各评分器在首次打分前只做依赖加载与程序生成的两段线性扫频信号检查。各句都用整条原电平输出，无主动截短、无二次响度匹配。旧 R5.2 与 F5 既有汇总可见。WavLM 是额外复核。不能把本结果与其他论文测试集的表格直接相比。

预检记录过一次题名与文本混淆。上下文清单草稿的 SHA-256 为 `b544b1782173ac2a637f3d1024e30502ffa8f690f190460d17275cc483496951`，仅保存在本地 preflight，未送评。以 [W52d 原回执](../harmonic_study/rain.json) 校正。编号 45b2a2884ab7 是完整的「你听，雨已经停了。再过一会儿，我们就能看见星星了。」。目前 star 两条动态路径都复现该指纹。short 是另加的三字对照。一个内容哈希出现多个规范化文本或角色时拒绝登记。重复输出只做一次推理，在各自配对内保留相同结果。

## 锚点

- 确认建声与异文留样无哈希重合。在旧评测锚点顺序与摘要上对齐。Welt 建声 12、独立真人 12、F5 提示源 1，以及另 24 条历史研究建模材料分列。Welt 主读数为共同的 12 条独立留样。后两条女声只报各自唯一的建声参考，绝不把同文对照、把一条切开或把别的角色当成独立真值。两条女声不能据此判断独立录音上的泛化。
- 早期 W 系列在 12 条之外还用 24 条 Welt 材料做过建模。F5 参考出现于早期开放探查。独立的含义是与本次建声和该历史建模组区分开，并非整项研究从未见过这些声音。使用之前 R5.2 的现有开发独立组，不另开其他未用的封存音频。其他老开发角色只作对照。计算同人异录音、异人、同文字异合成声线以及对其他五个建声中心的最近余弦差。Welt 单条提示路径对公共 12 条和专用提示都打分。
- 每段提取 L2 单位向量。多段先等权取均值再归一化，完全沿用原 R5.2。另算各单段间余弦，避免把中心对中心、单句对中心、单句对单句混用。跨句稳定性用同角色同版本所有不同句子的两两平均余弦及第 5 百分位，并与角色间区分一起看。重复种子不当成新增文本。
- 老 F5 仅用授权的存量 WAV 或 FLAC。主 10 句校验上游 FLAC 与归档 WAV 的样本数、采样率和相关性，再用归档 WAV 复现历史成绩。500 句开发库另算。F5 和其他路径同台词同角色，不声称全部系统使用相同预处理、随机种子、建声时长、先验或资源。

## 评测器

- ECAPA、CAM++ 和 Whisper 直接用 [原工具](../../tools/judge/judge_cli.py) 与 [原环境](../../tools/naturalness/cyber_r4/run.py) 的 check 配置。单声道 16 kHz 多相重采样，ECAPA 为 SpeechBrain spkrec-ecapa-voxceleb，CAM++ 为中文 3D-Speaker ONNX。中文转写沿用 faster-whisper large-v3-turbo、原始中文提示、beam 5、无 VAD、CUDA int8_float16。拒绝中途换后端。用原 normalize_zh_cer_text 和 Levenshtein，全组错误总数除以目标字总数。转写口径与旧版一致，不等于人耳识字率，不用于断定某个声调。与旧 Welt Calibrated 162 和 F5 10 逐条比对，保留漂移。
- [论文的 SIM-o 定义](https://arxiv.org/html/2410.06885v1) 和 [项目验证脚本](https://github.com/SWivid/F5-TTS/blob/main/src/f5_tts/eval/utils_eval.py) 使用 WavLM-large 说话人验证和余弦。按 [F5 评测说明](https://github.com/SWivid/F5-TTS/blob/main/src/f5_tts/eval/README.md) 所链的 [验证权重](https://drive.google.com/file/d/1-aE1NfzpRCLxA4GUxX9ITI3F9LlbtEGP/view) 以 Drive 元数据校验。实际文件取自[同哈希镜像的固定版本](https://huggingface.co/lmzjms/wavlm-large/blob/f1c40859a86883dac660f314165a2ea45a8e4dab/wavlm_large_finetune.pth)，1,301,926,579 字节，SHA-256 为 `51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b`。
- 使用 [F5-TTS 1.2.0](https://pypi.org/project/f5-tts/1.2.0/) 中的说话人验证头和 [S3PRL 0.4.18](https://pypi.org/project/s3prl/0.4.18/) WavLM 包装器，缓存只提取验证所需代码。配置核自 [S3PRL 的原始模型](https://huggingface.co/s3prl/converted_ckpts/blob/main/wavlm_large.pt) 文件头，未反序列化文件头。权重只以 weights_only 读取，25 组隐层特征、256 维声纹。明确排除唯一额外的训练分类投影 loss_calculator.projection.weight，实际网络 710 项严格加载。用 SoundFile 解码单声道浮点和原脚本同类 torchaudio 16 kHz 重采样，在 CPU 上不填充、逐条推理。只将「单句对 F5 提示片段」称为接近该论文的 SIM-o 口径。用独立真人中心和建声中心的分数另列。中文 CER 继续用项目原有路径，与论文 Paraformer 口径不同。

## 统计与解读

每种模型单列，不按任意比例平均为综合分或百分比。比较同角色同文本，主比较以每条句子作为配对单位。余弦差和 CER 差给出配对重抽样描述区间（固定种子，10,000 遍，按文本同步抽样，CER 每遍重新汇总分母）。跨句均值的差采用按文本删除一个句子的配对 jackknife，绝不将句对当成独立样本。固定现有真人参考，故不包含参考选择、听者或说话人总体的不确定性。对 10 句的小表、单句和多重探索不作强结论。若三种评分器方向不同，全部保留。包括每个角色跨文字、换标签、等比移调和换种子时的余弦变化、真实基频读数、跨角色距离和 CER。表演要另看语境、强度、发声状态和人耳是否仍像本人。
