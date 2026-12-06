# PyBotTTS M14 自然度实验

在仓库根目录运行。实验需要本地 M12 HQ 声库，以及 BZNSYP、AISHELL、ARCTIC 的已有录音和标注。

```powershell
python -X utf8 -B -m tools.naturalness.m14_probe
python -X utf8 -B -m tools.naturalness.m14_capacity
python -X utf8 -B -m tools.naturalness.m14_candidate
python -X utf8 -B -m tools.naturalness.m14_listen dev --out ../Downloads/PyBotTTS-M14-Naturalness-Listening.html
python -X utf8 -B -m tools.naturalness.m14_listen locked --out ../Downloads/PyBotTTS-M14-Locked-Listening.html
```

开发试听使用四句，统计使用中英各八句。每句先生成当前 M12，再读取真人录音作诊断。普通话 BZNSYP 使用声母、韵母边界，其他录音使用非神经强制对齐。普通话韵母内部的边界按 M12 音素比例分配。谱形、强弱和非周期性替换使用共同的清浊匹配帧。

候选筛选实验用真人倒谱的五段变化给当前库中的候选重评分，继续使用原有接缝代价。五段重合成对照从同一真人轨迹压缩和解码。两者都只用于开发诊断。

纯文本候选使用闭式岭回归拟合相邻音素、重音或声调、词内位置等条件下的轨迹修正。开发集决定修正模式，拟合文件与选择结果一起校验。锁定集的合成先完成，随后才读取这 40 句的录音。PCM 对照、参数与逐句结果位于 `exp_20_pybot_larynx/samples/m14_naturalness/`。

```powershell
python -X utf8 -B -m tools.naturalness.m14_candidate `
  --text "The lights came on as the train reached the station." `
  --lang en --reference reference.wav --wav m14.wav
```

将 `reference.wav` 换成独立的同语种音色参考。可提供多条 WAV。使用 `--reuse-fit` 可复用已经冻结的拟合文件，重新生成锁定对照。

## F5 控制量对照与元音谱形校正

已生成 NAT-01 后，可将 M14 控制映射到同句 F5 时钟，并用同一套 HQ 发声参数比较控制量替换。后续元音校正采用真人录音拟合，使用另外预留的 40 条中英文文本检验。

```powershell
python -X utf8 -B -m tools.naturalness.m14_f5_controls
python -X utf8 -B -m tools.naturalness.m14_vowels
python -X utf8 -B -m tools.naturalness.m14_vowels `
  --text "The station lights came on after sunset." `
  --lang en --reference reference.wav --wav vowel-candidate.wav
```

同设置比较的文件为 `ruler/same_renderer_controls.json`。拟合文件、开发集选择、逐句评测与音频位于 `followup/vowels`。文本合成会核验选择记录和两级拟合文件的指纹。

独立注册录音附有转写时，`python -m tools.naturalness.m14_vowel_enrollment` 可以检验三条或十二条注册句所能提供的额外说话人谱形校正。这个诊断使用开发句评估，并把记录写入 `followup/vowels/enrollment_probe.json`。

`python -m tools.naturalness.m14_reference_distance` 复用 NAT-01 的现有 FLAC，计算 C0、M12、M14 和 F5 与同人同文原录的 DTW Mel-LSD，逐条写入 `ruler/reference_distance_audit.json`。它衡量对某一次朗读的还原程度。Piper 沿用固定音色，未参与这项对照。

## M15 固定英语读者的元音轨迹实验

在现有 LJSpeech 原声底座上，用相同的六个统计轨迹状态比较联合路径和分别选取的路径。条件均值与原声底座一起作对照。模型使用已有的 Stage 11 LJSpeech 音素对齐缓存。留出句与重读对照使用原始 LJSpeech 音频和已冻结的 M14 英语 GMM-HMM。三个文本修正版都保持整句样本数和已有停顿时长。

```powershell
python -X utf8 -B -m tools.naturalness.m15_lj fit
python -X utf8 -B -m tools.naturalness.m15_lj repeats
python -X utf8 -B -m tools.naturalness.m15_lj dev
python -X utf8 -B -m tools.naturalness.m15_lj heldout
python -X utf8 -B -m tools.naturalness.m15_lj oracle
python -X utf8 -B -m tools.naturalness.m15_lj text `
  --text "The lantern was still burning when the last train arrived." `
  --mode joint --wav m15-sample.wav
```

实验目录是 `exp_20_pybot_larynx/samples/m15_lj_prosody/`，提供数据划分、拟合指纹、逐句结果及 PCM WAV。`text` 读取冻结的 M15 拟合文件和底座资产。`repeats` 和 `oracle` 使用实测控制作诊断。合成、拟合与对照各自可以使用 `--out` 在独立目录运行。按本机配置离线运行 `python -m tools.naturalness.m15_lj_judge quality`、`speaker`、`clarity --quick` 可分别生成录音质量、声纹和两条预选句的转写结果。听全句自然度可用 `python -m tools.naturalness.m15_lj_listen --output m15-listen.html` 生成两条冻结例句的离线对照页。

## M16 固定英语读者的完整元音谱形

同一 LJSpeech 原声底座上，比较只修正元音平均谱形、直接预测五段谱形、移动两个谱峰后预测五段谱形。留出句排除了 M15 的开发、验收和重读文本。各版本共用音素时钟、音高、清浊、激励和逐帧谱包络功率。另在 16 条新句上，只应用预测的第 1–23 项倒谱变化，保留底座的第 24 项及以上细节。

```powershell
python -X utf8 -B -m tools.naturalness.m16_study fit
python -X utf8 -B -m tools.naturalness.m16_study dev
python -X utf8 -B -m tools.naturalness.m16_study heldout --batch 7
# 可重复执行，继续读取已冻结的 WAV 并完成剩余评分
python -X utf8 -B -m tools.naturalness.m16_study score --batch 7
python -X utf8 -B -m tools.naturalness.m16_inventory
python -X utf8 -B -m tools.naturalness.m16_details
python -X utf8 -B -m tools.naturalness.m16_details --mode retain_detail `
  --text "The morning train left before the shops opened." --wav m16-detail.wav
```

逐句结果存于 `samples/m16_vowel_spectrum/`。`m16_check --score quality` 和 `m16_check --score speaker` 使用本机缓存进行离线评分。相同工具的 `--listen m16-listen.html` 导出两条预选例句。纯文本合成分别由 `m16_study text` 和 `m16_details --text` 提供。

## M17 从已测参数中选择单条元音轨迹

使用 M16 冻结的直接预测曲线组织候选。排序依据有元音的中间谱形、进入与离开元音时的变化、转折、时长和相邻有声段的衔接。用同样的声带与时序比较 32 条候选中的单条参数、前八条参数的平均以及保留底座平均谱形的版本。原录只进入离线评估和真人控制对照。

```powershell
python -X utf8 -B -m tools.naturalness.m17_study build
python -X utf8 -B -m tools.naturalness.m17_study generate
python -X utf8 -B -m tools.naturalness.m17_study score --batch 6
python -X utf8 -B -m tools.naturalness.m17_study quality
python -X utf8 -B -m tools.naturalness.m17_study speaker
python -X utf8 -B -m tools.naturalness.m17_reference_control
python -X utf8 -B -m tools.naturalness.m17_level_control
python -X utf8 -B -m tools.naturalness.m17_level_control --partition
python -X utf8 -B -m tools.naturalness.m17_study text --mode centered `
  --text "After the storm the harbour was quiet again." --wav m17.wav
```

`score` 可重复执行接着评分，直到 `samples/m17_vowel_trajectory/result.json` 覆盖全部 24 条留出句。`quality` 与 `speaker` 使用已缓存的评测模型。参数库存于同一实验目录的 `inventory.npz`。新文本合成使用其中的参数、M16 预测器及正常声带资产。

清音能量原型由 `python -m tools.naturalness.m17_unvoiced_energy fit` 拟合。随后用 `score`、`quality`、`speaker` 在独立的 20 条新句上评估，结果位于 `samples/m17_vowel_trajectory/unvoiced_energy/`。`m17_unvoiced_energy text --text <句子> --wav <路径>` 合成新句。

## M18 清音能量事件

16 条诊断句使用真人音素时钟。在塞音与擦音的清音窗口中，移动能量陡升点或峰值，逐个音素核验各版的帧能量分布。24 条独立留出句使用英语底座的文本时钟。四个修正版使用相同的预测能量分布，分别沿用原能量次序、按时长展开曲线、按文本预测的事件定位，以及按底座检测的事件定位。底座事件置信度不足时使用文本预测的位置。

```powershell
python -X utf8 -B -m tools.naturalness.m18_study fit
python -X utf8 -B -m tools.naturalness.m18_study generate
python -X utf8 -B -m tools.naturalness.m18_study oracle
python -X utf8 -B -m tools.naturalness.m18_study score
python -X utf8 -B -m tools.naturalness.m18_study quality
python -X utf8 -B -m tools.naturalness.m18_study speaker
python -X utf8 -B -m tools.naturalness.m18_study text `
  --text "Six students packed their coats before the last ferry left." --wav m18.wav
```

`oracle` 与 `score` 支持 `--batch 4` 并从已完成的句子继续。结果和 WAV 存于 `samples/m18_unvoiced_events/`，真人时钟对照位于 `same_clock/`。`text` 使用冻结的岭回归参数和现有发声底座。`quality` 与 `speaker` 使用本地缓存的评测模型。
