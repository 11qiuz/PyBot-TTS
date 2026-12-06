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

## RULER-R1 自然度量尺校准

在开展新的 M 系列实验之前，先检验各把候选量尺能否反映"单独听新句像不像真人"。固定 LJSpeech 同一位读者，生成三组刺激：

- **构造阶梯**：在真人音素时钟上，把控制量从 C0（α = 0）按 α = ⅓、⅔ 逐步混合到文本底座（α = 1），共 20 句。
- **重读对**：同一读者对同一文本的两遍真人朗读，加上该文本的纯文本底座。
- **种子复测**：同一底座用 4 个不同种子分别渲染。

M15–M18 已有的 WAV 只建索引，不重新生成。验收标准事先冻结：

| 标准 | 内容 | 通过线 |
|---|---|---|
| C1 | 阶梯单调性：逐句 Spearman ρ 的平均值 | ≥ 0.9 |
| C2 | 同一文本下，另一遍真人朗读的得分高于纯文本底座 | 胜率 ≥ 90%，且配对差的 95% 区间不含 0 |
| C3 | 与盲听结果一致；只统计前后答案一致的对 | ≥ 80% |
| C4 | 在 20 句上的最小可检出差（MDE） | 需能算出 |

评测器装在 `pybot-eval-site` 之后叠加的 `pybot-ruler-site`。运行时代码不导入任何评测包。

```powershell
# 生成刺激（数字声带；需要 pybot-eval-site 中的 soundfile）
$env:PYTHONPATH = 'D:\ZaWu\PyBotTTS\.venvs\pybot-eval-site'
python -X utf8 -B -m tools.naturalness.ruler_r1 build
python -X utf8 -B -m tools.naturalness.ruler_r1 listen --html ..\Downloads\PyBotTTS-R1-Blind.html

# 评分（离线；7 个评测器逐个运行，可断点续跑）
$env:PYTHONPATH = 'D:\ZaWu\PyBotTTS\.venvs\pybot-eval-site;D:\ZaWu\PyBotTTS\.venvs\pybot-ruler-site'
$env:HF_HUB_OFFLINE = '1'
foreach ($j in 'mel_lsd','dnsmos_p808','utmos22','distillmos','utmosv2','ecapa','whisper_wer') {
  python -X utf8 -B -m tools.naturalness.ruler_r1 judge --only $j
}

# 导入盲听答案并出报告
python -X utf8 -B -m tools.naturalness.ruler_r1 import ..\Downloads\ruler_r1_answers.json
python -X utf8 -B -m tools.naturalness.ruler_r1 report
```

结果位于 `samples/ruler_r1/`：`split.json`、`stimuli.json`、`listen_spec.json`、`scores.jsonl`、`human.json`、`report.json` 和 `report.md`。试听页只含不透明的音频编号，编号与刺激的对应关系只写在 `listen_spec.json` 中。门禁规则与结论见 [docs/ruler-r1.md](../../docs/ruler-r1.md)。统计函数的单元测试：`python -B -m pytest tools/naturalness/test_ruler_r1.py -q -p no:cacheprovider`。

## RULER-R2 大因子定位与 M15/M17 盲听摸底

直接复用磁盘上已有的 24 kHz 等响 WAV（`m15_lj_prosody/heldout`、`m17_vowel_trajectory`、`m17_vowel_trajectory/reference_control`），完成：
1. 8 句 × 14 种因子的 UTMOS22 离线扫描（112 WAV）；
2. 74 对盲听（`m15:joint` 20 对正式门禁、`m17:centered` 20 对正式门禁（排除 R1 听过的 2 句）、6 组大因子定位共 28 对、6 对左右互换重复题）。

```powershell
$env:PYTHONPATH = 'D:\ZaWu\PyBotTTS\.venvs\pybot-eval-site;D:\ZaWu\PyBotTTS\.venvs\pybot-ruler-site'
$env:HF_HUB_OFFLINE = '1'
python -X utf8 -B -m tools.naturalness.ruler_r2_diag utmos
python -X utf8 -B -m tools.naturalness.ruler_r2_diag listen --html ..\Downloads\PyBotTTS-R2-DiagGate.html
python -X utf8 -B -m tools.naturalness.ruler_r2_diag import ..\Downloads\ruler_r2_answers.json
python -X utf8 -B -m tools.naturalness.ruler_r2_diag report
```

结论见 [docs/ruler-r2.md](../../docs/ruler-r2.md)；单元测试：`python -B -m pytest tools/naturalness/test_ruler_r2_diag.py -q -p no:cacheprovider`。

## RULER-R3 整句包络 2×2 拆解

在同一组 8 句 `m17_vowel_trajectory/reference_control` 探针上补齐 `full_level`（`level_all`）、`level_voiced`、`level_unvoiced`，与已有的 `clock`、`full_shape`、`full_envelope` 构成 2×2（谱形 × 逐帧能量）对照与 32 对盲听页。

```powershell
$env:PYTHONPATH = 'D:\ZaWu\PyBotTTS\.venvs\pybot-eval-site;D:\ZaWu\PyBotTTS\.venvs\pybot-ruler-site'
$env:HF_HUB_OFFLINE = '1'
python -X utf8 -B -m tools.naturalness.ruler_r3_envelope build
python -X utf8 -B -m tools.naturalness.ruler_r3_envelope utmos
python -X utf8 -B -m tools.naturalness.ruler_r3_envelope listen --html ..\Downloads\PyBotTTS-R3-Envelope.html
python -X utf8 -B -m tools.naturalness.ruler_r3_envelope import ..\Downloads\ruler_r3_answers.json
python -X utf8 -B -m tools.naturalness.ruler_r3_envelope report
```

结论见 [docs/ruler-r3.md](../../docs/ruler-r3.md)；单元测试：`python -B -m pytest tools/naturalness/test_ruler_r3_envelope.py -q -p no:cacheprovider`。

## V1 声码器与 C0 上限拆解

使用离线 `pyworld==0.3.5`（仅在 `.venvs\pybot-ruler-site`）在 8 句 `m17_vowel_trajectory/reference_control` 探针上拆解 `PyBot C0 → Human` 的分析端与合成端差异，并检验 Stage 10 文本直出挂接 WORLD 合成端的效果与 24 对盲听页。

```powershell
$env:PYTHONPATH = 'D:\ZaWu\PyBotTTS\.venvs\pybot-eval-site;D:\ZaWu\PyBotTTS\.venvs\pybot-ruler-site'
$env:HF_HUB_OFFLINE = '1'
python -X utf8 -B -m tools.naturalness.v1_vocoder_audit run
python -X utf8 -B -m tools.naturalness.v1_vocoder_audit listen --html ..\Downloads\PyBotTTS-V1-Vocoder.html
python -X utf8 -B -m tools.naturalness.v1_vocoder_audit import ..\Downloads\v1_vocoder_answers.json
python -X utf8 -B -m tools.naturalness.v1_vocoder_audit report
```

结论见 [docs/v1-vocoder-audit.md](../../docs/v1-vocoder-audit.md)；单元测试：`python -B -m pytest tools/naturalness/test_v1_vocoder_audit.py -q -p no:cacheprovider`。

复用 V1 现有音频的 V1b 28 对确认盲听（每组覆盖 8 句、重复题严格排在原题之后）：

```powershell
python -X utf8 -B -m tools.naturalness.v1b_confirm listen --html ..\Downloads\PyBotTTS-V1b-Confirm.html
python -X utf8 -B -m tools.naturalness.v1b_confirm import ..\Downloads\v1b_confirm_answers.json
python -X utf8 -B -m tools.naturalness.v1b_confirm report
```

单元测试：`python -B -m pytest tools/naturalness/test_v1b_confirm.py -q -p no:cacheprovider`。

## V2 清洁声源消融

将 `pybot_c0_clean_src` 中捆绑的 4 个合成器开关拆开做单因子消融（`c0_no_lf`、`c0_no_disp`、`c0_no_apmod`、`c0_no_jitshim`），并检验 Stage 10 文本直出启用清洁声源（`stage10_clean_src` vs `baseline`）的效果与 45 对盲听页。

```powershell
$env:PYTHONPATH = 'D:\ZaWu\PyBotTTS\.venvs\pybot-eval-site;D:\ZaWu\PyBotTTS\.venvs\pybot-ruler-site'
$env:HF_HUB_OFFLINE = '1'
python -X utf8 -B -m tools.naturalness.v2_clean_src_ablation run
python -X utf8 -B -m tools.naturalness.v2_clean_src_ablation listen --html ..\Downloads\PyBotTTS-V2-CleanSrc.html
python -X utf8 -B -m tools.naturalness.v2_clean_src_ablation import ..\Downloads\v2_clean_src_answers.json
python -X utf8 -B -m tools.naturalness.v2_clean_src_ablation report
```

结论见 [docs/v2-clean-src-ablation.md](../../docs/v2-clean-src-ablation.md)；单元测试：`python -B -m pytest tools/naturalness/test_v2_clean_src_ablation.py -q -p no:cacheprovider`。

## B1 控制侧区域与声源定位

在 8 句 `m17_vowel_trajectory/reference_control` 探针上拆解 `vowels` / `sonorants` / `obstruents` / `boundaries` / `voiced_frames` 包络交换与 `src_f0_only` / `src_voicing_only` 声源拆分，并统计同钟 `clock` 相对 `ref` 的逐区域控制误差：

```powershell
$env:PYTHONPATH = 'D:\ZaWu\PyBotTTS\.venvs\pybot-eval-site;D:\ZaWu\PyBotTTS\.venvs\pybot-ruler-site'
$env:HF_HUB_OFFLINE = '1'
python -X utf8 -B -m tools.naturalness.b1_control_localize
```

结论见 [docs/b1-control-localize.md](../../docs/b1-control-localize.md)；单元测试：`python -B -m pytest tools/naturalness/test_b1_control_localize.py -q -p no:cacheprovider`。

复用 B1 / R2 现有音频的 B2a 28 对声源三因子拆解盲听：

```powershell
python -X utf8 -B -m tools.naturalness.b2a_source_listen listen --html ..\Downloads\PyBotTTS-B2a-Source.html
python -X utf8 -B -m tools.naturalness.b2a_source_listen import ..\Downloads\b2a_source_answers.json
python -X utf8 -B -m tools.naturalness.b2a_source_listen report
```

单元测试：`python -B -m pytest tools/naturalness/test_b2a_source_listen.py -q -p no:cacheprovider`。

## B2b 全语音 10-bin 耦合包络预测器

在 `2,647` 条 Stage 10 训练语音上提取全语音 `10 × 64` 耦合倒谱目标，并拟合评测 4 组纯 DSP 10-bin 预测器（同钟 `refclock` 客观误差 + 纯文本端到端 TTS）：

```powershell
$env:PYTHONPATH = 'D:\ZaWu\PyBotTTS\.venvs\pybot-eval-site;D:\ZaWu\PyBotTTS\.venvs\pybot-ruler-site'
$env:HF_HUB_OFFLINE = '1'
python -X utf8 -B -m tools.naturalness.b2b_env10 extract --workers 12
python -X utf8 -B -m tools.naturalness.b2b_env10 eval
```

结论见 [docs/b2b-env10.md](../../docs/b2b-env10.md)；单元测试：`python -B -m pytest tools/naturalness/test_b2b_env10.py -q -p no:cacheprovider`。

正式 20 句冻结留出集盲听门禁（`b2b_high_resid` vs `baseline`，结果见 [docs/b2b-env10.md](../../docs/b2b-env10.md)）：

```powershell
python -X utf8 -B -m tools.naturalness.b2b_gate20 run
python -X utf8 -B -m tools.naturalness.b2b_gate20 listen --html ..\Downloads\PyBotTTS-B2b-Gate20.html
python -X utf8 -B -m tools.naturalness.b2b_gate20 import ..\Downloads\b2b_gate20_answers.json
python -X utf8 -B -m tools.naturalness.b2b_gate20 report
```

单元测试：`python -B -m pytest tools/naturalness/test_b2b_gate20.py -q -p no:cacheprovider`。
