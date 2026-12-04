# PyBot-TTS 当前生产与研究结构说明

本文档说明仓库当前**实际在线运行路径**、**CLI / 独立 API**、**历史依赖边界**以及**研究脚本保留原地的原因**（基于 AST 导入图与源码核实）。

## 1. 生产路径：WebUI（`webui.py` → `pybot_webui/engine.py`）

WebUI 支持两条零神经权重（`0.0 MB` ML）合成引擎路径（由 `VoiceParams.engine_mode` 切换）：

- **默认 `engine_mode="studio"`（向后兼容不变）**：采用 **Stage 7 中文 + Stage 10 英文 + Stage 14C 零样本克隆**：
  - **中文声学底座**：优先加载 `exp_20_pybot_larynx/acoustics/knowledge_stage7.npz`（回退顺序 Stage 5 → Stage 2）与 `exp_20_pybot_larynx/frontend/prosody_s7_tables.npz`；若存在男声库则同时加载可选男声底座 `knowledge_stage7_male.npz`、`frontend/prosody_s7_male_tables.npz` 与 `clone/base_speaker_profile_male.json`（缺失时自动跳过）。
  - **英文声学底座**：`exp_20_pybot_larynx/crossling/knowledge_en_stage10.npz`、`prosody_en_stage10.npz`、`en_articulation_table.npz`、`en_donor_basis.npz`。
  - **声带渲染与克隆**：`larynx/synth_v2.py`（`dynamic_coherent`）与 `clone/adapter.py` / `clone/profile.py`；加载 `clone/base_speaker_profile.json`、`crossling_data/en_source_profile.json` 及 `legacy/exp_v15_bznsyp_tts/bznsyp_speaker_assets.pkl`（经 `load_speaker_assets_v15`）。
- **多语种 `engine_mode="multilingual_s13"`（已接入 M5–M9 全栈）**：调用 `synthesize_multilingual_native`，暴露三个 WebUI 参数（`pybot_webui/presets.py` → `pybot_webui/engine.py` → `pybot_webui/static/index.html`）：
  - `quality_tier`（默认 `"realtime"`，可选 `"hq"`）：`"realtime"` 执行低延迟 P3c/M7 推理（与 M7 位一致）；`"hq"` 启用 M8 目标感知束搜索 DP（`knowledge_ipa_native.py`）、`ScaledTimbreField.predict_contrastive` 与闭环 `hq_refine.refine_hq_control`，并将实际应用的 `base_id` / `quality_tier` 写入 `ClipRecord`。
  - `base_voice_policy`（默认 `"auto"`，可选 `"female_sf"` / `"male_s16"`）：映射为 `base_policy`（`"auto"` / `"sf"` / `"male"`），由 `multilingual/base_selector.py`（`MultilingualBaseRouter`）按纯 DSP 声学特征路由至 Stage 15 女声或 Stage 16 男声四语种声库。
  - `habit_imitation_strength`（默认 `0.35`，范围 `[0.0, 1.0]`）：透传至 `habit_strength`，调节 `clone/speaking_habit.py`（`SpeakingHabitProfile`）从目标参考抽取的说话习惯迁移强度。
- **本地克隆档案**：`pybot_webui/clone_profiles/*.json` 与 `<stem>_pool.npz`（仅本地，已 `.gitignore`）。`engine.py` 中自动磁盘中文输出校准（`ZhOutputCalibrator`）当前默认关闭，仅显式传入时启用。

## 2. 英文个人档案 CLI（`english_voice.py`）

- 提供 `enroll` / `render` 子命令，复用 `LarynxStudioEngine` 合成英文参考帧并拟合个人校准模型，当前仍直接依赖 `clone/probe_arctic_text_calibration.py` 的 `build_model` 与 `clone/verify_clone_melcd.py` 的 `_rms_norm`。

## 3. 多语种统一 IPA 管线（`exp_20_pybot_larynx/multilingual/` + `clone/`）

- **主入口**：`synthesize_multilingual_native`（`exp_20_pybot_larynx/multilingual/renderer.py`），统一路由 `zh` / `en` / `ja` / `ko` 四语种前端与 `zh/en/ja/ko` 无缝切换（`SeamParams` 语段电平均衡与边界过渡）。
- **双基底四语种原生声库（`allow_pickle=False`、`0.0 MB` ML）**：
  - **女声 Stage 15 底座**：`knowledge_sf_native_stage15_ko.npz`（`56.03 MiB`，基于 SF 女声扩充日/韩原生对齐 token，配套 `sf_s13_{zh,en,ja,ko}_{profile.json,pool.npz}` 与 `prosody_{ja,ko}_tables.npz`）。
  - **男声 Stage 16 底座**：`knowledge_male_native_stage16.npz`（`53.85 MiB`，锚点 `SSB1863` 基频 `141.90 Hz`，含 `226,657` 条对齐 token：`zh=100,252`, `en=44,000`, `ja=40,405`, `ko=42,000`；配套 `male_s16_{zh,en,ja,ko}_{profile.json,pool.npz}`）。
  - **多基底路由器**：`exp_20_pybot_larynx/multilingual/base_selector.py`（`MultilingualBaseRouter`，纯 DSP 特征 `(log_F0, F1-F3, chest_band_rel_8, Mel-DCT[1..12])` 支持 `sf` / `male` / `auto` 及 N-base 扩展）。
- **零样本克隆与 M5–M9 音色增强模块（`exp_20_pybot_larynx/clone/`）**：
  - `xling_profile.py`：默认 `DEFAULT_XLING_CLONE_CONFIG`（`P3c` Split-Band Mel-CORAL OT）；并保留 opt-in `gmm_ot.py`（`ArticulatoryGMMOT`）与 `multilingual/vowel_hiatus.py`（元音接缝保护，默认关闭）。
  - `speaking_habit.py`：`SpeakingHabitProfile`（从参考音频抽取停顿比例、语速、`F0` 倾斜/微韵律动态与强度耦合，紧凑序列化进 `VoiceCloneProfile`）。
  - `scaled_timbre_field.py` + `scaled_timbre_field_m8_n30.npz`（`436.2 KB`，`30` 非锁定说话人、`32` 声学状态、`48` 维固定种子 `RFF` + 局部 `K=8` 近邻对比残差）：经 `load_default_scaled_timbre_field()` 自动优先加载可选 Stage-2 外部百人包 `exp_20_pybot_larynx/multilingual/hq_packs/scaled_timbre_field_hq.npz`（已 `.gitignore`），缺失时回退内建 `scaled_timbre_field_m8_n30.npz`。
  - `hq_refine.py`：`refine_hq_control` 在 `quality_tier="hq"` 下提供闭环 `Mel[1..7]` 清晰度飘移钳位、`2.5–5 kHz` 反蜂鸣 BAP 下限、`en/ja/ko` `F0` 斜率限幅与逐帧线性功率守恒护栏。
  - **可选 Stage-2 百人扩展构建器**：`exp_20_pybot_larynx/multilingual/fetch_multispk_scaling_corpora.py` 支持拉取 `VCTK` / `AISHELL-3` / `JVS` / `Zeroth-Korean train`（严格过滤锁定评估说话人与句段）并产出 `hq_packs/scaled_timbre_field_hq.npz`。

## 4. 生产代码依赖的研究脚本（已知技术债）

AST 闭环中以下 `probe_` / `verify_` / `arctic_` 模块被现役代码引用（尚未抽离为正式库模块）：

- `clone/arctic_spectral_calibration.py` ← `english_voice.py`、`clone/zh_output_calibration.py`
- `clone/probe_arctic_text_calibration.py` ← `english_voice.py`、`clone/zh_output_calibration.py`（函数内惰性导入）
- `clone/probe_english_envelope.py`、`clone/probe_studio_en_base_floor.py` ← `clone/zh_output_calibration.py`（函数内惰性导入，拟合阶段使用）
- `clone/probe_c0_vowel_controls.py`、`clone/probe_english_frication.py`、`clone/probe_english_vowel_rules.py` ← 上述英文校准 probe 传递引用
- `clone/verify_clone_melcd.py` ← `english_voice.py`、`clone/bilingual_id_common.py`、`clone/prosody_style.py`、`clone/unit_selection.py`、`clone/zh_output_calibration.py`（函数内）
- `clone/verify_clone_forensics.py`、`clone/verify_studio_pairs.py` ← `probe_*` 传递引用

**构建期 / 惰性依赖（非在线合成热路径）**：`rules/prosodic_energy.py` 仅在离线挖掘表函数内导入 `acoustics/build_stage5_knowledge.py`，进而静态传递到 `build_stage2_knowledge.py`、`build_knowledge.py` 与 `stage0_probe.py`。在线推理不会触发该链路。

## 5. `legacy/` 是运行时依赖

现役非 legacy 代码直接导入了多个 `legacy/` 模块（通过 `exp_20_pybot_larynx/__init__.py`、`webui.py` 等向 `sys.path` 注入 `legacy/`），并由它们继续传递引用其余 `legacy/` 包：

- `exp_v15_bznsyp_tts`（`index_bznsyp_v15`、`eval_v15`）
- `exp_v14_fluent_zh_tts`（`eval_v14`、`prosody_v14`）
- `exp_v13_utau_ceiling`（`sandhi_v13`）
- `exp_v12_natural_vocoder`（`v12_bank`、`vocoder_v12`）
- `exp_v10_g2p_and_align`（`g2p_audit_and_fix`）
- `exp_v9_clarity_pro`（`hnm_v9`）、`exp_v9_timbre_v3`（`eq_decoupler`、`timbre_cloner_v3`）、`exp_v9_eval`（`v9_metrics`）
- `exp_v6_crossling_dsp`（`arbiter`、`hnm_synth`、`ipa_acoustics`、`speaker_profile`）、`exp_v6_vocoder`（`cloner`、`vocoder`）
- `exp_v5_arch`（`crossling_frontend`）、`exp_v5_eval`（`metrics`）

## 6. 研究脚本分布与冻结原因

未进入上述入口闭环的非测试研究/构建脚本分布（不含 `legacy/`、`tests/`）：

- `exp_20_pybot_larynx/` 根目录：`13` 个（`verify_stage*`、`verify_swarm.py`、`extract_stage12_ascend_phone_reference.py`）
- `exp_20_pybot_larynx/acoustics/`：`6` 个（各阶段知识库 `build_*`）
- `exp_20_pybot_larynx/clone/`：`173` 个（`probe_*`、`build_*`、A/B 评测与重做脚本）
- `exp_20_pybot_larynx/crossling/`：`12` 个、`frontend/`：`2` 个、`multilingual/`：`2` 个、`expressive/`：`1` 个

**请勿移动、改名或随意修改这些研究脚本**：大量 `clone/` 脚本对自身源码做 `sha256` 校验以锁定冻结评测协议（如 `Path(__file__).read_bytes()`、`assert sha256(predictor.__file__) == protocol[...]`），依赖 `Path(__file__).parents[...]` 相对路径定位仓库数据，且 `docs/` 中的实验复算命令直接使用 `python -m exp_20_pybot_larynx.clone.probe_*`。

## 7. 仓库内无法直接复现的部分

- **缺失 `exp_19b_speech_reverse/rz.py`**：该外部前置模块不在仓库内，导致 `stage0_probe.py`、`verify_stage2/3/4/5/7.py`、`verify_swarm.py`、`acoustics/build_full_knowledge.py`、`build_stage2_knowledge.py`、`build_stage5_knowledge.py`、`frontend/build_prosody_stage5.py` 无法运行；`exp_20_pybot_larynx/test_exp20.py` 在缺失该文件时会自动跳过。
- **被 `.gitignore` 排除的本地大数据**：`legacy/exp_v15_bznsyp_tts/` 下的 `bznsyp_data/`、`bznsyp_index_v15.pkl` 等原始数据；`exp_20_pybot_larynx/crossling_data/` 下的 `ljspeech_raw/`、`sf_bilingual/`、`zh_*` 与 `*.pkl` 原始语料缓存；`pybot_webui/clone_profiles/` 个人克隆档案。

## 8. 测试与验证

```bash
D:\Anaconda\python.exe -B -m pytest exp_20_pybot_larynx/tests exp_20_pybot_larynx/test_exp20.py pybot_webui/test_webui.py -q -p no:cacheprovider
```

- `TestWebUIHttpAPI.test_end_to_end_http_workflow` 需要绑定并访问 `127.0.0.1` 本地端口；在禁止回环套接字的受限沙箱中会报 `WinError 10013`（在允许本地端口的本机环境可正常通过）。
- 部分测试含 CPU RTF 门槛（如 `test_stage10_bilingual` 要求中位 `RTF <= 0.06`、`test_larynx_kernel` 要求 `< 0.065`），结果受机器负载影响。
