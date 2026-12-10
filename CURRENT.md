# PyBot-TTS 当前生产与研究结构说明

本文档说明仓库当前**实际在线运行路径**、**CLI / 独立 API**、**历史依赖边界**以及**研究脚本保留原地的原因**（基于 AST 导入图与源码核实）。

## 1. 生产路径：WebUI（`webui.py` → `pybot_webui/engine.py`）

WebUI 支持两条零神经权重（`0.0 MB` ML）合成引擎路径（由 `VoiceParams.engine_mode` 切换）：

- **默认 `engine_mode="studio"`（向后兼容不变）**：采用 **Stage 7 中文 + Stage 10 英文 + Stage 14C 零样本克隆**：
  - **中文声学底座**：优先加载 `exp_20_pybot_larynx/acoustics/knowledge_stage7.npz`（回退顺序 Stage 5 → Stage 2）与 `exp_20_pybot_larynx/frontend/prosody_s7_tables.npz`；若存在男声库则同时加载可选男声底座 `knowledge_stage7_male.npz`、`frontend/prosody_s7_male_tables.npz` 与 `clone/base_speaker_profile_male.json`（缺失时自动跳过）。
  - **英文声学底座**：`exp_20_pybot_larynx/crossling/knowledge_en_stage10.npz`、`prosody_en_stage10.npz`、`en_articulation_table.npz`、`en_donor_basis.npz`。
  - **声带渲染与克隆**：`larynx/synth_v2.py`（`dynamic_coherent`）与 `clone/adapter.py` / `clone/profile.py`；加载 `clone/base_speaker_profile.json`、`crossling_data/en_source_profile.json` 及 `legacy/exp_v15_bznsyp_tts/bznsyp_speaker_assets.npz`（`8.63 MB`，`allow_pickle=False`，经 `load_speaker_assets_v15` 优先加载；原 `bznsyp_speaker_assets.pkl` 仅作为缺失 `.npz` 时的向后兼容回退保留在磁盘，运行时零 `pickle` 依赖）。
- **多语种 `engine_mode="multilingual_s13"`（已接入 M5–M13 零权重全栈）**：调用 `synthesize_multilingual_native`，默认策略严格保持 `0.0 MB` ML、且 `JA`/`KO` 较 M8/M9 完全冻结（`0/200` WAV 差异）：
  - `quality_tier`（默认 `"realtime"`，可选 `"hq"`）：`"realtime"` 执行低延迟 P3c/M7 推理（与 M7 位一致）；`"hq"` 启用 M8 目标感知束搜索 DP（`knowledge_ipa_native.py`）、`hq_refine.refine_hq_control` 以及纯 DSP 容量缩放场——当 `hq_packs/local_experts_zhen_200spk.npz`（`1.72 MB`、`280` 非锁定 ZH+EN 说话人 × `24` 局部分段闭式岭专家，`allow_pickle=False`）存在时，`zh`/`en` 自动启用 M12 `PiecewiseTimbreExperts.predict_contrastive`，缺失或 `ja`/`ko` 回退 `ScaledTimbreField`（`scaled_timbre_field_m8_n30.npz`）。
  - `base_voice_policy`（默认 `"auto"`）：`"auto"` 在 `sf_female_s15` 与 `male_s16` 两套清晰主声库间做纯 DSP 路由（确保 M6/M9/M12 默认零回归）；另提供 opt-in `base_policy="auto_multiregister"`（及显式 `"bass" | "baritone" | "alto" | "bright"`）按需启用 `hq_packs/` 中的 Stage 17 四音区 ZH+EN 声库（`zhen_male_{bass,baritone}`, `zhen_female_{alto,bright}`），`ja`/`ko` 始终隔离在 `sf`/`male`。
  - `habit_imitation_strength`（默认 `0.35`，范围 `[0.0, 1.0]`）：透传至 `habit_strength`，调节 `clone/speaking_habit.py`（`SpeakingHabitProfile`）从目标参考抽取的说话习惯迁移强度；`renderer.py` 另提供 opt-in `deep_habit: bool = False`（默认关闭，开启后在 `zh`/`en` 启用 M13 10 分位 F0 CDF、响音/阻塞音时长弹性与动态声门/送气模仿）。
- **本地克隆档案与外部对标工具链**：`pybot_webui/clone_profiles/*.json` 与 `<stem>_pool.npz`（仅本地，已 `.gitignore`）。`engine.py` 中自动磁盘中文输出校准（`ZhOutputCalibrator`）当前默认关闭，仅显式传入时启用。独立离线外部标尺对标脚本位于 `tools/cloud/`（Kaggle 数据打包与 T4/CPU 云端脚本）与 `tools/bench_external/`（离线裁判评分与无剧透盲听构建，`tools/` 严禁被运行时导入）。
- **自然度量尺门禁（RULER-R1）**：7 把自动量尺均未通过 C1–C4，新的自然度实验按 [docs/ruler-r1.md](docs/ruler-r1.md) 启用 **20 对盲听 A/B（≥ 15/20 胜）** 为正式门禁；UTMOS22 仅作粗粒度退化参考，Mel-LSD 只衡量原句还原。

## 2. 英文个人档案 CLI（`english_voice.py`）

- 提供 `enroll` / `render` 子命令，复用 `LarynxStudioEngine` 合成英文参考帧并拟合个人校准模型，统一使用正式库 `clone/arctic_spectral_calibration.py` 与 `clone/calibration_utils.py`（已与 `probe_*` / `verify_*` 研究脚本完全解耦）。

## 3. 多语种统一 IPA 管线（`exp_20_pybot_larynx/multilingual/` + `clone/`）

- **主入口**：`synthesize_multilingual_native`（`exp_20_pybot_larynx/multilingual/renderer.py`），统一路由 `zh` / `en` / `ja` / `ko` 四语种前端、`zh/en/ja/ko` 无缝切换（`SeamParams`）、`hq_packs/` 可选包，以及 opt-in `deep_habit` / `auto_multiregister`。
- **双基底四语种原生声库 + 可选 Stage 17 四音区包（`allow_pickle=False`、`0.0 MB` ML）**：
  - **女声 Stage 15 底座**：`knowledge_sf_native_stage15_ko.npz`（`56.03 MiB`，基于 SF 女声扩充日/韩原生对齐 token，配套 `sf_s13_{zh,en,ja,ko}_{profile.json,pool.npz}` 与 `prosody_{ja,ko}_tables.npz`）。
  - **男声 Stage 16 底座**：`knowledge_male_native_stage16.npz`（`53.85 MiB`，锚点 `SSB1863` 基频 `141.90 Hz`，含 `226,657` 条对齐 token：`zh=100,252`, `en=44,000`, `ja=40,405`, `ko=42,000`；配套 `male_s16_{zh,en,ja,ko}_{profile.json,pool.npz}`）。
  - **多基底路由器**：`exp_20_pybot_larynx/multilingual/base_selector.py`（`MultilingualBaseRouter`，`include_hq_packs=False` 默认严格守住 `sf`/`male`；显式 `auto_multiregister` 或单音区别名按需路由至 `hq_packs/knowledge_zhen_*_stage17.npz`）。
  - **Stage 17 四音区构建与 300+ 说话人抓取**：`exp_20_pybot_larynx/multilingual/build_zhen_multiregister_bases.py`、`fetch_multispk_scaling_corpora.py`（支持 `AISHELL-3` / `VCTK` / `LibriTTS-R` / `JVS` / `Zeroth-Korean train`，严格零泄漏过滤）。
- **零样本克隆与 M5–M13 音色增强模块（`exp_20_pybot_larynx/clone/`）**：
  - `xling_profile.py`：默认 `DEFAULT_XLING_CLONE_CONFIG`（`P3c` Split-Band Mel-CORAL OT）；并保留 opt-in `gmm_ot.py`（`ArticulatoryGMMOT`）与 `multilingual/vowel_hiatus.py`（元音接缝保护，默认关闭）。
  - `speaking_habit.py`：`SpeakingHabitProfile`（`v=2` `< 250 B` 紧凑序列化，兼容 `v=1` 档案；默认保留 M7 行为，opt-in `deep_mode=True` 启用 10 分位 F0 CDF、响音/阻塞音时长弹性、`syllable_npvi` 对比与动态声门/送气目标）。
  - `local_expert_field.py` + `hq_packs/local_experts_zhen_200spk.npz`（**M12 默认 `hq` ZH+EN 音色场**）：`280` 位非锁定 ZH+EN 说话人（`aishell3=141`, `vctk=108`, `libritts_r=31`）× `24` 音素/调音状态闭式岭回归专家（`1.72 MB`, `allow_pickle=False`）+ 同音区 `K=12` 对比残差（联合放开清浊清晰度护栏 `Mel[1..7]` + `[8..23]`）。缺失或 `ja`/`ko` 时回退 `scaled_timbre_field.py`（`scaled_timbre_field_m8_n30.npz`，`436.2 KB`）。
  - `hq_refine.py`：`refine_hq_control` 在 `quality_tier="hq"` 下提供闭环 `Mel[1..7]` 清晰度飘移钳位、`2.5–5 kHz` 反蜂鸣 BAP 下限、`en/ja/ko` `F0` 斜率限幅与逐帧线性功率守恒护栏。
  - **基准对标报告与盲听记录**：[docs/zh-en-ceiling-and-tts-benchmark.md](docs/zh-en-ceiling-and-tts-benchmark.md) 与 [docs/xling-ja-progress.md](docs/xling-ja-progress.md)（含 `voice-cue-19` 至 `voice-cue-22` 盲听入口索引）。
  - **Stage P4 / P5 纯英底座与 Stage P7 零权重中文声音克隆（已合入生产）**：
    - `exp_20_pybot_larynx/multilingual/knowledge_{male,sf}_en_p4.npz`：当路由判定为纯英文且未指定多声区包时自动接管英文合成（`0` 回退）。
    - **Stage P8 零权重中文克隆默认方案（`p8_full`）**（`exp_20_pybot_larynx/clone/zh_p8_runtime.py`，`0.0 MB` ML 权重、`allow_pickle=False`）：在 Stage P7 底座与三原型路由之上，整合**双带解耦声道转换**（`80 Hz–2.1 kHz` 发音保护 + `2.2–7.8 kHz` 高频声道几何解锁）+ **按声区自适应方差恢复**（男声 `var_w=0.55` / 女声 `var_w=0.25`）+ **零文本声调保序韵律迁移**（10 分位 F0 CDF + 声调拓扑保护）+ **深男声 `< 122 Hz` 防掉音保护**（脉冲间谷值缓冲与目标相干相位混合）；设为推荐默认 `zh_p7_preset="p8_full"`，同时保留 `clean_traj`、`natural_smooth_aw`、`manifold_traj` 与 `off` 预设供切换。
    - **Track X1（Stage P8 中英混读零权重克隆桥接）**（`exp_20_pybot_larynx/clone/zh_p8_xling_bridge.py` + `exp_20_pybot_larynx/multilingual/renderer.py`）：在 `zh_p7_preset="p8_full"` 下对 `zh+en` 混读启用同域双语 P8 转换——跨性别/男声中文段走 Track 8A（同性别 `female_sf` 保留 P3c `< 2.1 kHz` 中文音色），英文段保留 `< 2.1 kHz` F1/F2 发音清晰度并对齐 `>= 2.35 kHz` 说话人几何特征与 `>= 1.8 kHz` LTAS，配合 `10–15 ms` 有声接缝平滑、`|\Delta F0|` 与 `|\Delta AW|` 对齐以及 Track 3C/8C 声门与目标相干相位（纯中文、纯英文、日/韩语及非 `p8_full` 预设严格隔离；24 句评测 `mean sim_target 0.4477 -> 0.5062`、`sim(ZH,EN) 0.4357 -> 0.4866`、`|\Delta AW| 1.42 -> 0.53 dB`、`|\Delta F0| 0.54 -> 0.13 st`、`drop18 51 -> 0`）。
    - `exp_20_pybot_larynx/clone/zh_p7_runtime.py` + `exp_20_pybot_larynx/multilingual/zh_p7/`（`allow_pickle=False`、`0.0 MB` ML 权重）：在 `multilingual_s13` 引擎下对纯中文零样本克隆（且目标档案已完成 `<profile_id>_p7.npz` 注册、未启用 M11 多声区包）启用 **Track 3B 三原型路由**（`studio_zh_male_500`、`f5_zh_male_v2_500`、`f5_zh_female_500`）+ **Track 3A 跨音素线性先验 / `LPC-48 + cep64 + Monge-OT` / 清辅音轨迹**（`clean_traj` / `natural_smooth_aw` / `manifold_traj`）+ **Track 3C 动态声门 / A 计权音节响度稳定 / `soft_limit_crest`**；纯英/日/韩/中英混读及旧档案完全隔离不变。

## 4. 研究脚本与正式库解耦状态

已将原现役代码（`english_voice.py`、`clone/zh_output_calibration.py`、`clone/bilingual_id_common.py`、`clone/prosody_style.py`、`clone/unit_selection.py`）对 `probe_*` / `verify_*` 的全部运行期引用抽离至正式库模块 `exp_20_pybot_larynx/clone/calibration_utils.py`（由 `exp_20_pybot_larynx/tests/test_c5_runtime_decoupling.py` 做 AST 闭环零 `probe_*`/`verify_*` 导入与数值等价守护）。原冻结研究脚本按 §6 保持原地不动。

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

仓库已配置 GitHub Actions CI（`.github/workflows/ci.yml`，`ubuntu-latest`，Python 3.11），在全新克隆环境下自动运行 `test_runtime_has_no_neural_imports.py`（含 AST 纯 DSP / 零活跃 `pickle` 守卫与 `bznsyp_speaker_assets.npz` vs `.pkl` 等价性校验）、`test_zh_p7_integration.py`、`test_zh_p8_integration.py`、`test_zh_p8_xling_bridge.py`、`test_multilingual_clone_toggles.py`、`test_p3_timbre_ceiling.py` 与 `pybot_webui/test_webui.py`。

```bash
python -B -m pytest exp_20_pybot_larynx/tests exp_20_pybot_larynx/test_exp20.py pybot_webui/test_webui.py -q -p no:cacheprovider
```

- `TestWebUIHttpAPI.test_end_to_end_http_workflow` 需要绑定并访问 `127.0.0.1` 本地端口；在禁止回环套接字的受限沙箱中会报 `WinError 10013`（在允许本地端口的本机环境可正常通过）。
- 部分测试含 CPU RTF 门槛（如 `test_stage10_bilingual` 要求中位 `RTF <= 0.06`、`test_larynx_kernel` 要求 `< 0.065`），结果受机器负载影响。
