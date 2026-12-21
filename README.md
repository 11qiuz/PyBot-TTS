# PyBot-TTS (PyBot-Larynx)

**Windows 64 位免安装版**　[下载 P8 试读包](https://github.com/11qiuz/PyBot-TTS/releases/download/v2026.12.18/PyBot-TTS-P8-Windows-x64.zip) · [发行页与校验文件](https://github.com/11qiuz/PyBot-TTS/releases/tag/v2026.12.18) · [使用与离线打包](portable/README.md)

完整解压后双击 `Start.cmd`，在本机网页上点「合成语音」。支持内置男女声和自有 WAV 建声。音频和参数记录保存在包内 `output` 文件夹。运行时无需另装 Python 或联网。GitHub 自动生成的 Source code 压缩档只提供源码。

**2026-12-17 · 研究进展**　[三声线与 F5-TTS 对照](docs/similarity_study/README.md) · [清浊交界与频谱变化](docs/timing_study/physical.md) · [研究索引与运行边界](docs/research.md)

## 我该从哪里开始？

| 想做什么 | 入口与状态 |
|---|---|
| 试用已有 WebUI | [旧版 WebUI / P8 启动说明](#legacy-webui)。需要 Python 和依赖；不会启动 W79d。 |
| 上传自己的参考音频，用 W79d 合成新句 | [普通话克隆研究入口](clone_quickstart/README.md)。仓库有入口代码，不含完整声学轨迹、匹配短语表和同级发声依赖；仅克隆仓库不能用。 |
| 阅读公开研究进展 | [W80–W85b 字音与字调](docs/coda_study/README.md) · [三声线评测](docs/similarity_study/README.md)。这些结果不代表旧版 WebUI 已升级。 |
| 下载解压即用的 Windows 便携包 | **尚未发布。** 通过干净 Windows 的实际合成验证，并确认运行资源可再分发后，成品才会单独放在 [Releases](https://github.com/11qiuz/PyBot-TTS/releases)。自动生成的 `Source code (zip)` 只是源码。 |

原始录音、离线试听包、评分模型和实验缓存不随仓库发布。零神经网络权重不等于零运行资源。

| 研究入口 | 相关资料 |
|---|---|
| [普通话 R5.2](run_r52.cmd) | [试读说明](tools/naturalness/cyber_r52/README.md) · [162 句评测](docs/gates/cyber_r52/README.md) · [复现步骤](docs/cyber_r52_handoff_20261215.md) |
| [普通话 R5.1](run_r5.cmd) 和 [R4](run_r4.cmd) | [R5.1 同文比较](docs/gates/cyber_r5/README.md) · [R4 对照](docs/gates/cyber_r4/README.md) |
| 纯参数合成 | [历史实验与 C0](docs/c0_dynamics/README.md) · [周期内变化预测](docs/c0_prediction/README.md) · [声源与跨带联动](docs/c0_solver/README.md) |
| 字音、声线和发声时机 | [W80–W85b](docs/coda_study/README.md) · [SV1–SV9](docs/similarity_study/README.md) · [SV10](docs/timing_study/README.md) |

**零神经网络权重（`0.0 MB` ML 权重）**、纯信号物理与显式声学规则驱动的 **24 kHz** 语音合成与零样本声音克隆引擎。支持 **普通话（`zh`）**、**英语（`en`）**、**中英混读**、**日语（`ja`）**、**韩语（`ko`）**、**情绪演绎与副语言标签**，以及基于物理声道先验的 **Stage P8 / P7 零权重声音克隆**。

> - 架构演进与早期拼接实验回顾：[docs/architecture-and-history.md](docs/architecture-and-history.md)
> - 现役生产路径、研究脚本边界与冻结模块清单：[CURRENT.md](CURRENT.md)

---

## 核心特性

- **运行时零神经网络与全仓零 `pickle`（`0.0 MB` ML Weights, `allow_pickle=False`）**：
  - 推理侧零 `torch` / `onnxruntime` / `transformers` 等深度学习依赖，且全仓活跃推理路径零 `pickle` 依赖（由 AST 与运行期守卫 [test_runtime_has_no_neural_imports.py](exp_20_pybot_larynx/tests/test_runtime_has_no_neural_imports.py) 持续校验）。
  - 所有 Stage 13–16 多语种库、Stage P4/P5 纯英音库、Stage P7/P8 中文克隆底座及旧版 `studio` 声门相位资产（`legacy/exp_v15_bznsyp_tts/bznsyp_speaker_assets.npz`，`8.63 MB`）均为纯数值 NumPy 压缩档案（`allow_pickle=False`），搭配 **513-bin TrueHarmEnv 谐波包络** + **6 频带周期/非周期（BAP）`dynamic_coherent` 动态声门声码器**（`larynx_v2`）。
- **Stage P8 / P7 零权重高精度中文声音克隆（`exp_20_pybot_larynx/clone/zh_p8_runtime.py` & `zh_p7_runtime.py`）**：
  - **Stage P8 默认方案（`p8_full`，推荐默认）**：在 Stage P7 三原型路由与线性声道先验基础上，整合**双带解耦声道转换（`80 Hz–2.1 kHz` 发音保护 + `2.2–7.8 kHz` 高频音色解锁）**、**按声区自适应方差恢复（男声 `0.55` / 女声 `0.25`）**、**零文本声调保序韵律迁移（10 分位 F0 CDF + 声调拓扑保护）**与**深男声 `< 122 Hz` 防掉音保护（`drop18/drop24` 抑制与目标相干相位混合）**。
  - **Track X1（Stage P8 中英混读零权重克隆桥接，`exp_20_pybot_larynx/clone/zh_p8_xling_bridge.py`）**：在 `zh_p7_preset="p8_full"` 下对 `zh+en` 混读启用同域双语 P8 转换——跨性别/男声中文段走 Track 8A（同性别女声 `female_sf` 保留 P3c `< 2.1 kHz` 中文音色），英文段保留 `< 2.1 kHz` F1/F2 发音清晰度并对齐 `>= 2.35 kHz` 说话人几何特征与 `>= 1.8 kHz` LTAS，配合 `10–15 ms` 有声接缝平滑、`|\Delta F0|` 与 `|\Delta AW|` 对齐以及 Track 3C/8C 声门与目标相干相位（纯中文、纯英文、日/韩语及非 `p8_full` 预设严格隔离）。
  - **Track 3B 多原型智能路由**：按参考人声基频（F0）、F1–F3 共振峰与长期平均谱（LTAS），在 `studio_zh_male_500`（低沉男声）、`f5_zh_male_v2_500`（标准男声）与 `f5_zh_female_500`（女声）三套 `0.0 MB` 中文底座间自动匹配最近起点。
  - **保留 Stage P7 与传统克隆预设可按需切换**：除默认 `p8_full` 外，仍保留 `clean_traj`（P7.3.8 清晰轨迹）、`natural_smooth_aw`（P7.3.7 稳响度经典）、`manifold_traj`（P7.3.8 高音色流形）与 `off`（关闭 P7/P8，回退传统 Stage 13/16 克隆）。
  - 提取参考音频时自动生成零 `pickle` sidecar（`<profile_id>_p7.npz`，`allow_pickle=False`），JSON 档案仍保持轻量化（`< 16 KB`）。
- **Stage 13–16 原生多语种统一 IPA 架构（`exp_20_pybot_larynx/multilingual/`）**：
  - 在**单次跨语种 Viterbi DP** 中直接从统一 IPA 声库检索原生 token，零运行期跨说话人投影（`studio EN` 跨语种回退率为 `0`），配合 4 条通用 IPA 协同发音/阻滞音规则（`apply_multilingual_native_rules`）。
  - 女声 Stage 15（`knowledge_sf_native_stage15_ko.npz`，含 `zh/en/ja/ko`）+ 男声 Stage 16（`knowledge_male_native_stage16.npz`，含 `zh/en/ja/ko`），外加 **Stage P4/P5 纯英音优化底座**（`knowledge_male_en_p4.npz` / `knowledge_sf_en_p4.npz`，纯英文合成时自动路由、零回退）。
- **本地 WebUI 赛博声带工作台（`webui.py` / `pybot_webui/`）**：
  - 支持多句自动切分、单句/批量重生成、参考音频上传或麦克风录制即刻克隆、音高/语速/VTLN/气声/嘶哑/LSF-22 物理频谱合成器实时雕刻，以及 `[开心]`、`[激动]`、`[悲伤]`、`[耳语]`、`[笑]`、`[叹气]`、`[吸气]`、`[停顿0.5s]`、`*重点*` 等行内表现力标签。

---

## 核心实测指标

### 1. Stage 13 多语种双语基线

在 SF 六条双语测试句（`com_SF_ce996`–`ce1001`）与展示测试集上的客观指标（详见 [STAGE13_NATIVE_MULTILINGUAL_REPORT.md](exp_20_pybot_larynx/STAGE13_NATIVE_MULTILINGUAL_REPORT.md)）：

| 指标 | Stage 12（跨说话人投影） | **Stage 13（原生零投影）** |
|---|---:|---:|
| Held-out Mel-LSD 中位数（dB，越低越好） | `7.918` | **`7.111`** |
| Held-out HNR 中位数（dB，真人参考 `14.962`） | — | **`15.337`** |
| 纯英文 / 中英混读 / 纯中文 HNR 中位数（dB） | — | **`14.581` / `15.208` / `14.838`** |
| 运行期跨说话人投影次数 | `1–2` | **`0`**（可选单出口克隆为 `1`） |
| `en_studio` 跨语种回退次数 | — | **`0`** |
| 展示集合成速度（CPU 中位 RTF） | — | **`0.033`**（约 30x 实时速度） |

### 2. Stage P7 / P8 零权重中文声音克隆（Phase 3.8B 与 P8 v3 评测）

4 目标（`welt`、`ssb0073`、`sparkle`、`ssb0005`）`ZH_DEV10` 客观指标与 6 段长故事（`-20 dBFS`）实测：

| 方案（`0.0 MB` ML 权重） | 4 目标 `mean_sim` | 4 目标 `mean_cer` | `welt` 6 段故事 `sim_tgt` | `sparkle` 6 段故事 `sim_tgt` | 物理门禁（`Stage B 8/8` / `s-ʂ` / `loudness_ok` / `realism_ok`） |
|---|---:|---:|---:|---:|---|
| **`p8_v3_full`（`p8_full`，推荐默认）** | `0.4819` | **`0.1526`** | **`0.5896`**（`drop18=0, drop24=0`） | `0.6755` | **全部通过** |
| `p738_clean_traj`（`clean_traj`） | `0.4906` / `0.4885` | `0.1438` / `0.1659` | `0.5641` / `0.5592` | `0.6776` / `0.6732` | **全部通过** |
| `p737_clean_loud`（`natural_smooth_aw`） | `0.4866` | `0.1394` | `0.5562` | `0.6770` | **全部通过** |
| `p738_timbre_traj`（`manifold_traj`） | `0.4834` | `0.1836` | `0.6055` | **`0.6819`** | **全部通过** |

> 评测门禁：`Stage B 8/8` 音高/语速/克隆开关控制全部通过；三套底库平翘舌 `s - ʂ >= +1800 Hz` 全部通过；长句响度一致性与真实感物理审计全部 `True`（其中 `p8_v3_full` 将 `welt` 6 段故事掉音帧 `drop18` 从 `3` 降至 **`0`**、`drop24=0`，并在同套 P8 v3 口径下将 `mean_cer` 从 `p7_clean_traj` 的 `0.1659` 降至 **`0.1526`**）。
>
> **Track X1（Stage P8 中英混读零权重克隆桥接）24 句三目标实测**：对比传统 `off`（P3c 跨语种），`p8_full` 将 `mean sim_target` 从 `0.4477` 提升至 **`0.5062`**、中英跨语种音色一致性 `sim(ZH,EN)` 从 `0.4357` 提升至 **`0.4866`**，中英响度差 `|\Delta AW|` 从 `1.42` 降至 **`0.53 dB`**、基频差 `|\Delta F0|` 从 `0.54` 降至 **`0.13 st`**，且 `drop18` 从 `51` 降至 **`0`**。

---

<a name="legacy-webui"></a>

## 旧版 WebUI / P8：快速开始

### 1. 安装依赖

需要 **Python 3.10+**，核心推理仅依赖 `numpy` 与 `scipy`：

```bash
pip install -r requirements.txt
```

- 如需使用 **日语（`ja`）** 合成，需额外安装 `pyopenjtalk`（中文/英文/韩语/Stage P7 无需额外第三方重型依赖）。
- 仓库已直接追踪预构建纯 DSP 声库与底座文件（`allow_pickle=False`），`git clone` 后无需下载原始大型语料即可直接推理。

### 2. 启动 WebUI 工作台

Windows 一键启动（优先使用 `PYBOT_PYTHON` 环境变量指定的解释器，或自动查找本机 Anaconda / Python 3.10+）：

```bat
run_webui.cmd
```

跨平台命令行启动：

```bash
python webui.py --host 127.0.0.1 --port 7860
```

> **WebUI 克隆提示**：上传或录制 1–10 秒干净中文参考音频并点击提取后，选择该音色会自动切换至多语种引擎并启用 **P8 / P7 克隆模式**（推荐默认 `p8_full`，支持切换 `clean_traj` / `natural_smooth_aw` / `manifold_traj` / `off`）。

### 3. Python API 调用示例

#### (A) 多语种原生合成（Stage 13）

```python
from pathlib import Path
from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.multilingual import synthesize_multilingual_native
from pybot_webui.engine import encode_wav_bytes

wav, ctrl, meta = synthesize_multilingual_native(
    "今天用 PyBot 测试 this smooth cross lingual speech，表现非常自然。",
    seed=2026,
)
Path("out_stage13.wav").write_bytes(encode_wav_bytes(wav, sr=SR))
```

#### (B) 零权重声音克隆（Stage P8 / P7 + WebUI 引擎）

```python
from pathlib import Path
from pybot_webui.engine import LarynxStudioEngine

engine = LarynxStudioEngine()
engine.ensure_ready()

wav_bytes = Path("ref_target.wav").read_bytes()
prof = engine.extract_and_save_clone_profile("我的目标音色", [wav_bytes], save_to_disk=False)

rec = engine.synthesize_segment(
    "春风吹过湖面，岸边的柳树抽出嫩绿的新芽。",
    {
        "engine_mode": "multilingual_s13",
        "clone_profile_id": prof.profile_id,
        "imitation_strength": 0.90,
        "clone_f0": True,
        "clone_rate": False,
        "zh_p7_preset": "p8_full",  # 推荐默认; 可选: p8_full / clean_traj / natural_smooth_aw / manifold_traj / off
        "seed": 2026,
    },
)
Path("out_p8_clone.wav").write_bytes(rec.wav_bytes)
```

---

## 仓库目录结构

```text
PyBot-TTS/
├── webui.py                        # WebUI CLI 启动入口
├── run_webui.cmd                   # Windows 一键启动脚本
├── english_voice.py                # 英文个人发音/频谱校准 CLI
├── requirements.txt                # 核心依赖（numpy >= 1.24, scipy >= 1.11）
├── CURRENT.md                      # 现役生产路径、研究脚本与冻结边界说明
├── pybot_webui/                    # 零外部框架 WebUI（标准库 HTTP 服务、切句、预设、前端页面）
├── exp_20_pybot_larynx/            # 核心 PyBot-Larynx DSP 引擎
│   ├── acoustics/                  # Stage 7 中文本地声库与校准工具
│   ├── clone/                      # 零样本克隆（Stage P8 zh_p8_runtime、Track X1 zh_p8_xling_bridge、P7 zh_p7_runtime、V9/Xling、LSF/OT）
│   ├── crossling/                  # Stage 10-12 英文前端与声学底座
│   ├── expressive/                 # 情绪解析、副语言标签与物理张力控制
│   ├── larynx/                     # 物理电子声带声码器（synth_v2、LSF-22 音色合成器）
│   ├── multilingual/               # Stage 13-16 统一 IPA 多语种底座 + zh_p7/ 三原型资产
│   ├── frontend/, rules/, arbiter/ # 韵律规划、G2P 与显式声学规则引擎
│   └── tests/                      # 纯 DSP 守卫与集成回归测试
├── legacy/                         # 运行时依赖：v2-v15 基础前端/G2P/DSP 工具（按 sys.path 加载）
├── tools/                          # 离线评测、研究探测与外部指标打分脚本（运行时禁止导入）
└── docs/                           # 技术架构、自然度实验报告与评测说明
```

---

## 测试与验证

仓库已配置 GitHub Actions 持续集成（[.github/workflows/ci.yml](.github/workflows/ci.yml)，`ubuntu-latest` + Python 3.11），每次推送与 PR 会自动在全新克隆环境下运行以下无外部语料依赖的核心测试套件：

```bash
# 1. CI 全新克隆安全测试集（与 .github/workflows/ci.yml 同步）
python -B -m pytest exp_20_pybot_larynx/tests/test_runtime_has_no_neural_imports.py exp_20_pybot_larynx/tests/test_zh_p7_integration.py exp_20_pybot_larynx/tests/test_zh_p8_integration.py exp_20_pybot_larynx/tests/test_zh_p8_xling_bridge.py exp_20_pybot_larynx/tests/test_multilingual_clone_toggles.py exp_20_pybot_larynx/tests/test_p3_timbre_ceiling.py pybot_webui/test_webui.py -q -p no:cacheprovider

# 2. 多底库、P4/P5 纯英路由与声音源润色回归测试
python -B -m pytest exp_20_pybot_larynx/tests/test_male_en_p4_integration.py exp_20_pybot_larynx/tests/test_sf_en_p4_integration.py exp_20_pybot_larynx/tests/test_voice_source_polish.py exp_20_pybot_larynx/tests/test_m6_multibase.py exp_20_pybot_larynx/tests/test_m11_multiregister.py exp_20_pybot_larynx/tests/test_m13_deep_imitation.py -q -p no:cacheprovider
```

---

## 注意事项与已知限制（Cloning / Fresh-Clone Caveats）

1. **全新克隆环境下部分测试的外部依赖**：
   - `pybot_webui/test_webui.py`、`exp_20_pybot_larynx/tests/test_multilingual_clone_toggles.py`、`test_p3_timbre_ceiling.py`、`test_m11_multiregister.py` 与 `test_clone.py` 中的 `test_v10_en_donor_eigenvoice_basis_and_routing` 已内置合成男声参考回退，可在无 `.gitignore` 外部语料的全新 `git clone` 下直接通过。
   - 少数依赖外部私有/大型语料对标的评测用例（如 `test_clone.py` 中 `SSB0073` 单项对标、`test_coral_viterbi_zh.py`、`test_prosody_style.py`、`test_voice_source_polish.py` 的对标测试及 `test_zh_p7_integration.py` 的 Phase 3.8 对齐子项）在缺少对应本地语料时会自动跳过，`test_runtime_has_no_neural_imports.py` 等核心守卫测试可直接在 `git clone` 后运行。
2. **全仓 100% 零 `pickle` 运行时与向后兼容边界**：
   - 所有 **Stage 13–16 多语种底座、Stage P4/P5 英文底座、Stage P7/P8 中文克隆底座与旧版 `engine_mode="studio"` 声门相位资产**均严格使用 `allow_pickle=False` 的纯数值 `.npz` 加载（`legacy/exp_v15_bznsyp_tts/bznsyp_speaker_assets.npz`，`8.63 MB`）。
   - `load_speaker_assets_v15` 默认优先加载 `.npz`，`legacy/exp_v15_bznsyp_tts/bznsyp_speaker_assets.pkl` 仅作为缺失 `.npz` 时的向后兼容回退文件保留在磁盘，在线运行时不依赖 `pickle`。
3. **无 Git LFS 的预构建声库体积**：
   - 仓库直接追踪了无需重新训练即可开箱合成的压缩声库（总计约 `433 MB`，其中部分单文件超过 `50 MB`，最大 `73.94 MB`，均在 GitHub 100 MB 单文件上限之内）。若只需要基础推理与 P7 克隆，请勿随意移动或删除 `exp_20_pybot_larynx/` 与 `legacy/` 中的运行期依赖模块（详情参见 [CURRENT.md](CURRENT.md)）。

---

## 许可证（License）

本项目采用 MIT 许可证发布，详见 [LICENSE](LICENSE)。
