# PyBot-TTS (PyBot-Larynx)

**零神经网络权重（`0.0 MB` ML 权重）**、纯信号物理与显式声学规则驱动的 **24 kHz** 语音合成与零样本声音克隆引擎。支持 **普通话（`zh`）**、**英语（`en`）**、**中英混读**、**日语（`ja`）**、**韩语（`ko`）**、**情绪演绎与副语言标签**，以及基于物理声道先验的 **Stage P7 零权重声音克隆**。

> - 架构演进与早期拼接实验回顾：[docs/architecture-and-history.md](docs/architecture-and-history.md)
> - 现役生产路径、研究脚本边界与冻结模块清单：[CURRENT.md](CURRENT.md)

---

## 核心特性

- **运行时零神经网络（`0.0 MB` ML Weights）**：
  - 推理侧零 `torch` / `onnxruntime` / `transformers` 等深度学习依赖（由 AST 守卫 [test_runtime_has_no_neural_imports.py](exp_20_pybot_larynx/tests/test_runtime_has_no_neural_imports.py) 持续校验）。
  - 所有 Stage 13–16 多语种库、Stage P4/P5 纯英音库与 Stage P7 中文克隆底座均为纯数值 NumPy 压缩档案（`allow_pickle=False`），搭配 **513-bin TrueHarmEnv 谐波包络** + **6 频带周期/非周期（BAP）`dynamic_coherent` 动态声门声码器**（`larynx_v2`）。
- **Stage P7 零权重高精度中文声音克隆（`exp_20_pybot_larynx/clone/zh_p7_runtime.py`）**：
  - **Track 3B 多原型智能路由**：按参考人声基频（F0）、F1–F3 共振峰与长期平均谱（LTAS），在 `studio_zh_male_500`（低沉男声）、`f5_zh_male_v2_500`（标准男声）与 `f5_zh_female_500`（女声）三套 `0.0 MB` 中文底座间自动匹配最近起点。
  - **Track 3A 跨音素线性声道先验**：使用 48 阶 `LPC / LSF` + 64 维倒谱（`cep64`）+ 闭式高斯 Monge 最优传输（Monge-OT）+ 清辅音 3-bin LTAS / 轨迹规则，提供三档模式：
    - `clean_traj`（P7.3.8 清晰轨迹，**推荐默认**）：兼顾清晰字音、高音色区分度与长句稳态；
    - `natural_smooth_aw`（P7.3.7 稳响度经典）：极稳清晰度与平顺听感；
    - `manifold_traj`（P7.3.8 高音色流形）：保护 F1 清晰度的同时进一步推高目标音色还原度。
  - **Track 3C 动态声门与 A 计权响度稳定**：短语位置 `Rd` / `BAP` 轮廓、音节间 A 计权响度均衡与透明软削波（`soft_limit_crest`），消除长句响度跳变与电子蜂鸣。
  - 提取参考音频时自动生成零 pickle sidecar（`<profile_id>_p7.npz`），JSON 档案仍保持轻量化（`< 16 KB`）。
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

### 2. Stage P7 零权重中文声音克隆（Phase 3.8B 评测）

4 目标（`welt`、`ssb0073`、`sparkle`、`ssb0005`）`ZH_DEV10` 客观指标与 6 段长故事（`-20 dBFS`）实测：

| 方案（`0.0 MB` ML 权重） | 4 目标 `mean_sim` | 4 目标 `mean_cer` | `welt` 6 段故事 `sim_tgt` | `sparkle` 6 段故事 `sim_tgt` | 物理门禁（`Stage B 8/8` / `s-ʂ` / `loudness_ok` / `realism_ok`） |
|---|---:|---:|---:|---:|---|
| `p737_clean_loud`（`natural_smooth_aw`） | `0.4866` | `0.1394` | `0.5562` | `0.6770` | **全部通过** |
| **`p738_clean_traj`（`clean_traj`，默认）** | **`0.4906`** | `0.1438` | `0.5641` | `0.6776` | **全部通过** |
| `p738_timbre_traj`（`manifold_traj`） | `0.4834` | `0.1836` | **`0.6055`** | **`0.6819`** | **全部通过** |

> 评测门禁：`Stage B 8/8` 音高/语速/克隆开关控制全部通过；三套底库平翘舌 `s - ʂ >= +1800 Hz` 全部通过；长句响度一致性与真实感物理审计全部 `True`。

---

## 快速开始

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

> **WebUI 克隆提示**：上传或录制 1–10 秒干净中文参考音频并点击提取后，选择该音色会自动切换至多语种引擎并启用 **P7 克隆模式**（默认 `clean_traj` 推荐模式）。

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

#### (B) 零权重声音克隆（Stage P7 + WebUI 引擎）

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
        "zh_p7_preset": "clean_traj",  # 可选: clean_traj / natural_smooth_aw / manifold_traj / off
        "seed": 2026,
    },
)
Path("out_p7_clone.wav").write_bytes(rec.wav_bytes)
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
│   ├── clone/                      # 零样本克隆（Stage P7 zh_p7_runtime、V9/Xling、LSF/OT）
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

在仓库根目录执行（如在独立环境，请确保以当前环境 `python` 运行）：

```bash
# 1. 运行时零神经网络 / 零 tools.* 依赖 AST 守卫 + Stage P7 生产集成与一致性测试
python -B -m pytest exp_20_pybot_larynx/tests/test_runtime_has_no_neural_imports.py exp_20_pybot_larynx/tests/test_zh_p7_integration.py -q -p no:cacheprovider

# 2. 多底库、P5 纯英路由与 WebUI 全量测试
python -B -m pytest exp_20_pybot_larynx/tests/test_sf_en_p4_integration.py exp_20_pybot_larynx/tests/test_m6_multibase.py exp_20_pybot_larynx/tests/test_m11_multiregister.py exp_20_pybot_larynx/tests/test_m13_deep_imitation.py pybot_webui/test_webui.py -q -p no:cacheprovider
```

---

## 注意事项与已知限制（Cloning / Fresh-Clone Caveats）

1. **全新克隆环境下部分测试的外部依赖**：
   - `pybot_webui/test_webui.py`、`exp_20_pybot_larynx/tests/test_multilingual_clone_toggles.py`、`test_p3_timbre_ceiling.py`、`test_m11_multiregister.py` 与 `test_clone.py` 中的 `test_v10_en_donor_eigenvoice_basis_and_routing` 已内置合成男声参考回退，可在无 `.gitignore` 外部语料的全新 `git clone` 下直接通过。
   - 少数依赖外部私有/大型语料对标的评测用例（如 `test_clone.py` 中 `SSB0073` 单项对标、`test_coral_viterbi_zh.py`、`test_prosody_style.py`、`test_voice_source_polish.py` 的对标测试及 `test_zh_p7_integration.py` 的 Phase 3.8 对齐子项）在缺少对应本地语料时会自动跳过，`test_runtime_has_no_neural_imports.py` 等核心守卫测试可直接在 `git clone` 后运行。
2. **默认 `studio` 模式的 `pickle` 兼容性边界**：
   - 所有 **Stage 13–16 多语种底座、Stage P4/P5 英文底座与 Stage P7 中文克隆底座**均严格使用 `allow_pickle=False` 的纯数值 `.npz` 加载。
   - 若显式启用旧版 `engine_mode="studio"`，初始化流程仍会通过 `legacy/exp_v15_bznsyp_tts/index_bznsyp_v15.py` 加载仓库自带的 `legacy/exp_v15_bznsyp_tts/bznsyp_speaker_assets.pkl` 声门相位资产；请注意仅在可信本地仓库文件下使用旧版 `studio` 模式。
3. **无 Git LFS 的预构建声库体积**：
   - 仓库直接追踪了无需重新训练即可开箱合成的压缩声库（总计约 `433 MB`，其中部分单文件超过 `50 MB`，最大 `73.94 MB`，均在 GitHub 100 MB 单文件上限之内）。若只需要基础推理与 P7 克隆，请勿随意移动或删除 `exp_20_pybot_larynx/` 与 `legacy/` 中的运行期依赖模块（详情参见 [CURRENT.md](CURRENT.md)）。

---

## 许可证（License）

本项目采用 MIT 许可证发布，详见 [LICENSE](LICENSE)。
