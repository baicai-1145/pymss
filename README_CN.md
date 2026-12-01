<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./docs/assets/logo-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./docs/assets/logo-light.svg" />
  <img alt="pymss" src="./docs/assets/logo-light.svg" width="420" />
</picture>

<p><strong>高性能、全平台硬件兼容的纯 PyTorch 音乐源分离工具包。</strong></p>

[![PyPI](https://img.shields.io/pypi/v/pymss?style=flat-square&color=2563EB)](https://pypi.org/project/pymss/)
[![Python](https://img.shields.io/badge/Python-%E2%89%A53.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.4-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Accelerators](https://img.shields.io/badge/Accelerators-13%2B%20Backends-10B981?style=flat-square)](#硬件支持)
[![License](https://img.shields.io/badge/License-MIT-6B7280?style=flat-square)](./LICENSE)

[English](./README.md) · **简体中文**

[硬件支持](#硬件支持) · [安装](#安装) · [快速开始](#快速开始) · [工作流与服务](#工作流与服务) · [插件系统](#插件系统) · [性能实测](#性能实测) · [文档导航](#文档导航)

</div>

---

## 核心特性

- **几乎全品牌 GPU / 加速卡原生适配**：纯 PyTorch 算子实现、零手写 CUDA 扩展，统一支持 **NVIDIA CUDA**、**AMD ROCm**、**Intel Arc XPU**、**Apple Silicon MLX/MPS**、**Google TPU**、**华为昇腾 NPU**，以及 **7 家国产 GPU**（摩尔线程、壁仞、天数智芯、沐曦、燧原、海光、寒武纪）。
- **内置 326 个开箱即用模型**：自动下载权重与配置，覆盖 BS/Mel-Band RoFormer 与 Conformer、PolarFormer、HyperACE、HTDemucs、MDX23C、SCNet、Bandit v1/v2、Apollo、UVR VR 及 Legacy Demucs/TasNet。
- **极致推理性能**：RTX 5090 实测最高 **356.9x RTFx**（1 小时音频仅需 **10–35 秒**），支持 cuDNN / AOTriton SDPA 与 Apple Silicon 原生 MLX 全模型后端。
- **全场景使用入口**：CLI 命令行、Python API、多模型 YAML 工作流、无需 ComfyUI 运行时的 `comfy-mss` JSON 图执行引擎、多模型融合（Ensemble），以及可选的 HTTP Server 与 WebUI。
- **可扩展插件生态**：23 项内置 DSP/音频编解码能力共享全局能力池，官方市场同时支持 GitHub 与 GitCode 自动择优。

---

## 硬件支持

`pymss` 通过 `pymss_core.device` 能力档案统一抽象各家后端差异，告别硬编码 `cuda` 判断：

| 厂商 / 生态 | 软件栈 | `--device` | PyTorch 要求 | 说明与文档 |
| --- | --- | --- | --- | --- |
| **NVIDIA** | CUDA | `cuda` | `≥ 2.4` | cuDNN / Flash / Efficient SDPA（[详情](./docs/accelerators.md#nvidia-cuda)） |
| **AMD** | ROCm（Linux / Win 7.2.1+ / WSL2） | `rocm` | `≥ 2.4` | AOTriton 高效 SDPA（[详情](./docs/accelerators.md#amd-rocm)） |
| **Intel** | Arc XPU | `xpu` | `≥ 2.4` | 官方 XPU wheel，FP32（[详情](./docs/accelerators.md#intel-arc-xpu)） |
| **Apple Silicon** | MLX / MPS | `mlx` / `mps` | `≥ 2.4` | 自动安装 `mlx>=0.31.0`（[详情](./docs/accelerators.md#apple-silicon-mlx-and-mps)） |
| **Google Cloud** | TPU（`torch_tpu`） | `tpu` | `2.11 – 2.15` | 需 Python 3.13+，高精度数值适配（[详情](./docs/tpu.md)） |
| **华为昇腾** | Ascend NPU（`torch_npu`） | `npu` | `≥ 2.7.1` | `torch.fft` STFT + RNN CPU 回退（[详情](./docs/accelerators.md#huawei-ascend-npu)） |
| **摩尔线程** | MUSA（`torch_musa`） | `musa` / `moore` | `2.7.1` | 春晓 / S70 / S80 全架构实测（[详情](./docs/cn-gpu.md)） |
| **壁仞** | BIRENSUPA（`torch_br`） | `biren` / `supa` | `2.4 – 2.8` | BF16 混合精度与算子回退（[详情](./docs/cn-gpu.md)） |
| **天数智芯** | CoreX SDK | `iluvatar` | `2.4.1` / `2.7.1` | 兼容 CUDA 接口栈（[详情](./docs/cn-gpu.md)） |
| **沐曦** | MACA | `metax` | `2.6 – 2.8` | 兼容 CUDA 接口栈（[详情](./docs/cn-gpu.md)） |
| **燧原** | TopsRider（`torch_gcu`） | `enflame` / `gcu` | `2.6 – 2.10` | 私有 `gcu` 设备（[详情](./docs/cn-gpu.md)） |
| **海光** | DCU（DTK / DAS） | `hygon` | `2.4.1` | HIP / CUDA 兼容栈（[详情](./docs/cn-gpu.md)） |
| **寒武纪** | MLU（`torch_mlu`） | `mlu` | `2.4` | 私有 `mlu` 设备（[详情](./docs/cn-gpu.md)） |
| **CPU** | PyTorch CPU | `cpu` | `≥ 2.4` | 通用回退 |

> **`--device auto` 自动探测优先级**：CUDA / ROCm → Intel XPU → 华为昇腾 NPU → 燧原 / 寒武纪 / 壁仞 / 摩尔线程 → Google TPU → Apple Silicon（MLX/MPS）→ CPU。

---

## 安装

需要 **Python 3.11+**（Google TPU 需要 **Python 3.13+**）。

```sh
# 仅 CLI 与 Python API
pip install pymss

# 包含 HTTP Server 与 WebUI
pip install "pymss[server]"
```

> 在 **Apple Silicon** 上会自动安装 `mlx>=0.31.0`。若使用 **NVIDIA / AMD / Intel / 昇腾 / 国产 GPU / TPU**，请先安装对应平台的 PyTorch 构建（点击下方展开）。

<details>
<summary><b>各硬件平台 PyTorch 安装命令（点击展开）</b></summary>

**NVIDIA CUDA（cu128）**
```sh
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install pymss
```

**AMD ROCm — Linux / WSL2**
```sh
pip install torch --index-url https://download.pytorch.org/whl/rocm7.2
pip install pymss
```

**AMD ROCm — Windows 原生（ROCm 7.2.1+，Adrenalin 26.2.2+ 驱动，Python 3.12）**
```bat
pip install --no-cache-dir https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl
pip install pymss
```

**Intel Arc XPU**（Linux 需先安装 Level Zero 与 OpenCL 驱动）
```sh
pip install torch --index-url https://download.pytorch.org/whl/xpu
pip install pymss
```

**华为昇腾 NPU**（请先按 CANN 版本安装匹配 PyTorch ≥ 2.7.1 的 `torch_npu`）
```sh
pip install pymss
```

**国产 GPU**（壁仞 / 天数 / 沐曦 / 燧原 / 海光 / 寒武纪 / 摩尔线程 —— 务必带 `--no-deps`，避免 PyPI 覆盖厂商版 torch）
```sh
pip install --no-deps torch==<厂商构建版本>
pip install --no-deps pymss
```

**Google TPU**（Colab / TPU VM 镜像已自带 `torch_tpu`，需 Python 3.13+、torch 2.11–2.15）
```sh
pip install --no-deps pymss
```

各平台完整配置说明、Attention 后端与注意事项见：[docs/accelerators.md](./docs/accelerators.md) · [docs/cn-gpu.md](./docs/cn-gpu.md) · [docs/tpu.md](./docs/tpu.md)。

</details>

---

## 快速开始

### CLI 推理

直接使用内置目录模型名称，缺失权重与配置会自动下载（默认源为 ModelScope）：

```sh
pymss infer bs_roformer_voc_hyperacev2 \
  -i path/to/input_file_or_folder \
  -o results \
  --save-as-folder \
  --device auto \
  --format wav     # wav | flac | mp3 | m4a | aac | opus | vorbis | ogg
```

切换下载源、指定模型目录，或注册本地自定义模型以便按名称复用：

```sh
# 切换 HF 镜像源并指定模型目录
pymss --model-dir /path/to/models infer bs_roformer_voc_hyperacev2 \
  --source hf-mirror -i input.wav -o results

# 一次性注册本地权重，之后像内置模型一样按名称调用
pymss register my_bs --type bs_conformer --model /path/model.ckpt --config /path/config.yaml --overlap-size 44100
pymss infer my_bs -i song.wav -o results
pymss list --user-only
pymss unregister my_bs
```

> 若从源码目录直接运行而未安装包，可用 `python -m pymss.cli` 代替 `pymss`。

### Python API

```python
from pymss import MSSeparator

with MSSeparator.from_model_name(
    "bs_roformer_voc_hyperacev2",
    download=True,
    device="auto",
    output_format="wav",
    store_dirs="results",
) as separator:
    separator.process_folder("path/to/input_file_or_folder")
```

推荐使用 `with` 上下文管理器，退出时会自动调用 `separator.close()` 释放权重并清理显存缓存。手动指定本地权重（含 `model_type="auto"`）、分轨 `store_dirs`、`audio_params` 与 `inference_params` 详见 [MSSeparator 参数指南](./docs/msseparator_cn.md)。

---

## 工作流与服务

| 功能 | 常用命令 | 说明 |
| --- | --- | --- |
| **YAML 多步工作流** | `pymss workflow init -o chain.yaml`<br>`pymss workflow validate -c chain.yaml`<br>`pymss workflow run -c chain.yaml -i in/ -o results --download` | 自动串联多模型（如 `input: split.other`），目录输入按步骤批处理，支持 `--output-layout flat`。 |
| **ComfyUI 工作流（`comfy-mss`）** | `pymss comfy run -c workflow.json -i input.wav -o results --download` | 无需 ComfyUI 运行时即可直接执行 `comfy-mss` 与 ComfyUI 音频节点；支持 `--no-strict` 及 Python [图执行事件](./docs/graph-events.md)。 |
| **多模型融合（Ensemble）** | `pymss ensemble a.wav b.wav --algorithm avg_wave --weights 1 0.8 -o out.wav` | 支持 8 种算法：`{avg,median,min,max}_{wave,fft}`。 |
| **HTTP Server 与 WebUI** | `pymss serve --webui` | 动态加载模型、目录浏览、模型下载与浏览器 WebUI。详见 [CLI](./docs/server/cli.md)、[API](./docs/server/api.md)、[错误码](./docs/server/errors.md)。 |

---

## 插件系统

pymss 内置插件体系，与 23 项内置 DSP/编解码能力（`eq`、`mix`、`ensemble`、`resample`、`{fmt}_encode` 等）共用全局能力池。官方插件市场同时支持 **GitHub** 与 **GitCode**（默认自动测速择优，可通过 `PYMSS_PLUGINS_SOURCE=github|gitcode` 手动指定）。

```sh
pymss install pymss.loudnorm                             # 从官方市场安装（可用 @<tag-or-commit> 指定版本）
pymss install "https://github.com/pymss-project/pymss-plugins#plugins/loudnorm"
pymss install ./my-local-plugin                          # 安装本地插件（自动安装依赖）

pymss plugins list                                       # 查看已安装插件与加载状态
pymss plugins available                                  # 浏览官方插件市场
pymss plugins search loudness                            # 搜索插件
pymss plugins update pymss.loudnorm                      # 更新官方或第三方插件
pymss uninstall pymss.loudnorm
```

插件默认安装于 `~/.pymss/plugins/`（可通过 `PYMSS_PLUGINS_DIR` 覆盖）。自定义操作、能力、节点或 CLI 子命令请查阅 [插件开发指南](./docs/plugins.md) 与 [插件协议](./docs/plugin-protocol.md)。

---

## 支持的模型

| 模型架构（`model_type`） | 亮点与支持范围 |
| --- | --- |
| `bs_roformer`, `bs_conformer` | Band-Split RoFormer / Conformer、**BS PolarFormer**（`use_pope: true`，无需 Triton）、**HyperACE** |
| `mel_band_roformer`, `mel_band_conformer` | Mel-Band RoFormer / Conformer 系列（内置 144+ 模型） |
| `htdemucs` | HTDemucs v4，支持 CaC 配置（`htdemucs.cac: true`） |
| `mdx23c`, `scnet`, `apollo` | MDX23C、SCNet、Apollo 音质修复 |
| `bandit`, `bandit_v2` | 影视 / 多轨 Bandit v1 & v2 |
| `vr` | UVR VR `.pth` 系列（人声、伴奏、降噪、去回声、去混响） |
| `legacy_demucs`, `legacy_tasnet` | 零外部依赖 `.th` 加载器，支持经典 Demucs、v3、ConvTasNet、CaC HDemucs |

`model_type="auto"` 可基于 YAML 自动识别架构；来自 Hugging Face / MSST-WebUI 的 `inference.num_overlap` 配置会自动换算为 `overlap_size`。兼容细节与高速 overlap 配置见 [docs/models-and-benchmarks.md](./docs/models-and-benchmarks.md)。

---

## 性能实测

测试环境：**NVIDIA GeForce RTX 5090**（PyTorch 2.9.1+cu128，CUDA 12.8，关闭 TTA，1 次预热 + 3 次正式测试）：

| 模型 | 架构 | RTFx | 1 小时音频耗时 |
| --- | --- | ---: | ---: |
| `scnet_checkpoint_musdb18` | `scnet` | **356.85x** | 10.1s |
| `UVR-DeNoise-Lite` | `vr` | **243.62x** | 14.8s |
| `BS-Roformer-HyperACE_v2_voc` | `bs_roformer` | **231.83x** | 15.5s |
| `model_vocals_mdx23c_sdr_10.17` | `mdx23c` | **209.41x** | 17.2s |
| `HTDemucs4` | `htdemucs` | **200.52x** | 18.0s |
| `Mel-Band-Roformer-big` | `mel_band_roformer` | **194.05x** | 18.6s |
| `model_bandit_plus_dnr_sdr_11.47` | `bandit` | **122.76x** | 29.3s |
| `Apollo_LQ_MP3_restoration` | `apollo` | **100.62x** | 35.8s |

完整 **40 款模型实测数据**（11 款 MSS + 29 款 VR 模型）见 [docs/models-and-benchmarks.md](./docs/models-and-benchmarks.md#rtx-5090-benchmarks)。

---

## 文档导航

| 主题 | 文档链接 |
| --- | --- |
| 各平台加速卡与 Attention 后端 | [docs/accelerators.md](./docs/accelerators.md) |
| 国产 GPU 支持矩阵与开卡指南 | [docs/cn-gpu.md](./docs/cn-gpu.md) |
| Google TPU（`torch_tpu`）适配说明 | [docs/tpu.md](./docs/tpu.md) |
| `MSSeparator` Python API 与参数详解 | [中文版](./docs/msseparator_cn.md) · [English](./docs/msseparator.md) |
| 模型兼容性与完整性能实测 | [docs/models-and-benchmarks.md](./docs/models-and-benchmarks.md) |
| ComfyUI 工作流与图执行事件 | [docs/graph-events.md](./docs/graph-events.md) |
| HTTP Server 与 WebUI | [CLI](./docs/server/cli.md) · [API](./docs/server/api.md) · [错误码](./docs/server/errors.md) |
| 插件开发与协议 | [docs/plugins.md](./docs/plugins.md) · [docs/plugin-protocol.md](./docs/plugin-protocol.md) |

---

## 本地开发

需要 Git、Python 3.11+ 与 [uv](https://docs.astral.sh/uv/)（如需开发或构建 [pymss-webui](https://github.com/pymss-project/pymss-webui)，还需 Node.js 与 npm）：

```sh
git clone https://github.com/pymss-project/pymss
cd pymss
uv sync --group dev
uv run pytest test -q
uv build
```

若需打包本地 WebUI，请在 `pymss-webui` 仓库中运行 `npm ci && npm run build`，然后将 `dist/.` 复制到 `pymss/server/webui_static/`。

---

## 许可证

基于 [MIT License](./LICENSE) 开源。
