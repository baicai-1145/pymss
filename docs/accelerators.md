# Accelerator & Backend Guide

pymss models use pure PyTorch operators with no compiled CUDA extensions, allowing the same codebase to run across NVIDIA, AMD, Intel, Apple Silicon, Google TPU, Huawei Ascend, and domestic Chinese GPU families.

## Supported Devices & `--device auto` Priority

Valid values for `--device` / `device` (from `pymss.backends.SUPPORTED_DEVICES`):

`auto`, `cuda`, `rocm`, `xpu`, `mlx`, `mps`, `tpu`, `npu`, `musa` (`moore`), `biren` (`supa`), `iluvatar`, `metax`, `enflame` (`gcu`), `hygon`, `mlu`, `cpu`.

When `device="auto"` is selected, pymss probes accelerators in the following order:

1. **CUDA / ROCm / CUDA-compatible vendor stacks** (`torch.cuda.is_available()`)
2. **Intel XPU** (`torch.xpu`)
3. **Huawei Ascend NPU** (`torch_npu`)
4. **Private-device domestic accelerators** (`gcu` → `mlu` → `supa` → `musa`)
5. **Google TPU** (`torch_tpu`, probed late because importing it initializes `libtpu`)
6. **Apple Silicon** (`mps`, automatically enabling the full MLX backend in `auto` mode)
7. **CPU** fallback

---

## NVIDIA CUDA

Install the CUDA build of PyTorch before installing pymss:

```sh
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install pymss
```

### CUDA Attention Backend

RoFormer-family models default to **cuDNN attention** on CUDA when exposed by the installed PyTorch build, and to **memory-efficient SDPA (AOTriton)** on ROCm/HIP; otherwise they fall back to PyTorch's default SDPA path.

Override via `inference_params={"cuda_attention_backend": "..."}`:

| Value | Behavior |
| --- | --- |
| `auto` | Tries cuDNN attention → PyTorch memory-efficient SDPA → PyTorch default SDPA |
| `default` | PyTorch default SDPA path |
| `flash` | FlashAttention SDPA backend |
| `cudnn` | cuDNN SDPA backend |
| `efficient` | Memory-efficient SDPA backend |
| `math` | Pure math SDPA fallback |
| `xformers` | Optional; used only if `xformers` is installed locally |

---

## AMD ROCm

### Linux (and WSL2 on RDNA3/RDNA4)

```sh
pip install torch --index-url https://download.pytorch.org/whl/rocm7.2
pip install pymss
```

### Windows (Native ROCm 7.2.1+)

Native Windows support starts with **ROCm 7.2.1** (Adrenalin 26.2.2+ driver, Python 3.12). Install the AMD wheels by direct URL, then install pymss:

```bat
pip install --no-cache-dir https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl
pip install pymss
```

WSL2 (RDNA3/RDNA4) users can follow the Linux instructions inside Ubuntu instead.

---

## Intel Arc XPU

Linux requires working Level Zero and OpenCL drivers. Install the official PyTorch XPU wheel before pymss:

```sh
pip install torch --index-url https://download.pytorch.org/whl/xpu
pip install pymss
```

- Use `--device xpu` to force Intel GPU execution and `--device-id` to select a device index.
- When multiple IDs are supplied, only the first is used; multi-XPU parallel execution is not supported.
- XPU hardware inference is experimental and explicitly uses **FP32**, even when `use_amp=True` (bf16 AMP requires separate accuracy and performance validation).
- Compare local FP32 CPU vs. XPU performance with `test/manual/xpu_benchmark.py`.

---

## Apple Silicon MLX and MPS

On Apple Silicon (`darwin` + `arm64`), `pymss` automatically installs `mlx>=0.31.0`.

```python
from pymss import MSSeparator

with MSSeparator.from_model_name(
    "bs_roformer_voc_hyperacev2",
    download=True,
    device="mlx",
    output_format="wav",
    store_dirs="results",
) as separator:
    separator.process_folder("path/to/input_file_or_folder")
```

- `--device auto` selects Apple Silicon with the full MLX backend (`float16` compute) automatically.
- Use `--device mlx` to force MLX, or `--device mps` to force PyTorch MPS.
- If MLX is unavailable or a non-VR model backend fails (for example, BS PolarFormer with `use_pope: true`), pymss records `_pymss_mlx_full_backend_error` and falls back to PyTorch MPS.
- Advanced users can override `mps_model_backend` and `mps_model_compute_dtype` via `inference_params`.

---

## Huawei Ascend NPU

pymss runs on Huawei Ascend NPUs through `torch_npu`. Install the `torch_npu` adapter matching your CANN toolkit and PyTorch build (choose **PyTorch 2.7.1+**; see the [Ascend torch_npu compatibility matrix](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)), then install pymss:

```sh
pip install pymss
```

- Use `--device npu` (or `--device auto`) and `--device-id` to select the NPU index (only the first ID is used; multi-NPU parallel execution is not supported).
- STFT/ISTFT runs in-device via `torch.fft` primitives.
- For affected `torch_npu` builds, RNN/LSTM/GRU layers run via a CPU inference fallback with results returned to the NPU (inference-only, adds host transfer overhead).

---

## Domestic Chinese Accelerators

pymss supports **Moore Threads MUSA**, **Biren BIRENSUPA**, **Iluvatar CoreX**, **MetaX MACA**, **Enflame GCU**, **Hygon DCU**, and **Cambricon MLU** on vendor PyTorch builds **≥ 2.4**.

Always install pymss with `--no-deps` so PyPI does not overwrite the vendor PyTorch build:

```sh
pip install --no-deps torch==<vendor build>
pip install --no-deps pymss
```

See [docs/cn-gpu.md](./cn-gpu.md) for the complete support matrix, vendor SDK caveats, verified 11-architecture test results, capability flags, and bring-up checklist.

---

## Google TPU

pymss supports Google TPUs via **`torch_tpu`** (the official PyTorch TPU backend, not `torch_xla`), requiring **Python 3.13+** and **PyTorch 2.11 – 2.15**:

```sh
pip install --no-deps pymss
pymss infer bs_roformer_voc_hyperacev2 -i input.wav --device tpu -o out/
```

TPU has no missing operators, so the adaptation focuses on numerical fidelity (high-precision fp32 matmul, overlap-add ISTFT via `istft_npu`, and `scatter_add_` chunk folding to avoid bfloat16 accumulation drift). See [docs/tpu.md](./tpu.md) for full details, `torch.compile` results, and 15/15 model family accuracy benchmarks.
