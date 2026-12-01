# Model Compatibility & Benchmarks

## Architecture Auto-Detection (`model_type="auto"`)

`model_type="auto"` inspects the YAML configuration via `pymss-core` and resolves:

- Explicit architecture declarations
- Recognized configurations for **BS-RoFormer**, **BS-Conformer**, **Mel-Band-RoFormer**, **Mel-Band-Conformer**, **HTDemucs**, **MDX23C**, **SCNet**, **Apollo**, and **Bandit v1/v2**

Notes:
- **BS PolarFormer** uses `model_type="bs_roformer"`; **HyperACE** is refined from checkpoint keys during loading.
- Unknown or ambiguous configs raise `ModelTypeDetectionError` (a `RuntimeError` subclass) before weights are loaded; pass `model_type` explicitly in that case.
- **VR** and **legacy `.th`** models without YAML configs require an explicit `model_type`.

---

## Model-Specific Compatibility Notes

### BS PolarFormer
Uses `model_type="bs_roformer"` with `model.use_pope: true` in the matching YAML config. No separate PoPE or Triton package is required. MLX backend requests for PolarFormer models fall back to PyTorch automatically.

### HTDemucs (CaC)
HTDemucs checkpoints whose config specifies `model: htdemucs` and `htdemucs.cac: true` are supported directly through `model_type="htdemucs"`.

### Legacy Demucs & TasNet (`.th`)
Use `model_type="legacy_demucs"` or `model_type="legacy_tasnet"` without an MSST YAML config. The dependency-free legacy loader supports:

- Classic Demucs and v3 time-domain Demucs
- ConvTasNet
- CaC HDemucs, package-style HTDemucs, multi-frequency CaC HDemucs, and simple Demucs bag YAML files

DiffQ-quantized checkpoints and non-CaC/Wiener HDemucs still require a dedicated legacy loader.

### UVR VR (`.pth`)
Supported UVR/VR `.pth` models work through the same catalog CLI and Python API paths. Output stems are read from the built-in VR model registry (for example `Vocals`, `Instrumental`, `No Echo`, `Echo`).

```sh
pymss infer 1_HP-UVR \
  -i path/to/input_folder \
  -o results \
  --device auto \
  --param batch_size=2 \
  --param window_size=512 \
  --param aggression=5
```

```python
from pymss import MSSeparator

with MSSeparator.from_model_name(
    "1_HP-UVR",
    download=True,
    device="auto",
    output_format="wav",
    store_dirs="results",
    inference_params={
        "batch_size": 2,
        "window_size": 512,
        "aggression": 5,
    },
) as separator:
    separator.process_folder("path/to/input_file_or_folder")
```

---

## Hugging Face & MSST-WebUI Config Note

Some configs downloaded from Hugging Face or MSST-WebUI define `inference.num_overlap` instead of pymss's `inference.overlap_size`. When only `num_overlap` is present, pymss converts it automatically:

```text
overlap_size = chunk_size - chunk_size // num_overlap
```

For `num_overlap: 2`, this yields 50% overlap (matching MSST behavior, but slower). For faster inference, set a smaller `overlap_size` in YAML or pass it via `inference_params`:

```yaml
audio:
  chunk_size: 480000
inference:
  batch_size: 2
  overlap_size: 24000  # 5% of chunk_size
```

---

## RTX 5090 Benchmarks

Measured on an **NVIDIA GeForce RTX 5090** with **PyTorch 2.9.1+cu128**, **CUDA 12.8**, TTA off, one warmup run and three measured runs.

### MSS Models (11 Architectures)

| Model | Type | RTFx | 1-hour audio |
| --- | --- | ---: | ---: |
| `scnet_checkpoint_musdb18` | `scnet` | 356.85x | 10.1s |
| `BS-Roformer-HyperACE_v2_voc` | `bs_roformer` | 231.83x | 15.5s |
| `model_vocals_mdx23c_sdr_10.17` | `mdx23c` | 209.41x | 17.2s |
| `HTDemucs4` | `htdemucs` | 200.52x | 18.0s |
| `Mel-Band-Roformer-big` | `mel_band_roformer` | 194.05x | 18.6s |
| `mel-band-roformer-deux` | `mel_band_roformer` | 169.93x | 21.2s |
| `logic_bs_roformer` | `bs_roformer` | 159.71x | 22.5s |
| `model_bandit_plus_dnr_sdr_11.47` | `bandit` | 122.76x | 29.3s |
| `checkpoint-multi_state_dict` | `bandit_v2` | 112.33x | 32.0s |
| `model_bs_roformer_ep_368_sdr_12.9628` | `bs_roformer` | 109.06x | 33.0s |
| `Apollo_LQ_MP3_restoration` | `apollo` | 100.62x | 35.8s |

### UVR VR Models (29 Models)

Measured with `batch_size=2`, `window_size=512`, `aggression=5`, TTA off, post-processing off.

| VR Model | RTFx | 1-hour audio |
| --- | ---: | ---: |
| `UVR-DeNoise-Lite` | 243.62x | 14.8s |
| `Harmonic_Noise_Separation_yxlllc` | 221.22x | 16.3s |
| `MGM_HIGHEND_v4` | 217.39x | 16.6s |
| `MGM_LOWEND_A_v4` | 133.67x | 26.9s |
| `MGM_MAIN_v4` | 118.56x | 30.4s |
| `11_SP-UVR-2B-32000-2` | 109.73x | 32.8s |
| `10_SP-UVR-2B-32000-1` | 109.03x | 33.0s |
| `12_SP-UVR-3B-44100` | 104.67x | 34.4s |
| `MGM_LOWEND_B_v4` | 100.64x | 35.8s |
| `15_SP-UVR-MID-44100-1` | 99.00x | 36.4s |
| `16_SP-UVR-MID-44100-2` | 98.76x | 36.5s |
| `13_SP-UVR-4B-44100-1` | 97.78x | 36.8s |
| `14_SP-UVR-4B-44100-2` | 94.97x | 37.9s |
| `5_HP-Karaoke-UVR` | 94.72x | 38.0s |
| `2_HP-UVR` | 93.94x | 38.3s |
| `UVR-De-Echo-Aggressive` | 90.99x | 39.6s |
| `UVR-DeNoise` | 90.39x | 39.8s |
| `UVR-De-Echo-Normal` | 87.25x | 41.3s |
| `UVR-DeReverb-aufr33-jarredou_4band_v4_ms_fullband` | 86.70x | 41.5s |
| `UVR-DeEcho-DeReverb` | 86.58x | 41.6s |
| `3_HP-Vocal-UVR` | 85.15x | 42.3s |
| `4_HP-Vocal-UVR` | 84.23x | 42.7s |
| `1_HP-UVR` | 84.06x | 42.8s |
| `17_HP-Wind_Inst-UVR` | 82.92x | 43.4s |
| `6_HP-Karaoke-UVR` | 81.81x | 44.0s |
| `UVR-BVE-4B_SN-44100-1` | 81.54x | 44.2s |
| `9_HP2-UVR` | 58.48x | 61.6s |
| `8_HP2-UVR` | 57.23x | 62.9s |
| `7_HP2-UVR` | 56.10x | 64.2s |
