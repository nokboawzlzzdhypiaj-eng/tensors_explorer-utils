# tensors_explorer-utils

Utilities for analyzing modern `.safetensors` and their quantization, with support for quantization formats such as **NVFP4**, **MXFP8**, **FP8**, and **INT8 ConvRot**.

Tools use **lazy loading** from `safetensors`, parsing only headers without downloading whole tensor data. This allows instant analysis even for multi-gigabyte model files (support local and remote/hugginface files).

## Features

### 📊 `model_explorer.py`

Inspect the internal structure of a `.safetensors`.

- Visualizes the model hierarchy
- Displays tensor data types
- Calculates memory footprint

### 🔬 `quant_explorer.py`

Compare a full-precision `.safetensors` against a quantized `.safetensors`.

- Detects which tensors layer were quantized
- Measures memory savings
- Automatically derives whitelist/blacklist layers patterns used during quantization (what was keeped vs quantized)
- Verifies that the generated patterns reproduce the reference quantization

---

# Installation

Requires **Python 3.9+**. Install the required dependencies:

```bash
pip install requests huggingface_hub safetensors
```

# Usage

## 1. `model_explorer.py`

### Explore a model from the Hugging Face Hub

```bash
python model_explorer.py \
    --base-repo <repo_id> \
    --base-file <path_to_safetensors>
```

### Example output

```text
python model_explorer.py --base-repo Comfy-Org/Krea-2 --base-file diffusion_models/krea2_turbo_nvfp4.safetensors
├── blocks                             (  6.4 GB, 89.1%)
│   └── [0-27]                         (  6.4 GB, 89.1%)
│       ├── mlp                        (  4.4 GB, 62.0%)
│       │   ├── down                   (  1.5 GB, 20.7%)
│       │   │   ├── weight             (  1.3 GB, 18.4% | NVFP4)    [6144, 8192]
│       │   │   ├── weight_scale       (168.0 MB,  2.3% | F8_E4M3)  [6144, 1024]
│       │   │   └── weight_scale_2     (  112  B,  0.0% | F32)      []
│       │   ├── gate                   (  1.5 GB, 20.7%)
│       │   │   ├── weight             (  1.3 GB, 18.4% | NVFP4)    [16384, 3072]
[...   skip    ...]
│   └── norm                           ( 12.0 KB,  0.0%)
│       └── scale                      ( 12.0 KB,  0.0% | BF16)     [6144]
└── first                              (780.0 KB,  0.0%)
    ├── weight                         (768.0 KB,  0.0% | BF16)     [6144, 64]
    └── bias                           ( 12.0 KB,  0.0% | BF16)     [6144]
```

---

## 2. `quant_explorer.py`

Compare a base checkpoint with its quantized counterpart.

```bash
python quant_explorer.py \
    --base-repo <repo_id> \
    --base-file <full_precision_file> \
    --quant-file <quantized_file> \
    [--quant-repo <optional_repo_id>]
```

### Example output

```text
python quant_explorer.py --base-repo Comfy-Org/Krea-2 --base-file diffusion_models/krea2_turbo_bf16.safetensors --quant-file diffusion_models/krea2_turbo_int8_convrot.safetensors
Reading from Hub:    Comfy-Org/Krea-2/diffusion_models/krea2_turbo_bf16.safetensors (revision=main)
Base checkpoint:      430 tensors
Reading from Hub:    Comfy-Org/Krea-2/diffusion_models/krea2_turbo_int8_convrot.safetensors (revision=main)
Quantized checkpoint: 878 tensors

--- Classification summary for int8_convrot quantization ---
  QUANTIZED           224 (23GB => 11GB)
  KEPT                130 (1MB => 1MB)
  DOWNCAST             44 (1GB => 613MB)
  AMBIGUOUS_BF16       32 (655MB => 655MB)
  MISSING_IN_QUANT      0
  OTHER                 0

--- Derived patterns ---
blacklist (1 patterns, covers 130 tensors kept at original dtype):
    'scale'                             (1MB)
whitelist (2 patterns, covers 224 tensors quantized):
    'blocks.*.attn.*'                   (7GB => 3GB)
    'blocks.*.mlp.*'                    (16GB => 8GB)
downcasted (7 patterns, covers 44 tensors cast from f32 to bf16):
    '*.projector.weight'                (48B => 24B)
    'bias'                              (264KB => 132KB)
    'first.*'                           (2MB => 780KB)
    'lin'                               (5MB => 3MB)
    'tmlp.*'                            (150MB => 75MB)
    'tproj.*'                           (864MB => 432MB)
    'txtmlp.*.weight'                   (204MB => 102MB)

--- Self-verification against the quantized reference ---
[OK] Derived blacklist/whitelist patterns perfectly reproduce the quantized reference file.
```

---

# Supported Quantization Formats

The tools are designed to inspect modern checkpoint formats, including:

- NVFP4
- MXFP8
- FP8
- INT8 ConvRot
- BF16
- FP16
- FP32

Additional formats supported by `safetensors` are also recognized.

# Example Use Cases

- Explore the structure of a large LLM checkpoint
- Verify which layers were quantized
- Measure memory savings after quantization
- Reverse-engineer quantization targeting rules
- Validate whitelist/blacklist glob patterns
- Inspect new experimental quantization formats

---

# License

MIT Licence, you can reuse the code as you want.
