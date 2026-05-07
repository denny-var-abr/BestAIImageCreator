# VRAM Management & Model Loading Guide

> How FLUX.1-dev fits (or doesn't) in your GPU, and what we do about it.

---

## The Core Problem

FLUX.1-dev is a 12B parameter model. Its components at full **bf16** precision:

| Component | Parameters | bf16 Size |
|-----------|-----------|-----------|
| Transformer (DiT) | ~12B | ~24 GB |
| T5-XXL Text Encoder | ~4.7B | ~10 GB |
| CLIP Text Encoder | ~125M | ~0.25 GB |
| VAE | ~80M | ~0.16 GB |
| **Total** | | **~34 GB** |

The **RTX 5090 Laptop GPU** has **24 GB GDDR7 VRAM** (256-bit, 896 GB/s bandwidth).

**34 GB model ≠ 24 GB VRAM.** This mismatch is the root of all performance issues.

---

## What Happens When the Model Exceeds VRAM

### Approach 1: `.to("cuda")` with Full bf16 (❌ Catastrophic)

```python
pipe = FluxPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
pipe.to("cuda")  # Tries to fit 34 GB into 24 GB
```

**What actually happens:**
- PyTorch uses **CUDA Unified Memory** to silently spill excess into system RAM
- Windows' **NVIDIA Sysmem Fallback** shuttles data over PCIe (~32 GB/s) instead of VRAM (~896 GB/s)
- Every denoising step re-reads overflowed weights from system RAM
- **Result: ~2-5 minutes PER STEP, ~1-2 hours per image**

This is especially devastating when other applications (Ollama, browsers, etc.) are also consuming VRAM, leaving even less headroom.

### Approach 2: `enable_model_cpu_offload()` (❌ Slow)

```python
pipe = FluxPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
```

**How it works:**
- Keeps all components in CPU RAM
- Moves one component to GPU when it's needed, then moves it back
- During the 28-step denoising loop, the transformer (~24 GB) is transferred to GPU and back **every single step**

**The math:**
- 24 GB × 2 (to GPU + back) × 28 steps = **1,344 GB transferred** over PCIe
- At ~32 GB/s PCIe 5.0: **~42 seconds** just in data transfers (best case)
- Actual time: **~2-3 minutes per step** due to overhead and bus contention
- **Result: ~60-90 minutes per image**

### Approach 3: `enable_sequential_cpu_offload()` (❌ Very slow)

```python
pipe.enable_sequential_cpu_offload()
```

- Even more granular: moves individual *layers* to GPU one at a time
- Hundreds of small transfers per step instead of one large one
- Avoids OOM on very low VRAM cards (<12 GB)
- **Result: Even slower than model_cpu_offload for 24 GB cards**

---

## The Solution: Quantization (✅)

Instead of shuttling a 34 GB model around, **reduce it** so it fits entirely in VRAM.

### 8-bit Quantization (Current Implementation ✅)

```python
from diffusers import BitsAndBytesConfig as DiffusersBnBConfig
from transformers import BitsAndBytesConfig as TransformersBnBConfig

bnb_config_diffusers = DiffusersBnBConfig(load_in_8bit=True)
bnb_config_transformers = TransformersBnBConfig(load_in_8bit=True)

transformer = FluxTransformer2DModel.from_pretrained(
    MODEL_ID, subfolder="transformer",
    quantization_config=bnb_config_diffusers,
    torch_dtype=torch.bfloat16,
)

text_encoder_2 = T5EncoderModel.from_pretrained(
    MODEL_ID, subfolder="text_encoder_2",
    quantization_config=bnb_config_transformers,
    torch_dtype=torch.bfloat16,
)

pipe = FluxPipeline.from_pretrained(
    MODEL_ID,
    transformer=transformer,
    text_encoder_2=text_encoder_2,
    torch_dtype=torch.bfloat16,
)
pipe.to("cuda")
```

| Component | bf16 | 8-bit |
|-----------|------|-------|
| Transformer | 24 GB | ~12 GB |
| T5-XXL | 10 GB | ~5 GB |
| CLIP + VAE | 0.4 GB | 0.4 GB |
| **Total** | **34 GB** | **~17 GB** |

- **VRAM headroom:** ~7 GB free for activations and computation buffers
- **Quality:** Near-identical to full precision — preserves skin texture, fine gradients, subtle details
- **Speed:** ~30-60 seconds per image (28 steps, 1024×1024)

### NF4 Quantization (Alternative — smaller but lower quality)

```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
```

| Component | bf16 | NF4 |
|-----------|------|-----|
| Transformer | 24 GB | ~6 GB |
| T5-XXL | 10 GB | ~2.5 GB |
| CLIP + VAE | 0.4 GB | 0.4 GB |
| **Total** | **34 GB** | **~10.7 GB** |

- **VRAM headroom:** ~13 GB free
- **Quality:** Good for landscapes and compositions, but noticeable loss in fine skin detail, pore texture, and subtle color gradients
- **Speed:** ~30-40 seconds per image
- **Use when:** Other large GPU applications must stay loaded alongside this app

---

## Important: The BitsAndBytesConfig Split

`FluxTransformer2DModel` is from the **diffusers** library.  
`T5EncoderModel` is from the **transformers** library.

Each library has its **own** `BitsAndBytesConfig` class. They are NOT interchangeable:

```python
from diffusers import BitsAndBytesConfig as DiffusersBnBConfig      # For transformer
from transformers import BitsAndBytesConfig as TransformersBnBConfig  # For T5
```

Using the wrong one causes: `TypeError: Found quant_method=bitsandbytes but quantization_config is not a BitsAndBytesConfig`

---

## VRAM Contention with Other Applications

### Common VRAM consumers on Windows

| Application | Typical VRAM Usage |
|------------|-------------------|
| **Ollama** (LLM serving) | 2-20 GB (depends on loaded model) |
| **Chrome/Edge** (hardware accel.) | 200-500 MB |
| **Windows Desktop (DWM)** | 200-500 MB |
| **ChatGPT Desktop** | 100-300 MB |
| **Teams, WhatsApp, etc.** | 50-200 MB each |

### Ollama Auto-Restart Problem

Ollama on Windows runs as a background service. Killing `ollama.exe` alone is insufficient — the parent process `ollama app.exe` will immediately respawn it.

**To fully stop Ollama:**
```powershell
taskkill /IM "ollama app.exe" /F
taskkill /IM "ollama.exe" /F
```

**To prevent Ollama from auto-loading models into VRAM:**
Set the environment variable `OLLAMA_KEEP_ALIVE=0` — this makes Ollama unload models from VRAM immediately after each request instead of caching them for 5 minutes.

### NVIDIA Sysmem Fallback

Windows has a CUDA setting that allows GPU memory to silently overflow into system RAM. This prevents crashes but causes catastrophic slowdowns.

**To disable (prevents silent VRAM spilling):**
1. Open **NVIDIA Control Panel** → Manage 3D Settings
2. Find **"CUDA - Sysmem Fallback Policy"**
3. Set to **"Prefer No Sysmem Fallback"**

> ⚠️ With this disabled, exceeding VRAM will cause an OOM error instead of silently degrading performance. This is generally preferable — a clear error is better than a 1-hour silent hang.

---

## Seed Generator Compatibility

When using any form of CPU offloading or quantization, the random seed generator **must** use the `"cpu"` device:

```python
# ✅ Works with all pipeline configurations
generator = torch.Generator("cpu").manual_seed(seed)

# ❌ Fails with CPU offloading
generator = torch.Generator("cuda").manual_seed(seed)
```

---

## BasicSR / Real-ESRGAN Compatibility

The `basicsr` library (used by Real-ESRGAN for 4K upscaling) imports from a deprecated `torchvision` module that was removed in newer versions.

**Error:** `ModuleNotFoundError: No module named 'torchvision.transforms.functional_tensor'`

**Fix — add this shim before any basicsr import:**
```python
import sys, types
import torchvision.transforms.functional as _tvf
_compat = types.ModuleType("torchvision.transforms.functional_tensor")
_compat.rgb_to_grayscale = _tvf.rgb_to_grayscale
sys.modules["torchvision.transforms.functional_tensor"] = _compat
```

This maps the old import path to the current one at runtime.

---

## Performance Summary (RTX 5090 Laptop, 24 GB VRAM)

| Strategy | VRAM Used | Time per Image (28 steps, 1024×1024) | Quality |
|----------|-----------|--------------------------------------|---------|
| Full bf16 `.to("cuda")` | 34 GB (overflows!) | ~1-2 hours | Best (but unusable) |
| `enable_model_cpu_offload()` | ~2 GB | ~60-90 min | Best |
| `enable_sequential_cpu_offload()` | ~1 GB | ~90-120 min | Best |
| **NF4 quantization** | **~10.7 GB** | **~30-40 sec** | Good |
| **8-bit quantization** ✅ | **~17 GB** | **~30-60 sec** | Excellent |

**8-bit quantization is the recommended approach** — it provides near-full-precision quality with generation times competitive with cloud services, while keeping the entire model resident in VRAM.
