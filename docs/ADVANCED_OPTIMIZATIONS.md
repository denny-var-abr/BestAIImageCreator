# Performance Optimizations — FP8 + torch.compile

> Optimizations applied to maximize image quality and generation speed on RTX 5090 Blackwell hardware.

---

## Overview

The pipeline evolved through three stages to find the optimal balance:

| Version | Quantization | Library | VRAM | Speed (28 steps, 1280×720) | Quality |
|---------|-------------|---------|------|---------------------------|---------|
| v1 | NF4 (4-bit) | bitsandbytes | ~10.7 GB | ~30-40s | Good |
| v2 | INT8 (8-bit) | bitsandbytes | ~17 GB | ~30-60s | Excellent |
| **v3 (current)** | **FP8 (8-bit float)** | **torchao** | **~16.1 GB** | **~20-40s** | **Best** |

---

## Optimization 1: FP8 Quantization (torchao)

### Why FP8 over INT8

Both FP8 and INT8 use 8 bits per weight, but they store information differently:

| Format | Representation | Dynamic Range | Best For |
|--------|---------------|---------------|----------|
| **INT8** | Fixed-point integer (sign + 7-bit mantissa) | Linear, narrow | Uniform weight distributions |
| **FP8 (E4M3)** | Floating-point (sign + 4-bit exponent + 3-bit mantissa) | Logarithmic, wide | Neural network weights with varying magnitudes |

**Why this matters for image quality:**
- Neural network weights have **varying magnitudes** across layers — some weights are large, some are tiny
- INT8 maps all weights to a fixed linear grid, crushing small weights to zero
- FP8 uses an exponential scale, preserving both large and small weights accurately
- This translates to **better skin texture, subtle color gradients, and fine detail**

### Why torchao over bitsandbytes

| Feature | bitsandbytes | torchao |
|---------|-------------|---------|
| Quantization format | INT8 / NF4 | FP8 / INT8 / INT4 / FP4 |
| Native GPU acceleration | ❌ Generic CUDA kernels | ✅ Uses Blackwell FP8 tensor cores |
| torch.compile compatible | ❌ Often breaks compilation | ✅ Designed for compilation |
| First-party PyTorch | ❌ Third-party | ✅ PyTorch ecosystem (torchao) |
| Windows support | ⚠️ Limited history | ✅ Full support |

### Implementation

> **Important:** The `PipelineQuantizationConfig` API does not work for the T5 text encoder because
> it passes a diffusers `TorchAoConfig` to the transformers library, which is incompatible.
> Instead, we load and quantize each component separately.

```python
from diffusers import FluxPipeline, FluxTransformer2DModel, TorchAoConfig
from transformers import T5EncoderModel
from torchao.quantization import Float8WeightOnlyConfig, quantize_

# 1. Load transformer with FP8 via diffusers TorchAoConfig (~24 GB → ~12 GB)
transformer = FluxTransformer2DModel.from_pretrained(
    "black-forest-labs/FLUX.1-dev",
    subfolder="transformer",
    quantization_config=TorchAoConfig(Float8WeightOnlyConfig()),
    torch_dtype=torch.bfloat16,
)

# 2. Load T5 encoder, then quantize directly with torchao (~10 GB → ~5 GB)
#    (Cannot use TorchAoConfig via from_pretrained — transformers rejects it)
text_encoder_2 = T5EncoderModel.from_pretrained(
    "black-forest-labs/FLUX.1-dev",
    subfolder="text_encoder_2",
    torch_dtype=torch.bfloat16,
)
quantize_(text_encoder_2, Float8WeightOnlyConfig())

# 3. Assemble pipeline with pre-quantized components
pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-dev",
    transformer=transformer,
    text_encoder_2=text_encoder_2,
    torch_dtype=torch.bfloat16,
)
pipe.to("cuda")  # Fits entirely in 24 GB VRAM (~16.1 GB used)
```

---

## Optimization 2: torch.compile (Fused CUDA Kernels)

### What it does

`torch.compile` analyzes the transformer's computational graph and:
1. **Fuses operations** — combines multiple small GPU operations into fewer, larger ones
2. **Eliminates Python overhead** — converts the forward pass to optimized Triton CUDA kernels

### Windows requirement

`torch.compile` uses [Triton](https://github.com/triton-lang/triton) as its backend kernel compiler. On Windows, install the community-maintained package:

```bash
pip install triton-windows
```

> **Note:** Do NOT install the standard `triton` package — it does not support Windows.

### Expected speedup

- **First generation**: Slower (~5-6 minutes) due to one-time Triton kernel compilation
- **All subsequent generations**: **~15-20% faster** than uncompiled

### Implementation

```python
pipe.transformer = torch.compile(
    pipe.transformer,
    mode="default",  # See mode comparison below
)
```

### Mode comparison

| Mode | Compile Time | Runtime Speed | VRAM Overhead | 24 GB Safe? |
|------|-------------|---------------|---------------|-------------|
| **`default`** ✅ | Fast | ~15-20% faster | **Low (~0 GB)** | **Yes** |
| `reduce-overhead` | Medium | ~20-25% faster | **High (~3+ GB)** CUDA graphs | **No — crashes on 2nd gen** |
| `max-autotune` | Slow | ~25-30% faster | **High** | **No** |

> **⚠️ WARNING:** Do NOT use `reduce-overhead` or `max-autotune` on 24 GB cards.
> These modes cache CUDA graphs in VRAM. With the FP8 model already using 16.1 GB,
> the CUDA graph cache pushes total usage to ~19.5 GB, leaving insufficient room for
> the second generation's activation buffers. This causes an unrecoverable CUDA OOM crash.
>
> Use `default` mode — it provides fused Triton kernels without the VRAM-hungry CUDA graph cache.

### Additional constraints

- **`fullgraph=True` not compatible with FP8:** The FP8 quantized linear layers contain operations that cause graph breaks. Omit `fullgraph=True`.
- **Resolution lock-in:** `torch.compile` specializes kernels for specific tensor shapes. Changing resolution triggers recompilation. Stick with one resolution per session for best performance.

---

## Measured Performance (RTX 5090 Laptop, 24 GB GDDR7)

### VRAM

| Metric | Value |
|--------|-------|
| Model VRAM | 16.1 GB |
| VRAM total | 23.9 GB |
| VRAM utilization | 68% |
| Free for computation | ~7.8 GB |
| Load time | ~6 seconds |

### Generation Speed (28 steps, 1280×720)

| Scenario | Total Time | Per-Step |
|----------|-----------|----------|
| **First image** (Triton compiling) | ~6 minutes | Step 1: 340s, Step 28: 2s |
| **Subsequent images** | **~40-60s** | ~1.5-2s |

### Quality Comparison

| Aspect | INT8 (bitsandbytes) | FP8 (torchao) |
|--------|--------------------|---------------|
| Skin texture | Good | Excellent (near bf16) |
| Fine detail (hair, pores) | Good | Excellent |
| Subtle gradients | Good | Excellent |
| Color accuracy | Good | Excellent |

---

## Future Optimization Paths

### TensorRT FP8/FP4 (Maximum performance)

NVIDIA's TensorRT engine provides the absolute peak performance but requires:
- Model conversion to TensorRT engine format
- Engine compilation specific to your GPU
- Separate TensorRT runtime

**Expected gains:** 2-3x faster than torch.compile, with FP4 support for even more VRAM savings.

**When to consider:** If you're doing batch generation or need sub-10-second per image performance.

### Photorealism LoRAs

Fine-tuned LoRA adapters trained on photographic datasets can enhance:
- Skin pore detail and subsurface scattering
- Natural lighting response
- Lens-specific rendering characteristics

These can be loaded on top of the quantized base model with minimal VRAM overhead (~50-200 MB per LoRA).

---

## Troubleshooting

### App crashes on second generation

**Cause:** Using `reduce-overhead` or `max-autotune` compile mode on a 24 GB card. CUDA graph caching consumes ~3+ GB extra VRAM.

**Fix:** Use `mode="default"` (no CUDA graph caching).

### "TritonMissing" error

**Cause:** Triton is not installed on Windows.

**Fix:** `pip install triton-windows` (NOT `pip install triton`).

### "torch.compile fails with graph break"

**Cause:** FP8 quantized layers have operations that cannot be fully traced.

**Fix:** Do NOT use `fullgraph=True`. The default (allowing graph breaks) works correctly.

### "First generation takes 5+ minutes"

This is expected — Triton performs one-time kernel compilation. All subsequent generations at the same resolution will be fast. The compilation result is cached by PyTorch.

### "TypeError: TorchAoConfig / include_input_output_embeddings"

**Cause:** Using `PipelineQuantizationConfig` to quantize the T5 text encoder. The diffusers `TorchAoConfig` is incompatible with the transformers library's quantizer.

**Fix:** Load T5 separately with `T5EncoderModel.from_pretrained()` and apply `quantize_()` from torchao directly. See the implementation section above.
