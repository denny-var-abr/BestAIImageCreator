# Upscaler System — Tiered Quality Options

> Documentation for the multi-tier upscaling pipeline that enhances FLUX-generated images to 4K+ resolution.

---

## Overview

The application offers four upscaler tiers, each optimized for different quality/speed tradeoffs:

| Tier | Engine | Quality | Speed | VRAM | Detail Enhancement |
|------|--------|---------|-------|------|-------------------|
| **None** | — | Original | 0s | 0 | — |
| **⚡ Fast** | Real-ESRGAN x4plus | Good | ~2-3s | ~0.5 GB | Basic interpolation |
| **✦ Quality** | Aura-SR v2 (GigaGAN) | Very Good | ~3-5s | ~2-3 GB | Enhances skin, hair, fabric |
| **🔥 Ultra** | SUPIR (diffusion-based) | Best | ~2-3 min | ~10-12 GB | Photorealistic regeneration |

---

## Tier Details

### ⚡ Fast — Real-ESRGAN x4plus

The original upscaler. Uses a GAN-based architecture (RRDBNet) to perform 4x upscaling.

**Behavior:**
- Multiplies both dimensions by 4x (e.g., 1280×720 → 5120×2880)
- Preserves exact aspect ratio
- Runs alongside FLUX in VRAM (only ~0.5 GB additional)
- Suitable for batch workflows where speed matters

**Limitations:**
- Can produce "mushy" textures on skin at extreme zoom
- May over-sharpen some edges
- Does not generate new detail — interpolates from existing pixels

### ✦ Quality — Aura-SR v2 (GigaGAN)

A GigaGAN-based upscaler that **enhances detail during upscaling** rather than just interpolating.

**Behavior:**
- 4x upscale with overlapped tiling (prevents seam artifacts)
- Generates realistic fine detail: skin pores, hair strands, fabric weave
- Preserves exact aspect ratio (output = input × 4)
- Runs alongside FLUX in VRAM (~2-3 GB additional, total ~19 GB)
- Uses `upscale_4x_overlapped()` — processes tiles with overlap to blend edges

**Why Aura-SR preserves and enhances detail:**
- GigaGAN architecture generates texture at the target resolution, not just stretching
- Overlapped tiling eliminates seam artifacts that degrade quality
- Trained specifically on photographic content — understands natural textures
- Input from FLUX is already high quality (1024+ px), so Aura-SR has excellent source material

**Model:** `fal/AuraSR-v2` (downloaded automatically from HuggingFace on first use, ~1.5 GB)

### 🔥 Ultra — SUPIR (Diffusion-Based)

The highest quality upscaler. Uses SDXL-based diffusion to **regenerate photorealistic detail** at the target resolution. This is not interpolation or enhancement — it's a full diffusion process guided by the original image and prompt.

**Behavior:**
- 4x upscale using 50-step SDXL diffusion with ControlNet-style guidance
- Regenerates fine detail that doesn't exist in the original image
- Uses the generation prompt to guide upscaling (content-aware)
- Wavelet color correction preserves color fidelity from the original
- Preserves exact aspect ratio via padding + final resize

**Quality characteristics:**
- Best-in-class for photorealistic content: skin textures, hair, eyes, clothing
- Generates detail that physically makes sense (not just sharpening artifacts)
- Can add subtle details like skin pores, individual eyelashes, fabric weave patterns
- Wavelet color fix ensures the upscaled image maintains the same color palette

**VRAM requirements:**
- Requires ~10-12 GB VRAM (cannot coexist with FLUX's ~17 GB in 24 GB)
- FLUX is automatically unloaded before SUPIR runs, then reloaded after
- Full lifecycle: Generate → Unload FLUX → SUPIR Upscale → Reload FLUX

**Performance:**
- ~2-3 minutes per upscale (50 diffusion steps)
- Total including FLUX unload/reload: ~3-4 minutes

**Setup:**
```powershell
# One-time setup (downloads ~15 GB of models)
powershell -ExecutionPolicy Bypass -File install_supir.ps1
```

**Models required (~15 GB total):**
| Model | Size | Purpose |
|-------|------|---------|
| SDXL Base (sd_xl_base_1.0_0.9vae) | ~6.5 GB | Base diffusion model |
| SUPIR-v0Q weights | ~6 GB | Quality-focused upscaler weights |
| CLIP-ViT-large-patch14 | ~600 MB | Text encoder (conditioner) |
| CLIP-ViT-bigG-14-laion2B | ~2.5 GB | Text encoder (conditioner) |

**License:** Non-commercial use only.

---

## Aspect Ratio Preservation

All upscalers guarantee exact aspect ratio preservation:

| Input | Fast Output | Quality Output | Ultra Output |
|-------|-------------|----------------|--------------|
| 1280×720 (16:9) | 5120×2880 ✅ | 5120×2880 ✅ | 5120×2880 ✅ |
| 1024×1024 (1:1) | 4096×4096 ✅ | 4096×4096 ✅ | 4096×4096 ✅ |
| 768×1024 (3:4) | 3072×4096 ✅ | 3072×4096 ✅ | 3072×4096 ✅ |
| 1024×576 (16:9) | 4096×2304 ✅ | 4096×2304 ✅ | 4096×2304 ✅ |

For Fast and Quality tiers, the output is resized to the exact target using LANCZOS resampling if the internal operation produces slightly different dimensions.

For Ultra (SUPIR), the input is padded to a multiple of 64 for diffusion, then the output is resized back to exact target dimensions using LANCZOS.

---

## Architecture

### Upscaling Pipeline Flow

```
FLUX generates image (1280×720)
         │
         ├── Upscaler: None → Display as-is
         │
         ├── Upscaler: Fast
         │     └── Real-ESRGAN x4 → 5120×2880 (on GPU, ~2s)
         │
         ├── Upscaler: Quality
         │     └── Aura-SR v2 overlapped → 5120×2880 (on GPU, ~5s)
         │
         └── Upscaler: Ultra
               ├── Unload FLUX (17 GB → 0 GB)
               ├── SUPIR subprocess (0 GB → 10-12 GB)
               │     ├── Load SDXL + SUPIR-v0Q checkpoints
               │     ├── Run 50-step diffusion
               │     ├── Wavelet color correction
               │     └── Save output + cleanup VRAM
               ├── Subprocess exits (10-12 GB → 0 GB)
               └── Reload FLUX (0 GB → 17 GB)
```

### VRAM Coexistence

Fast and Quality upscalers run alongside FLUX without requiring model swapping:

```
FLUX (FP8):     ████████████████░░░░░░░░  16.1 GB
+ Real-ESRGAN:  ████████████████▓░░░░░░░  16.6 GB (+0.5 GB)
+ Aura-SR:      ████████████████▓▓▓░░░░░  19.1 GB (+3 GB)
                                          24 GB total
```

Ultra (SUPIR) requires sequential loading — it runs in a separate process:

```
Timeline:
── FLUX (17 GB) ──→ Unload ──→ SUPIR subprocess (10-12 GB) ──→ Exit ──→ Reload FLUX (17 GB) ──
```

The VRAM handoff uses a triple barrier to ensure clean transfer:
1. `pipeline.unload()` — deletes pipeline, calls `torch.cuda.synchronize()` + `empty_cache()`
2. Generator worker — additional `gc.collect()` + `empty_cache()` + VRAM verification log
3. SUPIR subprocess — separate CUDA context, allocates fresh VRAM

### Subprocess Architecture (Ultra Tier)

SUPIR runs in an **isolated virtual environment** (`vendor/SUPIR/venv_supir/`) to avoid dependency conflicts:

```
Main Process (Python 3.12, torch 2.11+cu128)     SUPIR Subprocess (Python 3.12, torch+cu128)
┌─────────────────────────────────────────┐       ┌────────────────────────────────────────┐
│ app/core/supir_upscaler.py              │       │ vendor/SUPIR/run_supir.py              │
│   SupirUpscaler.upscale()               │──────▶│   main()                               │
│   - Saves input to temp file            │ exec  │   - Resolves model paths (CKPT_PTH.py) │
│   - Launches subprocess via Popen       │       │   - Patches YAML config in-memory      │
│   - Streams [PROGRESS] lines to UI      │◀──────│   - Loads SDXL + SUPIR-v0Q weights     │
│   - Reads output from temp file         │stdout │   - Runs 50-step diffusion             │
│   - Returns upscaled PIL image          │       │   - Saves output to temp file           │
└─────────────────────────────────────────┘       └────────────────────────────────────────┘
```

---

## Dependencies

```
# requirements.txt (main venv)
realesrgan          # Fast tier
basicsr             # Required by realesrgan
aura-sr             # Quality tier

# Ultra tier runs in vendor/SUPIR/venv_supir (isolated)
# Setup: powershell -ExecutionPolicy Bypass -File install_supir.ps1
```

All models are downloaded automatically on first use from HuggingFace (Fast and Quality tiers) or via the install script (Ultra tier).
