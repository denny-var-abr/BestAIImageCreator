# Upscaler System — Tiered Quality Options

> Documentation for the multi-tier upscaling pipeline that enhances FLUX-generated images to 4K+ resolution.

---

## Overview

The application offers three upscaler tiers, each optimized for different quality/speed tradeoffs:

| Tier | Engine | Quality | Speed | VRAM | Detail Enhancement |
|------|--------|---------|-------|------|-------------------|
| **None** | — | Original | 0s | 0 | — |
| **⚡ Fast** | Real-ESRGAN x4plus | Good | ~2-3s | ~0.5 GB | Basic interpolation |
| **✦ Quality** | Aura-SR v2 (GigaGAN) | Very Good | ~3-5s | ~2-3 GB | Enhances skin, hair, fabric |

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

---

## Aspect Ratio Preservation

Both upscalers guarantee exact aspect ratio preservation:

| Input | Fast Output | Quality Output |
|-------|-------------|----------------|
| 1280×720 (16:9) | 5120×2880 (16:9) ✅ | 5120×2880 (16:9) ✅ |
| 1024×1024 (1:1) | 4096×4096 (1:1) ✅ | 4096×4096 (1:1) ✅ |
| 768×1024 (3:4) | 3072×4096 (3:4) ✅ | 3072×4096 (3:4) ✅ |
| 1024×576 (16:9) | 4096×2304 (16:9) ✅ | 4096×2304 (16:9) ✅ |

If the internal 4x operation produces slightly different dimensions (due to tiling), the output is resized to the exact target using LANCZOS resampling.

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
         └── Upscaler: Quality
               └── Aura-SR v2 overlapped → 5120×2880 (on GPU, ~5s)
```

### VRAM Coexistence

Both upscalers run alongside FLUX without requiring model swapping:

```
FLUX (FP8):     ████████████████░░░░░░░░  16.1 GB
+ Real-ESRGAN:  ████████████████▓░░░░░░░  16.6 GB (+0.5 GB)
+ Aura-SR:      ████████████████▓▓▓░░░░░  19.1 GB (+3 GB)
                                          24 GB total
```

No unloading/reloading is necessary — the upscaler loads on-demand, upscales, then unloads within the same generation cycle.

---

## Future: Ultra Tier (SUPIR)

SUPIR is a diffusion-based upscaler that provides the highest quality but requires sequential VRAM loading:

| Aspect | Details |
|--------|---------|
| Quality | Best available — generates photorealistic detail |
| VRAM | ~10-12 GB (cannot coexist with FLUX) |
| Speed | ~60-120 seconds per image |
| Requires | SDXL checkpoint (~6.5 GB), SUPIR weights (~6 GB), CLIP encoders (~3.5 GB) |
| License | **Non-commercial only** |
| Flow | Generate → Unload FLUX → Load SUPIR → Upscale → Unload SUPIR → Reload FLUX |

SUPIR integration is planned but not yet implemented due to:
1. Not available as a pip package (requires repo cloning)
2. ~15 GB additional model downloads
3. Complex dependency management
4. Non-commercial license restriction
5. 2-3 minute upscale time

If maximum upscale quality is needed beyond what Aura-SR provides, SUPIR remains the next step.

---

## Dependencies

```
# requirements.txt
realesrgan          # Fast tier
basicsr             # Required by realesrgan
aura-sr             # Quality tier
```

All models are downloaded automatically on first use from HuggingFace.
