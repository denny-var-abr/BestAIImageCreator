"""
AI upscaler using Aura-SR v2 (GigaGAN) for high-quality 4x resolution enhancement.

Aura-SR enhances detail (skin pores, hair strands, fabric texture) during upscaling
rather than simply interpolating pixels. Uses overlapped tiling to prevent seam artifacts.

Runs on CUDA alongside FLUX (~2-3 GB additional VRAM).
"""

import gc
import time
import torch
import logging
import numpy as np
from PIL import Image
from typing import Optional

logger = logging.getLogger(__name__)

# Aura-SR availability check (lazy-loaded)
_aura_sr_available = None


def check_aura_sr_available() -> bool:
    """Check if Aura-SR dependencies are installed."""
    global _aura_sr_available
    if _aura_sr_available is None:
        try:
            from aura_sr import AuraSR
            _aura_sr_available = True
        except ImportError:
            _aura_sr_available = False
    return _aura_sr_available


class AuraUpscaler:
    """
    4x AI upscaler using Aura-SR v2 (GigaGAN-based).

    Enhances detail during upscaling — adds texture, sharpens edges,
    and generates realistic fine detail (skin pores, fabric weave, hair).
    Uses overlapped tiling to eliminate seam artifacts.

    VRAM: ~2-3 GB (can coexist with FLUX in 24 GB).
    Speed: ~3-5 seconds per image.
    """

    MODEL_ID = "fal/AuraSR-v2"

    def __init__(self):
        self._model = None
        self._is_loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @staticmethod
    def is_available() -> bool:
        """Check if Aura-SR dependencies are installed."""
        return check_aura_sr_available()

    def load(self, progress_callback=None):
        """Load the Aura-SR v2 model from HuggingFace."""
        if self._is_loaded:
            return

        if not self.is_available():
            raise RuntimeError(
                "Aura-SR is not installed. Run:\n"
                "pip install aura-sr"
            )

        try:
            from aura_sr import AuraSR

            if progress_callback:
                progress_callback("Loading Aura-SR v2 upscaler model...")

            load_start = time.time()
            self._model = AuraSR.from_pretrained(self.MODEL_ID)
            load_time = time.time() - load_start

            self._is_loaded = True
            if progress_callback:
                progress_callback("Aura-SR v2 upscaler ready!")
            logger.info(f"Aura-SR v2 model loaded in {load_time:.1f}s.")

        except Exception as e:
            logger.error(f"Failed to load Aura-SR upscaler: {e}")
            raise

    def upscale(self, pil_image: Image.Image, outscale: float = 4.0, progress_callback=None) -> Image.Image:
        """
        Upscale a PIL image by 4x with detail enhancement.

        Uses overlapped tiling to prevent seam artifacts while enhancing
        fine detail like skin texture, hair strands, and fabric weave.

        Args:
            pil_image: Input image (e.g. 1024x1024 from FLUX).
            outscale: Output scale factor (Aura-SR always does 4x internally).
            progress_callback: Optional callable(str) for status updates.

        Returns:
            Upscaled PIL Image with enhanced detail, preserving exact aspect ratio.
        """
        if not self._is_loaded:
            self.load(progress_callback)

        original_w, original_h = pil_image.size
        target_w = int(original_w * outscale)
        target_h = int(original_h * outscale)

        if progress_callback:
            progress_callback(f"Upscaling {original_w}×{original_h} → {target_w}×{target_h} (Aura-SR)...")

        # Ensure input is RGB
        pil_image = pil_image.convert("RGB")

        # Run Aura-SR with overlapped tiling (prevents seam artifacts)
        upscale_start = time.time()
        result = self._model.upscale_4x_overlapped(pil_image)
        upscale_time = time.time() - upscale_start

        # Ensure exact target dimensions (Aura-SR always does 4x, but
        # if outscale differs or rounding occurs, resize to exact target)
        if result.size != (target_w, target_h):
            result = result.resize((target_w, target_h), Image.Resampling.LANCZOS)

        if progress_callback:
            progress_callback(f"Upscale complete! {result.width}×{result.height} in {upscale_time:.1f}s")

        logger.info(f"Aura-SR upscaled {pil_image.size} → {result.size} in {upscale_time:.1f}s")
        return result

    def unload(self):
        """Free the upscaler model from memory."""
        if self._model is not None:
            del self._model
            self._model = None
            self._is_loaded = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            logger.info("Aura-SR upscaler unloaded.")
