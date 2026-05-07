"""
AI upscaler using Real-ESRGAN for 4x resolution enhancement.

Takes a 1024x1024 FLUX output and upscales to 4096x4096 (or any resolution up to 4x).
Runs on CUDA for fast inference (~2-5 seconds on RTX 5090).
"""

import gc
import sys
import types
import torch
import logging
import numpy as np
from PIL import Image
from typing import Optional

# ── Compatibility shim for BasicSR ────────────────────────────────────────────
# BasicSR imports from a deprecated torchvision module removed in newer versions.
if "torchvision.transforms.functional_tensor" not in sys.modules:
    try:
        import torchvision.transforms.functional as _tvf
        _compat = types.ModuleType("torchvision.transforms.functional_tensor")
        _compat.rgb_to_grayscale = _tvf.rgb_to_grayscale
        sys.modules["torchvision.transforms.functional_tensor"] = _compat
    except Exception:
        pass

logger = logging.getLogger(__name__)

# Real-ESRGAN imports (lazy-loaded)
_realesrgan_available = None


def check_realesrgan_available() -> bool:
    """Check if Real-ESRGAN dependencies are installed."""
    global _realesrgan_available
    if _realesrgan_available is None:
        try:
            from realesrgan import RealESRGANer
            from basicsr.archs.rrdbnet_arch import RRDBNet
            _realesrgan_available = True
        except ImportError:
            _realesrgan_available = False
    return _realesrgan_available


class Upscaler:
    """
    4x AI upscaler using Real-ESRGAN.

    Upscales FLUX output (e.g. 1024x1024) to near-4K resolution (4096x4096).
    Uses the RealESRGAN_x4plus model for photorealistic enhancement.
    """

    def __init__(self):
        self._model = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._is_loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @staticmethod
    def is_available() -> bool:
        """Check if the upscaler dependencies are installed."""
        return check_realesrgan_available()

    def load(self, progress_callback=None):
        """Load the Real-ESRGAN model."""
        if self._is_loaded:
            return

        if not self.is_available():
            raise RuntimeError(
                "Real-ESRGAN is not installed. Run:\n"
                "pip install realesrgan basicsr"
            )

        try:
            from realesrgan import RealESRGANer
            from basicsr.archs.rrdbnet_arch import RRDBNet

            if progress_callback:
                progress_callback("Loading Real-ESRGAN upscaler model...")

            # RRDBNet architecture for RealESRGAN_x4plus
            model = RRDBNet(
                num_in_ch=3,
                num_out_ch=3,
                num_feat=64,
                num_block=23,
                num_grow_ch=32,
                scale=4,
            )

            self._model = RealESRGANer(
                scale=4,
                model_path="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
                model=model,
                tile=0,       # 0 = no tiling (use full VRAM, fine for RTX 5090)
                tile_pad=10,
                pre_pad=0,
                half=True,    # FP16 for speed
                device=self._device,
            )

            self._is_loaded = True
            if progress_callback:
                progress_callback("Upscaler ready!")
            logger.info("Real-ESRGAN x4 model loaded successfully.")

        except Exception as e:
            logger.error(f"Failed to load upscaler: {e}")
            raise

    def upscale(self, pil_image: Image.Image, outscale: float = 4.0, progress_callback=None) -> Image.Image:
        """
        Upscale a PIL image by the given factor.

        Args:
            pil_image: Input image (e.g. 1024x1024 from FLUX).
            outscale: Output scale factor (default 4.0 for 4x upscale).
            progress_callback: Optional callable(str) for status updates.

        Returns:
            Upscaled PIL Image (e.g. 4096x4096).
        """
        if not self._is_loaded:
            self.load(progress_callback)

        if progress_callback:
            w, h = pil_image.size
            new_w, new_h = int(w * outscale), int(h * outscale)
            progress_callback(f"Upscaling {w}×{h} → {new_w}×{new_h}...")

        # Convert PIL to numpy (BGR for OpenCV, which Real-ESRGAN expects)
        img_rgb = np.array(pil_image.convert("RGB"))
        img_bgr = img_rgb[:, :, ::-1]  # RGB to BGR

        # Run upscaling
        output_bgr, _ = self._model.enhance(img_bgr, outscale=outscale)

        # Convert back to PIL (BGR to RGB)
        output_rgb = output_bgr[:, :, ::-1]
        result = Image.fromarray(output_rgb)

        if progress_callback:
            progress_callback(f"Upscale complete! Final size: {result.width}×{result.height}")

        logger.info(f"Upscaled from {pil_image.size} to {result.size}")
        return result

    def unload(self):
        """Free the upscaler model from memory."""
        if self._model is not None:
            del self._model
            self._model = None
            self._is_loaded = False
            if self._device == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
            logger.info("Upscaler unloaded.")
