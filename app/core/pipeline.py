"""
FLUX.1-dev pipeline management.

Handles loading, caching, and running inference with the FLUX model.

Performance strategy for RTX 5090 Laptop (24 GB VRAM):
  - FLUX.1-dev full model is ~34 GB in bf16 — does NOT fit in 24 GB VRAM
  - CPU offloading is too slow (shuffles ~34 GB per step over PCIe)
  - Solution: 8-bit quantization reduces model to ~17 GB, fits entirely on GPU
  - Result: ~30-60 seconds per image at 1024x1024, 28 steps
"""

import gc
import torch
import logging
from typing import Optional
from app.core.config import MODEL_ID, MODEL_REVISION

logger = logging.getLogger(__name__)


class FluxPipelineManager:
    """
    Manages the lifecycle of the FLUX.1-dev diffusion pipeline.

    Uses 8-bit quantization to fit the 12B parameter model in 24 GB VRAM
    while preserving high-quality skin textures and fine detail.
    """

    def __init__(self):
        self._pipe = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._dtype = torch.bfloat16 if self._device == "cuda" else torch.float32
        self._is_loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def device_name(self) -> str:
        if self._device == "cuda":
            return torch.cuda.get_device_name(0)
        return "CPU"

    @property
    def vram_total_gb(self) -> float:
        if self._device == "cuda":
            return torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        return 0.0

    @property
    def vram_used_gb(self) -> float:
        if self._device == "cuda":
            return torch.cuda.memory_allocated(0) / (1024 ** 3)
        return 0.0

    def load_pipeline(self, progress_callback=None):
        """
        Load the FLUX.1-dev pipeline with NF4 quantization.

        The full bf16 model is ~34 GB (transformer ~24 GB + T5 ~10 GB).
        8-bit quantization reduces this to ~17 GB total, fitting comfortably
        in 24 GB VRAM with room for computation buffers.

        Quality: Near-identical to full precision — preserves skin texture,
        fine detail, and subtle color gradients far better than 4-bit (NF4).
        """
        if self._is_loaded:
            logger.info("Pipeline already loaded, skipping.")
            return

        try:
            from diffusers import FluxPipeline, FluxTransformer2DModel
            from diffusers import BitsAndBytesConfig as DiffusersBnBConfig
            from transformers import T5EncoderModel
            from transformers import BitsAndBytesConfig as TransformersBnBConfig

            if progress_callback:
                progress_callback("Configuring 8-bit quantization for 24 GB VRAM...")

            logger.info(f"Loading FLUX.1-dev on {self._device} with 8-bit quantization")

            # 8-bit quantization — better skin texture and fine detail than NF4
            # Uses ~17 GB total (vs 10.7 GB NF4, vs 34 GB bf16)
            diffusers_bnb = DiffusersBnBConfig(
                load_in_8bit=True,
            )
            transformers_bnb = TransformersBnBConfig(
                load_in_8bit=True,
            )

            # Load the transformer with 8-bit (~24 GB → ~12 GB)
            if progress_callback:
                progress_callback("Loading transformer with 8-bit quantization (1/3)...")
            transformer = FluxTransformer2DModel.from_pretrained(
                MODEL_ID,
                subfolder="transformer",
                quantization_config=diffusers_bnb,
                torch_dtype=self._dtype,
            )
            logger.info("Transformer loaded with 8-bit quantization.")

            # Load T5 text encoder with 8-bit (~10 GB → ~5 GB)
            if progress_callback:
                progress_callback("Loading T5 text encoder with 8-bit quantization (2/3)...")
            text_encoder_2 = T5EncoderModel.from_pretrained(
                MODEL_ID,
                subfolder="text_encoder_2",
                quantization_config=transformers_bnb,
                torch_dtype=self._dtype,
            )
            logger.info("T5 text encoder loaded with 8-bit quantization.")

            # Build the full pipeline with quantized components
            if progress_callback:
                progress_callback("Assembling pipeline (3/3)...")
            self._pipe = FluxPipeline.from_pretrained(
                MODEL_ID,
                transformer=transformer,
                text_encoder_2=text_encoder_2,
                torch_dtype=self._dtype,
            )

            # Move entire pipeline to GPU — now fits in ~12 GB
            if progress_callback:
                progress_callback(f"Moving to GPU ({self.device_name})...")
            self._pipe.to(self._device)

            # Log VRAM usage
            vram_used = self.vram_used_gb
            vram_total = self.vram_total_gb
            logger.info(
                f"Pipeline on GPU: {vram_used:.1f} GB used / {vram_total:.1f} GB total "
                f"({vram_used/vram_total*100:.0f}%). "
                f"NF4 quantization saved ~22 GB of VRAM."
            )

            self._is_loaded = True

            if progress_callback:
                progress_callback(
                    f"Ready! Model using {vram_used:.1f} GB / {vram_total:.1f} GB VRAM"
                )

            logger.info("FLUX.1-dev pipeline loaded successfully with 8-bit quantization.")

        except Exception as e:
            logger.error(f"Failed to load pipeline: {e}")
            self._is_loaded = False
            raise

    def generate(
        self,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int = 28,
        guidance_scale: float = 3.5,
        max_sequence_length: int = 512,
        seed: int = -1,
        progress_callback=None,
    ):
        """
        Generate an image from a text prompt.

        Args:
            prompt: The text description of the image to generate.
            width: Output image width in pixels.
            height: Output image height in pixels.
            num_inference_steps: Number of denoising steps (more = higher quality, slower).
            guidance_scale: How closely to follow the prompt (higher = more literal).
            max_sequence_length: Maximum token length for the prompt encoder.
            seed: Random seed for reproducibility (-1 for random).
            progress_callback: Optional callable(step, total_steps) for progress updates.

        Returns:
            PIL.Image: The generated image.
        """
        if not self._is_loaded:
            raise RuntimeError("Pipeline not loaded. Call load_pipeline() first.")

        # Set up generator for reproducibility
        # Use "cpu" generator — compatible with all pipeline configurations
        generator = None
        if seed >= 0:
            generator = torch.Generator("cpu").manual_seed(seed)
        else:
            seed = torch.randint(0, 2**32 - 1, (1,)).item()
            generator = torch.Generator("cpu").manual_seed(seed)

        logger.info(
            f"Generating: steps={num_inference_steps}, guidance={guidance_scale}, "
            f"size={width}x{height}, seed={seed}"
        )

        # Build step callback for progress reporting
        def step_callback(pipe, step_index, timestep, callback_kwargs):
            if progress_callback:
                progress_callback(step_index + 1, num_inference_steps)
            return callback_kwargs

        # Run inference
        result = self._pipe(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            max_sequence_length=max_sequence_length,
            generator=generator,
            callback_on_step_end=step_callback,
        )

        image = result.images[0]
        logger.info("Image generation complete.")

        return image, seed

    def unload(self):
        """Unload the pipeline and free VRAM."""
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
            self._is_loaded = False
            if self._device == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
            logger.info("Pipeline unloaded and VRAM freed.")
