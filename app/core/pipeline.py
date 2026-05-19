"""
FLUX.1-dev pipeline management.

Handles loading, caching, and running inference with the FLUX model.

Performance strategy for RTX 5090 Laptop (24 GB VRAM, Blackwell):
  - FLUX.1-dev full model is ~34 GB in bf16 — does NOT fit in 24 GB VRAM
  - Solution: FP8 quantization via torchao (~17 GB), native Blackwell acceleration
  - torch.compile on the transformer for fused CUDA kernels (~20-30% faster)
  - Result: ~20-40 seconds per image at 1024x1024, 28 steps
"""

import gc
import time
import torch
import logging
from typing import Optional
from app.core.config import MODEL_ID, MODEL_REVISION

logger = logging.getLogger(__name__)


class FluxPipelineManager:
    """
    Manages the lifecycle of the FLUX.1-dev diffusion pipeline.

    Uses FP8 quantization (torchao) for native Blackwell tensor core acceleration
    and torch.compile for fused CUDA kernels. Together these provide the best
    balance of quality, speed, and VRAM efficiency on 24 GB GPUs.
    """

    def __init__(self):
        self._pipe = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._dtype = torch.bfloat16 if self._device == "cuda" else torch.float32
        self._is_loaded = False
        self._is_compiled = False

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
        Load the FLUX.1-dev pipeline with FP8 quantization and torch.compile.

        The full bf16 model is ~34 GB (transformer ~24 GB + T5 ~10 GB).
        FP8 quantization reduces this to ~17 GB, fitting comfortably in
        24 GB VRAM with room for computation buffers.

        FP8 preserves floating-point dynamics (exponent + mantissa) better
        than INT8, resulting in superior skin textures and subtle detail.

        torch.compile fuses CUDA kernels for ~20-30% faster inference after
        a one-time compilation warmup.
        """
        if self._is_loaded:
            logger.info("Pipeline already loaded, skipping.")
            return

        try:
            from diffusers import FluxPipeline, FluxTransformer2DModel
            from diffusers import TorchAoConfig
            from transformers import T5EncoderModel
            from torchao.quantization import Float8WeightOnlyConfig, quantize_

            if progress_callback:
                progress_callback("Loading transformer with FP8 quantization (1/3)...")

            logger.info(f"Loading FLUX.1-dev on {self._device} with FP8 quantization")

            # Load the transformer with FP8 via diffusers TorchAoConfig
            # This uses native Blackwell FP8 tensor cores (~24 GB → ~12 GB)
            transformer = FluxTransformer2DModel.from_pretrained(
                MODEL_ID,
                subfolder="transformer",
                quantization_config=TorchAoConfig(Float8WeightOnlyConfig()),
                torch_dtype=self._dtype,
            )
            logger.info("Transformer loaded with FP8 quantization.")

            # Load T5 text encoder and quantize with torchao directly
            # (~10 GB → ~5 GB)
            if progress_callback:
                progress_callback("Loading T5 text encoder with FP8 quantization (2/3)...")
            text_encoder_2 = T5EncoderModel.from_pretrained(
                MODEL_ID,
                subfolder="text_encoder_2",
                torch_dtype=self._dtype,
            )
            quantize_(text_encoder_2, Float8WeightOnlyConfig())
            logger.info("T5 text encoder loaded and quantized to FP8.")

            # Build the full pipeline with FP8 components
            if progress_callback:
                progress_callback("Assembling pipeline (3/3)...")

            load_start = time.time()
            self._pipe = FluxPipeline.from_pretrained(
                MODEL_ID,
                transformer=transformer,
                text_encoder_2=text_encoder_2,
                torch_dtype=self._dtype,
            )
            self._pipe.to(self._device)
            load_time = time.time() - load_start

            # Log VRAM usage
            vram_used = self.vram_used_gb
            vram_total = self.vram_total_gb
            logger.info(
                f"Pipeline on GPU: {vram_used:.1f} GB used / {vram_total:.1f} GB total "
                f"({vram_used/vram_total*100:.0f}%). "
                f"FP8 quantization saved ~{34 - vram_used:.0f} GB. "
                f"Loaded in {load_time:.1f}s."
            )

            # torch.compile — fuses CUDA kernels via Triton for ~20-30% faster inference
            # Using 'default' mode (not 'reduce-overhead') to avoid CUDA graph VRAM bloat
            # First generation includes compilation warmup, subsequent ones are fast
            if progress_callback:
                progress_callback("Compiling transformer with Triton (one-time)...")

            try:
                compile_start = time.time()
                self._pipe.transformer = torch.compile(
                    self._pipe.transformer,
                    mode="default",
                )
                self._is_compiled = True
                compile_time = time.time() - compile_start
                logger.info(f"Transformer compiled with torch.compile in {compile_time:.1f}s.")
            except Exception as compile_err:
                logger.warning(f"torch.compile unavailable, running uncompiled (still fast): {compile_err}")
                self._is_compiled = False

            self._is_loaded = True

            compiled_str = " + compiled" if self._is_compiled else ""
            if progress_callback:
                progress_callback(
                    f"Ready! FP8 model using {vram_used:.1f} GB / {vram_total:.1f} GB VRAM{compiled_str}"
                )

            logger.info(f"FLUX.1-dev pipeline loaded successfully with FP8{compiled_str}.")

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
        gen_start = time.time()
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
        gen_time = time.time() - gen_start
        logger.info(f"Image generation complete in {gen_time:.1f}s.")

        return image, seed

    def unload(self):
        """
        Unload the pipeline and free VRAM.

        Uses torch.cuda.synchronize() to ensure all pending GPU operations
        complete before freeing memory. This is critical when handing off
        VRAM to an external process (e.g. SUPIR subprocess).
        """
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
            self._is_loaded = False
            self._is_compiled = False
            if self._device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            gc.collect()

            # Log VRAM state after cleanup
            if self._device == "cuda":
                vram_after = torch.cuda.memory_allocated(0) / (1024 ** 3)
                logger.info(f"Pipeline unloaded. VRAM after cleanup: {vram_after:.2f} GB")
            else:
                logger.info("Pipeline unloaded and VRAM freed.")
