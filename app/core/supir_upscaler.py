"""
SUPIR Upscaler integration — subprocess-based.

Due to severe dependency conflicts between modern AI pipelines (FLUX/diffusers)
and legacy SDXL-based pipelines (SUPIR), this upscaler runs SUPIR in an isolated
virtual environment (venv_supir) via a background subprocess.

VRAM Management:
  - SUPIR needs ~10-12 GB VRAM and cannot coexist with FLUX (~17 GB) in 24 GB.
  - The caller (GeneratorWorker) MUST unload FLUX before calling this upscaler.
  - The subprocess loads SUPIR, runs inference, then explicitly frees VRAM on exit.
  - After the subprocess exits, its CUDA context is destroyed, freeing all VRAM.

Requires ~15 GB of models downloaded via `install_supir.ps1`.
"""

import os
import time
import uuid
import logging
import subprocess
import threading
from PIL import Image
from pathlib import Path
from typing import Optional, Callable

from app.core.config import APP_ROOT, SUPIR_TIMEOUT_SECONDS

logger = logging.getLogger(__name__)


class SupirUpscaler:
    """
    Subprocess-based integration for the SUPIR Ultra Upscaler.

    Invokes the `run_supir.py` bridge script inside the isolated `venv_supir`
    environment. Streams progress updates from the subprocess stdout in real-time
    and delivers them to the caller via a progress callback.
    """

    # Timeout for the entire subprocess
    TIMEOUT_SECONDS = SUPIR_TIMEOUT_SECONDS

    def __init__(self):
        self.vendor_dir = APP_ROOT / "vendor" / "SUPIR"
        self.venv_python = self.vendor_dir / "venv_supir" / "Scripts" / "python.exe"
        self.run_script = self.vendor_dir / "run_supir.py"
        self.models_dir = self.vendor_dir / "models"
        self.temp_dir = APP_ROOT / ".tempmediaStorage"
        self.temp_dir.mkdir(exist_ok=True)

    @property
    def is_loaded(self) -> bool:
        # Always "loaded" — the model lives in the subprocess
        return True

    def is_available(self) -> bool:
        """
        Check if the SUPIR environment is fully installed and ready.

        Verifies:
        1. The isolated venv exists with a Python executable
        2. The bridge script exists
        3. The required model files are present
        """
        if not self.venv_python.exists():
            logger.warning(f"SUPIR venv not found: {self.venv_python}")
            return False
        if not self.run_script.exists():
            logger.warning(f"SUPIR bridge script not found: {self.run_script}")
            return False

        # Check for critical model files
        sdxl_ckpt = self.models_dir / "sd_xl_base_1.0_0.9vae.safetensors"
        supir_ckpt = self.models_dir / "SUPIR-v0Q.ckpt"
        if not sdxl_ckpt.exists():
            logger.warning(f"SDXL checkpoint not found: {sdxl_ckpt}")
            return False
        if not supir_ckpt.exists():
            logger.warning(f"SUPIR-v0Q checkpoint not found: {supir_ckpt}")
            return False

        return True

    def load(self, progress_callback: Optional[Callable] = None):
        """
        Verify the SUPIR environment is ready. No-op for model loading
        since the subprocess handles that.
        """
        if not self.is_available():
            raise RuntimeError(
                "SUPIR is not fully installed. Please run:\n"
                "  powershell -ExecutionPolicy Bypass -File install_supir.ps1\n"
                "This will download ~15 GB of model weights and set up the environment."
            )
        if progress_callback:
            progress_callback("SUPIR environment verified.")

    def upscale(
        self,
        pil_image: Image.Image,
        outscale: float = 4.0,
        progress_callback: Optional[Callable] = None,
        prompt: str = "",
        steps: int = 25,
        seed: int = 1234,
        cfg_scale: float = 4.0,
    ) -> Image.Image:
        """
        Upscale an image using SUPIR by invoking the bridge script in the
        isolated venv as a subprocess.

        The subprocess streams structured [PROGRESS] lines to stdout which
        are parsed and forwarded to the progress_callback in real-time.

        Args:
            pil_image: Input image (e.g. 1024x1024 from FLUX).
            outscale: Upscale factor (default 4.0).
            progress_callback: Optional callable(str) for real-time status updates.
            prompt: Text prompt to guide the upscaling (from FLUX generation).
            steps: Number of diffusion steps (default 25).
            seed: Random seed for reproducibility.
            cfg_scale: Classifier-free guidance scale.

        Returns:
            Upscaled PIL Image preserving exact aspect ratio.

        Raises:
            RuntimeError: If SUPIR is not installed or the subprocess fails.
            TimeoutError: If the subprocess exceeds TIMEOUT_SECONDS.
            FileNotFoundError: If the subprocess completes but produces no output.
        """
        if not self.is_available():
            raise RuntimeError("SUPIR environment is not set up. Run install_supir.ps1")

        session_id = uuid.uuid4().hex[:8]
        input_path = self.temp_dir / f"supir_in_{session_id}.png"
        output_path = self.temp_dir / f"supir_out_{session_id}.png"

        # Save input image
        pil_image.convert("RGB").save(input_path)

        if progress_callback:
            progress_callback("Launching SUPIR subprocess...")

        # Log VRAM state before launching (useful for debugging)
        try:
            import torch
            if torch.cuda.is_available():
                vram_used = torch.cuda.memory_allocated(0) / (1024 ** 3)
                logger.info(f"VRAM before SUPIR subprocess: {vram_used:.2f} GB "
                           f"(should be ~0 if FLUX was unloaded)")
        except ImportError:
            pass

        upscale_start = time.time()

        # Build command
        cmd = [
            str(self.venv_python.absolute()),
            str(self.run_script.absolute()),
            "--input", str(input_path.absolute()),
            "--output", str(output_path.absolute()),
            "--upscale", str(outscale),
            "--prompt", prompt,
            "--steps", str(steps),
            "--seed", str(seed),
            "--cfg-scale", str(cfg_scale),
        ]

        logger.info(f"Invoking SUPIR subprocess: {' '.join(cmd)}")

        try:
            # Use Popen for streaming output
            process = subprocess.Popen(
                cmd,
                cwd=str(self.vendor_dir.absolute()),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,  # Line-buffered
            )

            # Read stderr in a separate thread to avoid deadlocks
            stderr_lines = []
            def _read_stderr():
                for line in process.stderr:
                    stderr_lines.append(line)
                    logger.debug(f"SUPIR stderr: {line.rstrip()}")

            stderr_thread = threading.Thread(target=_read_stderr, daemon=True)
            stderr_thread.start()

            # Stream stdout and parse [PROGRESS] lines
            for line in process.stdout:
                line = line.rstrip()
                if not line:
                    continue

                if line.startswith("[PROGRESS]"):
                    msg = line[len("[PROGRESS]"):].strip()
                    logger.info(f"SUPIR: {msg}")
                    if progress_callback:
                        progress_callback(msg)
                elif line == "DONE":
                    logger.info("SUPIR subprocess reported DONE")
                else:
                    logger.debug(f"SUPIR stdout: {line}")

            # Wait for process to complete
            return_code = process.wait(timeout=self.TIMEOUT_SECONDS)
            stderr_thread.join(timeout=5)

            if return_code != 0:
                stderr_text = ''.join(stderr_lines)
                logger.error(f"SUPIR failed (exit code {return_code})")
                logger.error(f"STDERR:\n{stderr_text}")
                raise RuntimeError(
                    f"SUPIR upscale failed (exit code {return_code}).\n"
                    f"Error: {stderr_text[-500:]}"  # Last 500 chars of stderr
                )

        except subprocess.TimeoutExpired:
            process.kill()
            raise TimeoutError(
                f"SUPIR subprocess timed out after {self.TIMEOUT_SECONDS}s. "
                "The image may be too large or the GPU too slow."
            )

        finally:
            # Cleanup input file
            if input_path.exists():
                try:
                    input_path.unlink()
                except OSError:
                    pass

        upscale_time = time.time() - upscale_start

        if not output_path.exists():
            raise FileNotFoundError(
                "SUPIR subprocess completed but did not produce an output image. "
                "Check the logs for errors."
            )

        # Load result
        result_img = Image.open(output_path).copy()

        # Cleanup output file
        try:
            output_path.unlink()
        except OSError:
            pass

        if progress_callback:
            progress_callback(f"SUPIR upscale complete in {upscale_time:.1f}s")

        logger.info(
            f"SUPIR upscaled {pil_image.size} → {result_img.size} "
            f"in {upscale_time:.1f}s"
        )
        return result_img

    def unload(self):
        """No-op. The subprocess manages its own lifecycle and VRAM."""
        pass
