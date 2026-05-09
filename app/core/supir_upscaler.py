"""
SUPIR Upscaler integration.

Due to severe dependency conflicts between modern AI pipelines (FLUX) and legacy
pipelines (SUPIR), this upscaler runs SUPIR in an isolated virtual environment
via a background subprocess.

Requires 15GB of models to be downloaded via `install_supir.ps1`.
"""

import os
import time
import uuid
import logging
import subprocess
from PIL import Image
from pathlib import Path

logger = logging.getLogger(__name__)

class SupirUpscaler:
    """
    Subprocess-based integration for the SUPIR Upscaler.
    
    This class handles the lifecycle of calling the external SUPIR environment.
    It saves the input image to a temp file, invokes the `run_supir.py` bridge script
    inside `venv_supir`, and loads the result back.
    """
    
    def __init__(self):
        self.vendor_dir = Path("vendor/SUPIR")
        self.venv_python = self.vendor_dir / "venv_supir" / "Scripts" / "python.exe"
        self.run_script = self.vendor_dir / "run_supir.py"
        self.temp_dir = Path(".tempmediaStorage")
        self.temp_dir.mkdir(exist_ok=True)
        
    @property
    def is_loaded(self) -> bool:
        return True  # Always "loaded" because it runs in a subprocess
        
    def is_available(self) -> bool:
        """Check if the SUPIR environment is fully installed."""
        if not self.venv_python.exists():
            return False
        if not self.run_script.exists():
            return False
        # Checking for the actual model weights could also go here
        return True

    def load(self, progress_callback=None):
        """No-op. The model is loaded by the subprocess during upscale."""
        if not self.is_available():
            raise RuntimeError(
                "SUPIR is not fully installed. Please run `install_supir.ps1` "
                "to download the required models and set up the environment."
            )
        pass

    def upscale(
        self, 
        pil_image: Image.Image, 
        outscale: float = 4.0, 
        progress_callback=None,
        prompt: str = ""
    ) -> Image.Image:
        """
        Upscale using SUPIR by invoking the background Python process.
        """
        if not self.is_available():
            raise RuntimeError("SUPIR environment is not set up.")

        session_id = uuid.uuid4().hex[:8]
        input_path = self.temp_dir / f"supir_in_{session_id}.png"
        output_path = self.temp_dir / f"supir_out_{session_id}.png"

        # Save input
        pil_image.convert("RGB").save(input_path)

        if progress_callback:
            progress_callback(f"Running SUPIR upscale (takes 2-3 mins)...")

        upscale_start = time.time()

        # Build command
        cmd = [
            str(self.venv_python.absolute()),
            str(self.run_script.absolute()),
            "--input", str(input_path.absolute()),
            "--output", str(output_path.absolute()),
            "--upscale", str(outscale),
            "--prompt", prompt
        ]

        logger.info(f"Invoking SUPIR Subprocess: {' '.join(cmd)}")
        
        try:
            # We use subprocess.run, piping output to log it
            result = subprocess.run(
                cmd, 
                cwd=str(self.vendor_dir.absolute()),
                capture_output=True,
                text=True,
                check=True
            )
            logger.info("SUPIR Output:\n" + result.stdout)
            
        except subprocess.CalledProcessError as e:
            logger.error(f"SUPIR Subprocess failed with exit code {e.returncode}")
            logger.error(f"STDOUT:\n{e.stdout}")
            logger.error(f"STDERR:\n{e.stderr}")
            raise RuntimeError(f"SUPIR failed: {e.stderr}")
        finally:
            # Cleanup input file
            if input_path.exists():
                input_path.unlink()

        upscale_time = time.time() - upscale_start

        if not output_path.exists():
            raise FileNotFoundError("SUPIR completed but did not produce an output image.")

        # Load result
        result_img = Image.open(output_path).copy()
        
        # Cleanup output file
        output_path.unlink()

        if progress_callback:
            progress_callback(f"SUPIR upscale complete in {upscale_time:.1f}s")

        logger.info(f"SUPIR upscaled {pil_image.size} → {result_img.size} in {upscale_time:.1f}s")
        return result_img

    def unload(self):
        """No-op. Subprocess terminates automatically."""
        pass
