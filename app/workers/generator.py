"""
Background worker thread for image generation.

Runs FLUX inference off the main GUI thread to keep the UI responsive.
Communicates progress and results back via Qt Signals.
"""

import time
import logging
import traceback
from PySide6.QtCore import QThread, Signal, QMutex
from PySide6.QtGui import QImage
from PIL import Image

from app.core.pipeline import FluxPipelineManager

logger = logging.getLogger(__name__)


def pil_to_qimage(pil_image: Image.Image) -> QImage:
    """Convert a PIL Image to a Qt QImage."""
    pil_image = pil_image.convert("RGBA")
    data = pil_image.tobytes("raw", "RGBA")
    qimage = QImage(data, pil_image.width, pil_image.height, QImage.Format.Format_RGBA8888)
    # QImage doesn't own the data, so we need to make a deep copy
    return qimage.copy()


class PipelineLoaderWorker(QThread):
    """Worker thread that loads the FLUX pipeline in the background."""

    status_update = Signal(str)
    finished_loading = Signal(bool, str)  # (success, message)

    def __init__(self, pipeline_manager: FluxPipelineManager, parent=None):
        super().__init__(parent)
        self._pipeline_manager = pipeline_manager

    def run(self):
        try:
            self._pipeline_manager.load_pipeline(
                progress_callback=lambda msg: self.status_update.emit(msg)
            )
            self.finished_loading.emit(True, "Model loaded successfully!")
        except Exception as e:
            error_msg = f"Failed to load model: {str(e)}"
            logger.error(f"{error_msg}\n{traceback.format_exc()}")
            self.finished_loading.emit(False, error_msg)


class GeneratorWorker(QThread):
    """
    Worker thread for running FLUX image generation.

    Emits signals for progress tracking and delivers the final
    generated image back to the main thread.
    """

    # Signals
    generation_started = Signal()
    step_progress = Signal(int, int)     # (current_step, total_steps)
    generation_finished = Signal(object, int, float)  # (QImage, seed, elapsed_seconds)
    generation_error = Signal(str)       # error message

    def __init__(self, pipeline_manager: FluxPipelineManager, parent=None):
        super().__init__(parent)
        self._pipeline_manager = pipeline_manager
        self._mutex = QMutex()

        # Generation parameters (set before calling start())
        self.prompt = ""
        self.width = 1024
        self.height = 1024
        self.num_inference_steps = 28
        self.guidance_scale = 3.5
        self.max_sequence_length = 512
        self.seed = -1

    def configure(
        self,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int = 28,
        guidance_scale: float = 3.5,
        max_sequence_length: int = 512,
        seed: int = -1,
    ):
        """Configure the generation parameters before starting the thread."""
        self._mutex.lock()
        self.prompt = prompt
        self.width = width
        self.height = height
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.max_sequence_length = max_sequence_length
        self.seed = seed
        self._mutex.unlock()

    def run(self):
        """Execute the image generation in the background thread."""
        self.generation_started.emit()
        start_time = time.time()

        try:
            self._mutex.lock()
            prompt = self.prompt
            width = self.width
            height = self.height
            steps = self.num_inference_steps
            guidance = self.guidance_scale
            max_seq = self.max_sequence_length
            seed = self.seed
            self._mutex.unlock()

            if not prompt.strip():
                self.generation_error.emit("Prompt cannot be empty.")
                return

            logger.info(f"Starting generation: '{prompt[:80]}...'")

            # Run inference with progress callback
            pil_image, used_seed = self._pipeline_manager.generate(
                prompt=prompt,
                width=width,
                height=height,
                num_inference_steps=steps,
                guidance_scale=guidance,
                max_sequence_length=max_seq,
                seed=seed,
                progress_callback=lambda step, total: self.step_progress.emit(step, total),
            )

            elapsed = time.time() - start_time

            # Convert PIL image to QImage for the GUI
            qimage = pil_to_qimage(pil_image)

            self.generation_finished.emit(qimage, used_seed, elapsed)
            logger.info(f"Generation complete in {elapsed:.1f}s (seed={used_seed})")

        except Exception as e:
            error_msg = f"Generation failed: {str(e)}"
            logger.error(f"{error_msg}\n{traceback.format_exc()}")
            self.generation_error.emit(error_msg)
