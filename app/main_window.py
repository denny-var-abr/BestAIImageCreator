"""
Main application window — assembles all widgets and orchestrates generation.
"""

import os
import logging
from datetime import datetime
from pathlib import Path

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QStatusBar, QProgressBar, QLabel, QSplitter, QMessageBox
)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap, QImage

from app.core.config import (
    APP_DISPLAY_NAME, APP_VERSION,
    WINDOW_MIN_WIDTH, WINDOW_MIN_HEIGHT, OUTPUT_DIR
)
from app.core.pipeline import FluxPipelineManager
from app.core.upscaler import Upscaler
from app.workers.generator import GeneratorWorker, PipelineLoaderWorker, pil_to_qimage
from app.widgets.prompt_panel import PromptPanel
from app.widgets.image_viewer import ImageViewer
from app.widgets.settings_panel import SettingsPanel
from app.widgets.gallery import Gallery

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """
    The main application window.

    Layout:
    ┌─────────────┬──────────────────────────────┬────────────┐
    │  Settings   │                              │  Gallery   │
    │  Panel      │     Image Viewer             │  Panel     │
    │  (Left)     │     (Center)                 │  (Right)   │
    │             │                              │            │
    ├─────────────┴──────────────────────────────┴────────────┤
    │  Prompt Panel (Bottom)                                  │
    ├─────────────────────────────────────────────────────────┤
    │  Status Bar                                             │
    └─────────────────────────────────────────────────────────┘
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"{APP_DISPLAY_NAME} v{APP_VERSION}")
        self.setMinimumSize(WINDOW_MIN_WIDTH, WINDOW_MIN_HEIGHT)

        # Core components
        self._pipeline_manager = FluxPipelineManager()
        self._upscaler = Upscaler()
        self._generator_worker = None
        self._loader_worker = None
        self._is_generating = False
        self._last_pil_image = None  # Store PIL image for upscaling/saving

        self._setup_ui()
        self._connect_signals()

        # Start loading the model in the background
        QTimer.singleShot(500, self._load_model)

    def _setup_ui(self):
        """Build the complete UI layout."""
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # ── Top Area: Settings | Viewer | Gallery ──
        content_layout = QHBoxLayout()
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(0)

        # Left: Settings panel
        self.settings_panel = SettingsPanel()
        content_layout.addWidget(self.settings_panel)

        # Center: Image viewer
        self.image_viewer = ImageViewer()
        content_layout.addWidget(self.image_viewer, stretch=1)

        # Right: Gallery
        self.gallery = Gallery()
        content_layout.addWidget(self.gallery)

        main_layout.addLayout(content_layout, stretch=1)

        # ── Bottom: Prompt Panel ──
        self.prompt_panel = PromptPanel()
        main_layout.addWidget(self.prompt_panel)

        # ── Status Bar ──
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)

        # Progress bar in status bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(200)
        self.progress_bar.setFixedHeight(12)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("%v/%m steps")
        self.progress_bar.hide()
        self.status_bar.addPermanentWidget(self.progress_bar)

        # Status label
        self.status_label = QLabel("Loading model...")
        self.status_bar.addWidget(self.status_label)

        # Timer label
        self.timer_label = QLabel("")
        self.status_bar.addPermanentWidget(self.timer_label)

    def _connect_signals(self):
        """Connect widget signals to handlers."""
        # Prompt panel
        self.prompt_panel.generate_requested.connect(self._on_generate)

        # Gallery
        self.gallery.image_selected.connect(self._on_gallery_select)

        # Image viewer
        self.image_viewer.image_saved.connect(
            lambda path: self.status_label.setText(f"Saved: {path}")
        )

    # ── Model Loading ────────────────────────────────────────────

    def _load_model(self):
        """Load the FLUX pipeline in a background thread."""
        self.status_label.setText("⏳ Loading FLUX.1-dev model... (first run downloads ~34 GB)")
        self.prompt_panel.set_generating(True)

        self._loader_worker = PipelineLoaderWorker(self._pipeline_manager)
        self._loader_worker.status_update.connect(self._on_load_status)
        self._loader_worker.finished_loading.connect(self._on_load_finished)
        self._loader_worker.start()

    def _on_load_status(self, message: str):
        self.status_label.setText(f"⏳ {message}")

    def _on_load_finished(self, success: bool, message: str):
        if success:
            self.status_label.setText(f"✅ {message} — Ready to generate!")
            self.prompt_panel.set_generating(False)

            # Show GPU info in settings
            self.settings_panel.set_gpu_info(
                self._pipeline_manager.device_name,
                self._pipeline_manager.vram_total_gb,
            )
        else:
            self.status_label.setText(f"❌ {message}")
            self.prompt_panel.set_generating(False)
            QMessageBox.critical(
                self, "Model Load Error",
                f"Failed to load the FLUX.1-dev model.\n\n{message}\n\n"
                "Make sure you have:\n"
                "1. A HuggingFace account\n"
                "2. Accepted the FLUX.1-dev license\n"
                "3. Run 'huggingface-cli login' in your terminal"
            )

    # ── Image Generation ─────────────────────────────────────────

    def _on_generate(self, prompt: str):
        """Handle the generate button click."""
        if self._is_generating:
            return
        if not self._pipeline_manager.is_loaded:
            self.status_label.setText("⚠️ Model not loaded yet. Please wait...")
            return

        self._is_generating = True
        self.prompt_panel.set_generating(True)

        # Get settings
        width, height = self.settings_panel.get_resolution()
        steps = self.settings_panel.get_steps()
        guidance = self.settings_panel.get_guidance_scale()
        seed = self.settings_panel.get_seed()

        # Set up progress bar
        self.progress_bar.setMaximum(steps)
        self.progress_bar.setValue(0)
        self.progress_bar.show()
        self.status_label.setText(f"🎨 Generating {width}×{height} image...")

        # Create and configure worker
        self._generator_worker = GeneratorWorker(self._pipeline_manager)
        self._generator_worker.configure(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance,
            seed=seed,
        )

        # Connect signals
        self._generator_worker.step_progress.connect(self._on_step_progress)
        self._generator_worker.generation_finished.connect(self._on_generation_finished)
        self._generator_worker.generation_error.connect(self._on_generation_error)

        self._generator_worker.start()

    def _on_step_progress(self, current: int, total: int):
        self.progress_bar.setValue(current)
        self.status_label.setText(f"🎨 Generating... Step {current}/{total}")

    def _on_generation_finished(self, qimage: QImage, seed: int, elapsed: float):
        """Handle completed generation — display, auto-save, and add to gallery."""
        # Check if upscaling is requested
        upscale_enabled = self.settings_panel.get_upscale_enabled()

        if upscale_enabled:
            self.status_label.setText("⬆ Upscaling to 4K with Real-ESRGAN...")
            self.progress_bar.setMaximum(0)  # Indeterminate
            try:
                # Convert QImage back to PIL for upscaling
                from PIL import Image
                import numpy as np

                # QImage to PIL
                qimg = qimage.convertToFormat(QImage.Format.Format_RGBA8888)
                width = qimg.width()
                height = qimg.height()
                ptr = qimg.bits()
                arr = np.frombuffer(ptr, dtype=np.uint8).reshape(height, width, 4)
                pil_image = Image.fromarray(arr[:, :, :3])  # Drop alpha

                # Upscale
                upscaled_pil = self._upscaler.upscale(
                    pil_image,
                    outscale=4.0,
                    progress_callback=lambda msg: self.status_label.setText(f"⬆ {msg}")
                )

                # Convert back to QImage
                qimage = pil_to_qimage(upscaled_pil)

                # Save the upscaled version
                self._last_pil_image = upscaled_pil

            except Exception as e:
                logger.error(f"Upscaling failed: {e}")
                self.status_label.setText(f"⚠️ Upscaling failed: {e} — showing original image")

        # Display in viewer
        self.image_viewer.display_image(qimage, seed)

        # Update seed display
        self.settings_panel.set_seed_display(seed)

        # Auto-save
        save_path = self.image_viewer.save_image()

        # Add to gallery
        self.gallery.add_image(qimage, seed, elapsed)

        # Update status
        self.progress_bar.hide()
        size_info = f"{qimage.width()}×{qimage.height()}"
        self.status_label.setText(
            f"✅ Generated in {elapsed:.1f}s · Seed: {seed} · {size_info} · Saved to {os.path.basename(save_path)}"
        )
        self.timer_label.setText(f"VRAM: {self._pipeline_manager.vram_used_gb:.1f} GB")

        # Reset state
        self._is_generating = False
        self.prompt_panel.set_generating(False)

    def _on_generation_error(self, error_msg: str):
        """Handle generation errors."""
        self.progress_bar.hide()
        self.status_label.setText(f"❌ {error_msg}")
        self._is_generating = False
        self.prompt_panel.set_generating(False)
        logger.error(f"Generation error: {error_msg}")

    # ── Gallery Selection ────────────────────────────────────────

    def _on_gallery_select(self, index: int):
        """Load a previously generated image from the gallery."""
        data = self.gallery.get_image(index)
        if data:
            qimage, seed, elapsed = data
            self.image_viewer.display_image(qimage, seed)
            if seed is not None:
                self.settings_panel.set_seed_display(seed)
            self.status_label.setText(
                f"📷 Viewing image #{index + 1} · Seed: {seed}"
            )

    # ── Cleanup ──────────────────────────────────────────────────

    def closeEvent(self, event):
        """Clean up resources on window close."""
        if self._generator_worker and self._generator_worker.isRunning():
            self._generator_worker.quit()
            self._generator_worker.wait(3000)
        if self._loader_worker and self._loader_worker.isRunning():
            self._loader_worker.quit()
            self._loader_worker.wait(3000)

        self._pipeline_manager.unload()
        self._upscaler.unload()
        super().closeEvent(event)
