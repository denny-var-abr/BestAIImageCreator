"""
Image viewer widget — displays generated images with zoom and save support.
"""

import os
from datetime import datetime
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QScrollArea,
    QSizePolicy, QFileDialog, QMenu, QApplication
)
from PySide6.QtCore import Qt, Signal, QSize
from PySide6.QtGui import QPixmap, QImage, QPainter, QAction

from app.core.config import OUTPUT_DIR

# Map file extensions to Qt image format strings
_EXT_TO_FORMAT = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".bmp": "BMP",
    ".webp": "WEBP",
}


class ImageViewer(QWidget):
    """
    Central image display area.

    Shows the generated image scaled to fit with optional zoom.
    Right-click context menu for save/copy actions.
    """

    image_saved = Signal(str)  # emits the save path

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("imageViewer")
        self._current_pixmap = None
        self._current_qimage = None  # Original full-res QImage for DPI-safe saving
        self._current_seed = None
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Scroll area for the image
        self.scroll_area = QScrollArea()
        self.scroll_area.setObjectName("imageScrollArea")
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # Image label
        self.image_label = QLabel()
        self.image_label.setObjectName("imageLabel")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.image_label.setMinimumSize(400, 400)

        # Placeholder text
        self._show_placeholder()

        self.scroll_area.setWidget(self.image_label)
        layout.addWidget(self.scroll_area)

        # Context menu
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_context_menu)

    def _show_placeholder(self):
        """Show the empty state placeholder."""
        self.image_label.setText(
            "<div style='text-align: center; color: #6b7280; padding: 60px;'>"
            "<p style='font-size: 48px; margin-bottom: 16px;'>✦</p>"
            "<p style='font-size: 18px; font-weight: 600;'>Your creation awaits</p>"
            "<p style='font-size: 13px; margin-top: 8px;'>Enter a prompt below and click Generate</p>"
            "</div>"
        )
        self._current_pixmap = None

    def display_image(self, qimage: QImage, seed: int = None):
        """Display a generated QImage in the viewer."""
        self._current_qimage = qimage  # Keep original for DPI-safe saving
        self._current_pixmap = QPixmap.fromImage(qimage)
        self._current_seed = seed
        self._update_display()

    def _update_display(self):
        """Scale and display the current pixmap to fit the viewer."""
        if self._current_pixmap is None:
            return

        # Scale to fit while maintaining aspect ratio
        available_size = self.scroll_area.viewport().size()
        scaled = self._current_pixmap.scaled(
            available_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.image_label.setPixmap(scaled)

    def resizeEvent(self, event):
        """Re-scale image when the window is resized."""
        super().resizeEvent(event)
        if self._current_pixmap:
            self._update_display()

    def _show_context_menu(self, pos):
        """Right-click context menu for the image."""
        if self._current_pixmap is None:
            return

        menu = QMenu(self)
        menu.setObjectName("imageContextMenu")

        save_action = QAction("💾  Save Image", self)
        save_action.triggered.connect(self.save_image)
        menu.addAction(save_action)

        copy_action = QAction("📋  Copy to Clipboard", self)
        copy_action.triggered.connect(self.copy_to_clipboard)
        menu.addAction(copy_action)

        save_as_action = QAction("📁  Save As...", self)
        save_as_action.triggered.connect(self.save_image_as)
        menu.addAction(save_as_action)

        menu.exec(self.mapToGlobal(pos))

    def save_image(self) -> str:
        """Auto-save the current image to the output directory at full resolution."""
        if self._current_qimage is None:
            return ""

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        seed_str = f"_seed{self._current_seed}" if self._current_seed is not None else ""
        filename = f"flux_{timestamp}{seed_str}.png"
        filepath = str(OUTPUT_DIR / filename)

        # Save from QImage (not QPixmap) to avoid DPI scaling on High-DPI displays
        self._current_qimage.save(filepath, "PNG")
        self.image_saved.emit(filepath)
        return filepath

    def save_image_as(self):
        """Save with a file dialog, inferring format from the chosen extension."""
        if self._current_qimage is None:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_name = f"flux_{timestamp}.png"

        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Save Image",
            str(OUTPUT_DIR / default_name),
            "PNG Files (*.png);;JPEG Files (*.jpg);;All Files (*)",
        )
        if filepath:
            ext = os.path.splitext(filepath)[1].lower()
            fmt = _EXT_TO_FORMAT.get(ext, "PNG")
            self._current_qimage.save(filepath, fmt)
            self.image_saved.emit(filepath)

    def copy_to_clipboard(self):
        """Copy the current full-resolution image to the system clipboard."""
        if self._current_qimage is None:
            return
        clipboard = QApplication.clipboard()
        clipboard.setImage(self._current_qimage)

    def has_image(self) -> bool:
        return self._current_qimage is not None
