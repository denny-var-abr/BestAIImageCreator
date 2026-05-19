"""
Image gallery sidebar — shows history of generated images as thumbnails.
"""

import os
from datetime import datetime
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QScrollArea, QPushButton, QSizePolicy, QFrame
)
from PySide6.QtCore import Qt, Signal, QSize
from PySide6.QtGui import QPixmap, QImage, QCursor

from app.core.config import MAX_GALLERY_SIZE


class GalleryThumbnail(QFrame):
    """A single thumbnail in the gallery."""

    clicked = Signal(int)  # emits index

    def __init__(self, pixmap: QPixmap, index: int, seed: int = None, elapsed: float = None, parent=None):
        super().__init__(parent)
        self.setObjectName("galleryThumbnail")
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.index = index
        self._pixmap = pixmap
        self._seed = seed
        self._elapsed = elapsed

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)

        # Thumbnail image
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb = pixmap.scaled(
            QSize(200, 200),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.image_label.setPixmap(thumb)
        layout.addWidget(self.image_label)

        # Info label
        info_parts = []
        if seed is not None:
            info_parts.append(f"Seed: {seed}")
        if elapsed is not None:
            info_parts.append(f"{elapsed:.1f}s")
        if info_parts:
            info = QLabel(" · ".join(info_parts))
            info.setObjectName("thumbnailInfo")
            info.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(info)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.index)
        super().mousePressEvent(event)


class Gallery(QWidget):
    """
    Right sidebar showing a scrollable list of generated image thumbnails.
    Clicking a thumbnail loads it into the main viewer.
    """

    image_selected = Signal(int)  # emits the index of the selected image

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("galleryPanel")
        self.setFixedWidth(240)
        self._thumbnails = []
        self._images = []  # Store (QImage, seed, elapsed) tuples
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 16, 8, 8)
        layout.setSpacing(8)

        # Header row
        header_row = QHBoxLayout()
        header = QLabel("🖼  History")
        header.setObjectName("galleryHeader")
        header_row.addWidget(header)
        header_row.addStretch()

        self.count_label = QLabel("0 images")
        self.count_label.setObjectName("galleryCount")
        header_row.addWidget(self.count_label)
        layout.addLayout(header_row)

        # Scroll area for thumbnails
        self.scroll_area = QScrollArea()
        self.scroll_area.setObjectName("galleryScrollArea")
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self.scroll_content = QWidget()
        self.scroll_content.setObjectName("galleryScrollContent")
        self.scroll_layout = QVBoxLayout(self.scroll_content)
        self.scroll_layout.setContentsMargins(0, 0, 0, 0)
        self.scroll_layout.setSpacing(8)
        self.scroll_layout.addStretch()

        self.scroll_area.setWidget(self.scroll_content)
        layout.addWidget(self.scroll_area)

        # Clear button
        self.clear_btn = QPushButton("🗑  Clear History")
        self.clear_btn.setObjectName("clearGalleryButton")
        self.clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_btn.clicked.connect(self.clear)
        layout.addWidget(self.clear_btn)

    def add_image(self, qimage: QImage, seed: int = None, elapsed: float = None):
        """Add a generated image to the gallery, evicting the oldest if at capacity."""
        # Evict oldest entry if at capacity to prevent unbounded memory growth
        if len(self._images) >= MAX_GALLERY_SIZE:
            oldest_thumb = self._thumbnails.pop(0)
            self.scroll_layout.removeWidget(oldest_thumb)
            oldest_thumb.deleteLater()
            self._images.pop(0)
            # Re-index remaining thumbnails
            for i, thumb in enumerate(self._thumbnails):
                thumb.index = i

        pixmap = QPixmap.fromImage(qimage)
        index = len(self._images)
        self._images.append((qimage, seed, elapsed))

        thumbnail = GalleryThumbnail(pixmap, index, seed, elapsed)
        thumbnail.clicked.connect(self._on_thumbnail_clicked)
        self._thumbnails.append(thumbnail)

        # Insert before the stretch
        self.scroll_layout.insertWidget(0, thumbnail)

        # Update count
        count = len(self._images)
        self.count_label.setText(f"{count} image{'s' if count != 1 else ''}")

        # Auto-scroll to the top (newest)
        self.scroll_area.verticalScrollBar().setValue(0)

    def _on_thumbnail_clicked(self, index: int):
        self.image_selected.emit(index)

    def get_image(self, index: int):
        """Get (QImage, seed, elapsed) for the given index."""
        if 0 <= index < len(self._images):
            return self._images[index]
        return None

    def clear(self):
        """Remove all thumbnails from the gallery."""
        for thumb in self._thumbnails:
            self.scroll_layout.removeWidget(thumb)
            thumb.deleteLater()
        self._thumbnails.clear()
        self._images.clear()
        self.count_label.setText("0 images")
