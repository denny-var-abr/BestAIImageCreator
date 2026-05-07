"""
BestAIImageCreator — Entry Point

A premium desktop application for generating ultra-photorealistic images
using the FLUX.1-dev model running locally on your GPU.

Usage:
    python main.py
"""

# ── Compatibility shim ────────────────────────────────────────────────────────
# BasicSR (used by Real-ESRGAN) imports from a deprecated torchvision module
# that was removed in newer versions. This shim maps the old path to the new one.
import sys
import types
import torchvision.transforms.functional as _tvf
_compat = types.ModuleType("torchvision.transforms.functional_tensor")
_compat.rgb_to_grayscale = _tvf.rgb_to_grayscale
sys.modules["torchvision.transforms.functional_tensor"] = _compat
# ──────────────────────────────────────────────────────────────────────────────

import os
import logging
from pathlib import Path

from PySide6.QtWidgets import QApplication, QSplashScreen, QLabel, QVBoxLayout, QWidget, QProgressBar
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont, QColor, QPalette, QIcon

from app.core.config import APP_DISPLAY_NAME, APP_VERSION, ASSETS_DIR, APP_ROOT
from app.main_window import MainWindow


def setup_logging():
    """Configure application logging."""
    log_dir = APP_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(log_dir / "app.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def load_stylesheet() -> str:
    """Load the QSS theme stylesheet."""
    theme_path = Path(__file__).parent / "app" / "styles" / "theme.qss"
    if theme_path.exists():
        return theme_path.read_text(encoding="utf-8")
    return ""


class SplashWidget(QWidget):
    """
    Custom splash screen shown while the application initializes.
    Shows a premium branded loading screen.
    """

    def __init__(self):
        super().__init__()
        self.setObjectName("splashWidget")
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setFixedSize(480, 320)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(40, 40, 40, 40)
        layout.setSpacing(12)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # Decorative element
        star = QLabel("✦")
        star.setAlignment(Qt.AlignmentFlag.AlignCenter)
        star.setStyleSheet("font-size: 48px; color: #4361ee;")
        layout.addWidget(star)

        # Title
        title = QLabel(APP_DISPLAY_NAME)
        title.setObjectName("splashTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        # Subtitle
        subtitle = QLabel(f"v{APP_VERSION} · Powered by FLUX.1-dev")
        subtitle.setObjectName("splashSubtitle")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(subtitle)

        layout.addSpacing(20)

        # Progress bar
        self.progress = QProgressBar()
        self.progress.setFixedHeight(6)
        self.progress.setTextVisible(False)
        self.progress.setMaximum(0)  # Indeterminate
        layout.addWidget(self.progress)

        # Status label
        self.status_label = QLabel("Initializing...")
        self.status_label.setObjectName("splashStatus")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.status_label)

        # Center on screen
        self._center_on_screen()

    def _center_on_screen(self):
        screen = QApplication.primaryScreen()
        if screen:
            geo = screen.availableGeometry()
            x = (geo.width() - self.width()) // 2
            y = (geo.height() - self.height()) // 2
            self.move(x, y)

    def set_status(self, text: str):
        self.status_label.setText(text)


def main():
    """Application entry point."""
    setup_logging()
    logger = logging.getLogger(__name__)
    logger.info(f"Starting {APP_DISPLAY_NAME} v{APP_VERSION}")

    # High DPI support
    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "1"

    app = QApplication(sys.argv)
    app.setApplicationName(APP_DISPLAY_NAME)
    app.setApplicationVersion(APP_VERSION)

    # Load the theme
    stylesheet = load_stylesheet()
    if stylesheet:
        app.setStyleSheet(stylesheet)

    # Show splash screen
    splash = SplashWidget()
    splash.show()
    app.processEvents()

    splash.set_status("Loading application...")
    app.processEvents()

    # Create main window
    window = MainWindow()

    # Transition from splash to main window
    def show_main():
        splash.close()
        window.showMaximized()

    QTimer.singleShot(1500, show_main)

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
