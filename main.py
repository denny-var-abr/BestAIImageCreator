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
try:
    import torchvision.transforms.functional as _tvf
    _compat = types.ModuleType("torchvision.transforms.functional_tensor")
    _compat.rgb_to_grayscale = _tvf.rgb_to_grayscale
    sys.modules["torchvision.transforms.functional_tensor"] = _compat
except ImportError:
    pass  # torchvision not yet installed; shim will be applied when upscaler loads
# ──────────────────────────────────────────────────────────────────────────────

import logging

from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget, QProgressBar
from PySide6.QtCore import Qt, QTimer

from app.core.config import APP_DISPLAY_NAME, APP_VERSION, APP_ROOT
from app.main_window import MainWindow


def setup_logging():
    """Configure application logging with rotation to prevent unbounded growth."""
    from logging.handlers import RotatingFileHandler

    log_dir = APP_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    # Rotating file handler: max 5 MB per file, keep 3 backups
    file_handler = RotatingFileHandler(
        log_dir / "app.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logging.basicConfig(
        level=logging.INFO,
        handlers=[file_handler, stream_handler],
    )


def load_stylesheet() -> str:
    """Load the QSS theme stylesheet."""
    theme_path = APP_ROOT / "app" / "styles" / "theme.qss"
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

    def showEvent(self, event):
        """Re-center when shown, ensuring screen geometry is available."""
        super().showEvent(event)
        self._center_on_screen()

    def set_status(self, text: str):
        self.status_label.setText(text)


def main():
    """Application entry point."""
    setup_logging()
    logger = logging.getLogger(__name__)
    logger.info(f"Starting {APP_DISPLAY_NAME} v{APP_VERSION}")

    # Qt6/PySide6 has high-DPI scaling always enabled.
    # Use PassThrough rounding for crisp rendering on fractional-scale displays.
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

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
