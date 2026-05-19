import subprocess
import threading
import os
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, 
    QPushButton, QTextEdit, QProgressBar
)
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QFont, QTextCursor

class SupirDownloadWorker(QThread):
    """Background worker to run install_supir.ps1 and capture output."""
    output_ready = Signal(str)
    finished_with_code = Signal(int)

    def __init__(self):
        super().__init__()
        self._process = None

    def run(self):
        script_path = "install_supir.ps1"
        if not os.path.exists(script_path):
            self.output_ready.emit(f"ERROR: Cannot find {script_path}")
            self.finished_with_code.emit(1)
            return

        # Start PowerShell to run the script
        cmd = ["powershell", "-ExecutionPolicy", "Bypass", "-File", script_path]
        
        try:
            # We must use universal_newlines=True (text=True) and bufsize=1 (line buffered)
            # to get real-time output.
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,  # Merge stderr into stdout
                text=True,
                bufsize=1,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            )

            # Read line by line as they come in
            for line in self._process.stdout:
                self.output_ready.emit(line.rstrip())

            self._process.wait()
            self.finished_with_code.emit(self._process.returncode)

        except Exception as e:
            self.output_ready.emit(f"ERROR: Failed to start installer: {e}")
            self.finished_with_code.emit(1)

    def stop(self):
        if self._process and self._process.poll() is None:
            self._process.kill()


class SupirDownloadDialog(QDialog):
    """Dialog to handle downloading the ~15GB SUPIR models."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("SUPIR Upscaler Setup")
        self.setMinimumSize(700, 500)
        self.setModal(True)
        self._worker = None
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        # Warning Header
        header = QLabel("⚠️ SUPIR Models Required")
        header.setStyleSheet("font-size: 18px; font-weight: bold; color: #ffaa00;")
        layout.addWidget(header)

        desc = QLabel(
            "The Ultra (SUPIR) upscaler requires approximately <b>15 GB</b> of model weights to function.<br>"
            "This is a one-time download. Please ensure you have a stable internet connection and enough disk space.<br><br>"
            "This will download:<br>"
            "• SDXL Base Model (~6.5 GB)<br>"
            "• SUPIR-v0Q Weights (~6 GB)<br>"
            "• Dual CLIP Encoders (~3 GB)"
        )
        desc.setWordWrap(True)
        layout.addWidget(desc)

        layout.addSpacing(10)

        # Output Log Console
        self.console = QTextEdit()
        self.console.setReadOnly(True)
        # Use a monospace font for terminal feel
        font = QFont("Consolas")
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.console.setFont(font)
        self.console.setStyleSheet("background-color: #1e1e1e; color: #d4d4d4; padding: 5px;")
        layout.addWidget(self.console)

        # Indeterminate Progress Bar (hidden initially)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0) # Indeterminate
        self.progress_bar.hide()
        layout.addWidget(self.progress_bar)

        # Buttons
        btn_layout = QHBoxLayout()
        
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.reject)
        
        self.btn_start = QPushButton("Start Download (15 GB)")
        self.btn_start.setStyleSheet("background-color: #005fb8; font-weight: bold;")
        self.btn_start.clicked.connect(self._start_download)

        btn_layout.addStretch()
        btn_layout.addWidget(self.btn_cancel)
        btn_layout.addWidget(self.btn_start)
        
        layout.addLayout(btn_layout)

    def _start_download(self):
        self.btn_start.setEnabled(False)
        self.btn_cancel.setEnabled(False) # Prevent canceling midway cleanly for now
        self.progress_bar.show()
        self.console.clear()
        self.append_text("Starting SUPIR environment setup...")

        self._worker = SupirDownloadWorker()
        self._worker.output_ready.connect(self.append_text)
        self._worker.finished_with_code.connect(self._on_download_finished)
        self._worker.start()

    def append_text(self, text: str):
        self.console.append(text)
        # Auto-scroll to bottom
        scrollbar = self.console.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _on_download_finished(self, returncode: int):
        self.progress_bar.hide()
        self.btn_cancel.setEnabled(True)
        
        if returncode == 0:
            self.append_text("\n✅ SUCCESS: SUPIR models downloaded and environment configured!")
            self.btn_cancel.setText("Close")
            # Automatically accept after 2 seconds
            import PySide6.QtCore as QtCore
            QtCore.QTimer.singleShot(2000, self.accept)
        else:
            self.append_text(f"\n❌ ERROR: Installation failed with exit code {returncode}.")
            self.btn_start.setEnabled(True)
            self.btn_start.setText("Retry Download")

    def reject(self):
        if self._worker and self._worker.isRunning():
            self._worker.stop()
            self._worker.wait()
        super().reject()
