"""
Prompt input panel — the main text input area with generate button.
"""

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTextEdit,
    QPushButton, QLabel, QSizePolicy
)
from PySide6.QtCore import Signal, Qt
from PySide6.QtGui import QFont, QKeySequence, QShortcut


class PromptPanel(QWidget):
    """
    Bottom panel containing the prompt text input and generate button.
    Emits generate_requested when the user submits a prompt.
    """

    generate_requested = Signal(str)  # emits the prompt text

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("promptPanel")
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # Label
        label = QLabel("Describe your image")
        label.setObjectName("promptLabel")
        layout.addWidget(label)

        # Input row
        input_row = QHBoxLayout()
        input_row.setSpacing(12)

        # Prompt text input
        self.prompt_input = QTextEdit()
        self.prompt_input.setObjectName("promptInput")
        self.prompt_input.setPlaceholderText(
            "A photorealistic portrait of an astronaut exploring a bioluminescent cave, "
            "dramatic lighting, ultra detailed, 8K..."
        )
        self.prompt_input.setMinimumHeight(80)
        self.prompt_input.setMaximumHeight(120)
        self.prompt_input.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.prompt_input.setAcceptRichText(False)
        input_row.addWidget(self.prompt_input)

        # Generate button (vertical layout for button + shortcut hint)
        btn_layout = QVBoxLayout()
        btn_layout.setSpacing(4)

        self.generate_btn = QPushButton("✦  Generate")
        self.generate_btn.setObjectName("generateButton")
        self.generate_btn.setMinimumWidth(160)
        self.generate_btn.setMinimumHeight(80)
        self.generate_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.generate_btn.clicked.connect(self._on_generate)
        btn_layout.addWidget(self.generate_btn)

        shortcut_label = QLabel("Ctrl+Enter")
        shortcut_label.setObjectName("shortcutLabel")
        shortcut_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        btn_layout.addWidget(shortcut_label)

        input_row.addLayout(btn_layout)
        layout.addLayout(input_row)

        # Keyboard shortcut: Ctrl+Enter to generate
        shortcut = QShortcut(QKeySequence("Ctrl+Return"), self)
        shortcut.activated.connect(self._on_generate)

    def _on_generate(self):
        prompt = self.prompt_input.toPlainText().strip()
        if prompt:
            self.generate_requested.emit(prompt)

    def set_generating(self, is_generating: bool):
        """Toggle the UI state between generating and idle."""
        if is_generating:
            self.generate_btn.setText("⏳  Generating...")
            self.generate_btn.setEnabled(False)
            self.prompt_input.setReadOnly(True)
            self.generate_btn.setObjectName("generateButtonDisabled")
        else:
            self.generate_btn.setText("✦  Generate")
            self.generate_btn.setEnabled(True)
            self.prompt_input.setReadOnly(False)
            self.generate_btn.setObjectName("generateButton")

        # Force style refresh
        self.generate_btn.style().unpolish(self.generate_btn)
        self.generate_btn.style().polish(self.generate_btn)

    def get_prompt(self) -> str:
        return self.prompt_input.toPlainText().strip()

    def clear_prompt(self):
        self.prompt_input.clear()
