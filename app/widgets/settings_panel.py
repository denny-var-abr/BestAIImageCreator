"""
Settings panel — sidebar with generation parameters.
"""

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QSlider, QSpinBox, QDoubleSpinBox, QComboBox,
    QPushButton, QFrame, QSizePolicy, QLineEdit
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QIntValidator

from app.core.config import GenerationConfig, UPSCALE_TARGETS, UPSCALE_TARGET_DEFAULT, SUPIR_DEFAULT_STEPS


class SettingsDivider(QFrame):
    """A horizontal divider line for visual grouping."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.HLine)
        self.setObjectName("settingsDivider")


class SettingsPanel(QWidget):
    """
    Left sidebar containing all generation settings:
    - Resolution / aspect ratio
    - Number of inference steps
    - Guidance scale (CFG)
    - Seed control
    """

    settings_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("settingsPanel")
        self.setFixedWidth(280)
        self._defaults = GenerationConfig()
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(6)

        # ── Header ──
        header = QLabel("⚙  Generation Settings")
        header.setObjectName("settingsHeader")
        layout.addWidget(header)

        layout.addWidget(SettingsDivider())
        layout.addSpacing(4)

        # ── Resolution ──
        layout.addWidget(self._make_label("Resolution"))
        self.resolution_combo = QComboBox()
        self.resolution_combo.setObjectName("resolutionCombo")
        for label in self._defaults.RESOLUTION_LABELS:
            self.resolution_combo.addItem(label)
        self.resolution_combo.setCurrentIndex(3)  # Default: 1280x720 Landscape 16:9
        self.resolution_combo.currentIndexChanged.connect(lambda: self.settings_changed.emit())
        layout.addWidget(self.resolution_combo)

        layout.addSpacing(12)

        # ── Inference Steps ──
        layout.addWidget(self._make_label("Inference Steps"))
        steps_row = QHBoxLayout()
        self.steps_slider = QSlider(Qt.Orientation.Horizontal)
        self.steps_slider.setObjectName("stepsSlider")
        self.steps_slider.setMinimum(4)
        self.steps_slider.setMaximum(50)
        self.steps_slider.setValue(self._defaults.num_inference_steps)
        self.steps_slider.setTickInterval(1)

        self.steps_value = QSpinBox()
        self.steps_value.setObjectName("stepsSpinBox")
        self.steps_value.setMinimum(4)
        self.steps_value.setMaximum(50)
        self.steps_value.setValue(self._defaults.num_inference_steps)
        self.steps_value.setFixedWidth(60)

        # Sync slider and spinbox
        self.steps_slider.valueChanged.connect(self.steps_value.setValue)
        self.steps_value.valueChanged.connect(self.steps_slider.setValue)
        self.steps_slider.valueChanged.connect(lambda: self.settings_changed.emit())

        steps_row.addWidget(self.steps_slider)
        steps_row.addWidget(self.steps_value)
        layout.addLayout(steps_row)

        steps_hint = QLabel("More steps = higher quality, slower generation")
        steps_hint.setObjectName("settingsHint")
        steps_hint.setWordWrap(True)
        layout.addWidget(steps_hint)

        layout.addSpacing(12)

        # ── Guidance Scale ──
        layout.addWidget(self._make_label("Guidance Scale"))
        guidance_row = QHBoxLayout()
        self.guidance_slider = QSlider(Qt.Orientation.Horizontal)
        self.guidance_slider.setObjectName("guidanceSlider")
        self.guidance_slider.setMinimum(10)   # represents 1.0
        self.guidance_slider.setMaximum(100)  # represents 10.0
        self.guidance_slider.setValue(int(self._defaults.guidance_scale * 10))

        self.guidance_value = QDoubleSpinBox()
        self.guidance_value.setObjectName("guidanceSpinBox")
        self.guidance_value.setMinimum(1.0)
        self.guidance_value.setMaximum(10.0)
        self.guidance_value.setSingleStep(0.1)
        self.guidance_value.setDecimals(1)
        self.guidance_value.setValue(self._defaults.guidance_scale)
        self.guidance_value.setFixedWidth(70)

        # Sync slider and spinbox (slider uses int * 10)
        self.guidance_slider.valueChanged.connect(
            lambda v: self.guidance_value.setValue(v / 10.0)
        )
        self.guidance_value.valueChanged.connect(
            lambda v: self.guidance_slider.setValue(int(v * 10))
        )
        self.guidance_slider.valueChanged.connect(lambda: self.settings_changed.emit())

        guidance_row.addWidget(self.guidance_slider)
        guidance_row.addWidget(self.guidance_value)
        layout.addLayout(guidance_row)

        guidance_hint = QLabel("Higher = follows prompt more closely")
        guidance_hint.setObjectName("settingsHint")
        guidance_hint.setWordWrap(True)
        layout.addWidget(guidance_hint)

        layout.addSpacing(12)

        # ── Seed ──
        layout.addWidget(self._make_label("Seed"))
        seed_row = QHBoxLayout()
        self.seed_input = QLineEdit()
        self.seed_input.setObjectName("seedInput")
        self.seed_input.setPlaceholderText("Random")
        self.seed_input.setFixedWidth(120)
        self.seed_input.setValidator(QIntValidator(0, 2147483647))  # Non-negative integers only

        self.random_seed_btn = QPushButton("🎲")
        self.random_seed_btn.setObjectName("randomSeedButton")
        self.random_seed_btn.setToolTip("Use random seed")
        self.random_seed_btn.setFixedSize(36, 36)
        self.random_seed_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.random_seed_btn.clicked.connect(self._randomize_seed)

        seed_row.addWidget(self.seed_input)
        seed_row.addWidget(self.random_seed_btn)
        seed_row.addStretch()
        layout.addLayout(seed_row)

        seed_hint = QLabel("Set a seed for reproducible results, or leave blank for random")
        seed_hint.setObjectName("settingsHint")
        seed_hint.setWordWrap(True)
        layout.addWidget(seed_hint)

        layout.addSpacing(12)

        # ── Upscaler ──
        layout.addWidget(self._make_label("Upscaler"))
        self.upscaler_combo = QComboBox()
        self.upscaler_combo.setObjectName("upscalerCombo")
        self.upscaler_combo.addItem("None — No upscaling")
        self.upscaler_combo.addItem("⚡ Fast (Real-ESRGAN)")
        self.upscaler_combo.addItem("✦ Quality (Aura-SR) — enhanced detail")
        self.upscaler_combo.addItem("🔥 Ultra (SUPIR) — highest quality")
        self.upscaler_combo.setCurrentIndex(0)
        self.upscaler_combo.currentIndexChanged.connect(self._on_upscaler_changed)
        layout.addWidget(self.upscaler_combo)

        upscale_hint = QLabel(
            "Fast: basic upscale. Quality: enhances detail. "
            "Ultra: photorealistic upscaling (unloads FLUX temporarily)."
        )
        upscale_hint.setObjectName("settingsHint")
        upscale_hint.setWordWrap(True)
        layout.addWidget(upscale_hint)

        # ── Upscale Target Resolution (visible when upscaler != None) ──
        self.upscale_target_label = self._make_label("Target Resolution")
        layout.addWidget(self.upscale_target_label)
        self.upscale_target_combo = QComboBox()
        self.upscale_target_combo.setObjectName("upscaleTargetCombo")
        for label, _ in UPSCALE_TARGETS:
            self.upscale_target_combo.addItem(label)
        self.upscale_target_combo.setCurrentIndex(UPSCALE_TARGET_DEFAULT)
        self.upscale_target_combo.currentIndexChanged.connect(lambda: self.settings_changed.emit())
        layout.addWidget(self.upscale_target_combo)

        target_hint = QLabel("Output resolution after upscaling")
        target_hint.setObjectName("settingsHint")
        target_hint.setWordWrap(True)
        self.upscale_target_hint = target_hint
        layout.addWidget(target_hint)

        # ── SUPIR Quality Steps (visible only when SUPIR is selected) ──
        self.supir_steps_label = self._make_label("SUPIR Quality")
        layout.addWidget(self.supir_steps_label)
        supir_steps_row = QHBoxLayout()
        self.supir_steps_slider = QSlider(Qt.Orientation.Horizontal)
        self.supir_steps_slider.setObjectName("supirStepsSlider")
        self.supir_steps_slider.setMinimum(10)
        self.supir_steps_slider.setMaximum(50)
        self.supir_steps_slider.setValue(SUPIR_DEFAULT_STEPS)

        self.supir_steps_value = QSpinBox()
        self.supir_steps_value.setObjectName("supirStepsSpinBox")
        self.supir_steps_value.setMinimum(10)
        self.supir_steps_value.setMaximum(50)
        self.supir_steps_value.setValue(SUPIR_DEFAULT_STEPS)
        self.supir_steps_value.setFixedWidth(60)

        self.supir_steps_slider.valueChanged.connect(self.supir_steps_value.setValue)
        self.supir_steps_value.valueChanged.connect(self.supir_steps_slider.setValue)
        self.supir_steps_slider.valueChanged.connect(lambda: self.settings_changed.emit())

        supir_steps_row.addWidget(self.supir_steps_slider)
        supir_steps_row.addWidget(self.supir_steps_value)
        layout.addLayout(supir_steps_row)

        supir_steps_hint = QLabel("More steps = higher quality, much slower. 25 is recommended.")
        supir_steps_hint.setObjectName("settingsHint")
        supir_steps_hint.setWordWrap(True)
        self.supir_steps_hint = supir_steps_hint
        layout.addWidget(supir_steps_hint)

        # Set initial visibility (upscaler = None)
        self._on_upscaler_changed()

        layout.addSpacing(16)
        layout.addWidget(SettingsDivider())
        layout.addSpacing(8)

        # ── Reset Button ──
        self.reset_btn = QPushButton("↺  Reset to Defaults")
        self.reset_btn.setObjectName("resetButton")
        self.reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_btn.clicked.connect(self._reset_defaults)
        layout.addWidget(self.reset_btn)

        layout.addStretch()

        # ── GPU Info ──
        self.gpu_info_label = QLabel("")
        self.gpu_info_label.setObjectName("gpuInfoLabel")
        self.gpu_info_label.setWordWrap(True)
        layout.addWidget(self.gpu_info_label)

    def _make_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("settingLabel")
        return label

    def _randomize_seed(self):
        self.seed_input.clear()
        self.settings_changed.emit()

    def _on_upscaler_changed(self):
        """Toggle visibility of upscaler sub-settings based on selection."""
        idx = self.upscaler_combo.currentIndex()
        has_upscaler = idx > 0
        is_supir = idx == 3

        # Target resolution: visible when any upscaler is selected
        self.upscale_target_label.setVisible(has_upscaler)
        self.upscale_target_combo.setVisible(has_upscaler)
        self.upscale_target_hint.setVisible(has_upscaler)

        # SUPIR steps: visible only for SUPIR
        self.supir_steps_label.setVisible(is_supir)
        self.supir_steps_slider.setVisible(is_supir)
        self.supir_steps_value.setVisible(is_supir)
        self.supir_steps_hint.setVisible(is_supir)

        self.settings_changed.emit()

    def _reset_defaults(self):
        self.resolution_combo.setCurrentIndex(3)
        self.steps_slider.setValue(self._defaults.num_inference_steps)
        self.guidance_slider.setValue(int(self._defaults.guidance_scale * 10))
        self.seed_input.clear()
        self.upscaler_combo.setCurrentIndex(0)
        self.upscale_target_combo.setCurrentIndex(UPSCALE_TARGET_DEFAULT)
        self.supir_steps_slider.setValue(SUPIR_DEFAULT_STEPS)
        self.settings_changed.emit()

    def set_seed_display(self, seed: int):
        """Set the seed display after generation (to show what seed was used)."""
        self.seed_input.setText(str(seed))

    def set_gpu_info(self, device_name: str, vram_total: float):
        """Display GPU information in the settings panel."""
        self.gpu_info_label.setText(
            f"🖥  {device_name}\n"
            f"    VRAM: {vram_total:.1f} GB"
        )

    # ── Getters ──
    def get_resolution(self) -> tuple:
        idx = self.resolution_combo.currentIndex()
        return self._defaults.RESOLUTIONS[idx]

    def get_steps(self) -> int:
        return self.steps_value.value()

    def get_guidance_scale(self) -> float:
        return self.guidance_value.value()

    def get_upscaler_type(self) -> str:
        """Return the selected upscaler type: 'none', 'realesrgan', 'aura', or 'supir'."""
        idx = self.upscaler_combo.currentIndex()
        return ['none', 'realesrgan', 'aura', 'supir'][idx]

    def get_upscale_target(self) -> tuple:
        """Return the target (width, height) for upscaling."""
        idx = self.upscale_target_combo.currentIndex()
        return UPSCALE_TARGETS[idx][1]

    def get_supir_steps(self) -> int:
        """Return the number of SUPIR diffusion steps."""
        return self.supir_steps_value.value()

    def get_seed(self) -> int:
        text = self.seed_input.text().strip()
        if text:
            try:
                return int(text)
            except ValueError:
                return -1
        return -1
