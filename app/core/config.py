"""
Application configuration and constants for BestAIImageCreator.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field


# ── Paths ──────────────────────────────────────────────────────────────────────
APP_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = APP_ROOT / "output"
ASSETS_DIR = APP_ROOT / "assets"

# Ensure output directory exists
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ── Model Configuration ───────────────────────────────────────────────────────
MODEL_ID = "black-forest-labs/FLUX.1-dev"
MODEL_REVISION = "main"
TORCH_DTYPE = "bfloat16"  # Best quality on RTX 30/40/50 series


# ── Default Generation Parameters ─────────────────────────────────────────────
@dataclass
class GenerationConfig:
    """Default parameters for image generation."""
    prompt: str = ""
    width: int = 1024
    height: int = 1024
    num_inference_steps: int = 28
    guidance_scale: float = 3.5
    max_sequence_length: int = 512
    seed: int = -1  # -1 = random

    # Supported resolutions (width x height)
    RESOLUTIONS: list = field(default_factory=lambda: [
        (512, 512),
        (768, 768),
        (1024, 1024),
        (1280, 720),
        (1024, 768),
        (768, 1024),
        (1280, 1280),
        (1536, 1024),
        (1024, 1536),
    ])

    RESOLUTION_LABELS: list = field(default_factory=lambda: [
        "512 × 512  (Square)",
        "768 × 768  (Square)",
        "1024 × 1024  (Square)",
        "1280 × 720  (Landscape 16:9, Default)",
        "1024 × 768  (Landscape 4:3)",
        "768 × 1024  (Portrait 3:4)",
        "1280 × 1280  (Large Square)",
        "1536 × 1024  (Wide Landscape)",
        "1024 × 1536  (Tall Portrait)",
    ])


# ── Application Metadata ──────────────────────────────────────────────────────
APP_NAME = "BestAIImageCreator"
APP_VERSION = "1.0.0"
APP_DISPLAY_NAME = "Best AI Image Creator"
WINDOW_MIN_WIDTH = 1280
WINDOW_MIN_HEIGHT = 800

# ── Gallery ───────────────────────────────────────────────────────────────────
MAX_GALLERY_SIZE = 50  # Maximum number of images kept in session history

# ── Upscaler Configuration ────────────────────────────────────────────────────
# Target output resolutions for upscaling (label -> (width, height))
UPSCALE_TARGETS = [
    ("2K (1920×1080)", (1920, 1080)),
    ("4K (3840×2160)", (3840, 2160)),
]
UPSCALE_TARGET_DEFAULT = 0  # Index into UPSCALE_TARGETS (2K)

# SUPIR-specific defaults
SUPIR_DEFAULT_STEPS = 25    # 25 is the sweet spot; 50 is overkill
SUPIR_DEFAULT_CFG = 4.0
SUPIR_TIMEOUT_SECONDS = 900  # 15 minutes — 4K upscale can take 10+ min
