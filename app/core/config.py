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
        "1024 × 1024  (Square, Default)",
        "1280 × 720  (Landscape 16:9)",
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
