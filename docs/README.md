# BestAIImageCreator

A premium desktop application for generating ultra-photorealistic images using **FLUX.1-dev** running locally on your GPU.

## Features

- **FLUX.1-dev** — Industry-leading 12B parameter model for photorealistic image generation
- **4K AI Upscaling** — Real-ESRGAN 4x upscaler takes 1024×1024 → 4096×4096
- **Premium Dark UI** — Beautiful PySide6 interface with glassmorphism design
- **Full GPU Acceleration** — Optimized for NVIDIA RTX GPUs with CUDA
- **Smart VRAM Management** — Auto-detects GPU and chooses optimal memory strategy
- **Image Gallery** — Browse and re-select previously generated images
- **Auto-Save** — Every generated image is automatically saved with metadata
- **Reproducible Results** — Seed control for repeatable generations

## System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **GPU** | NVIDIA GPU, 12 GB VRAM | RTX 4090/5090, 24+ GB VRAM |
| **RAM** | 32 GB | 64+ GB |
| **Storage** | 40 GB free (for model download) | SSD recommended |
| **OS** | Windows 10/11, Linux | Windows 11 |
| **Python** | 3.10+ | 3.12+ |
| **CUDA** | 12.1+ | 13.0 |

## Quick Start

### 1. Prerequisites

1. **HuggingFace Account**: Create one at https://huggingface.co
2. **Accept FLUX.1-dev License**: Visit https://huggingface.co/black-forest-labs/FLUX.1-dev and accept the terms
3. **Login to HuggingFace CLI**:
   ```bash
   pip install huggingface-hub
   huggingface-cli login
   ```

### 2. Installation

```bash
# Navigate to the project
cd c:\Repo\BestAIImageCreator

# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install PyTorch with CUDA support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Install remaining dependencies
pip install -r requirements.txt

# (Optional) Install upscaling support for 4K output
pip install realesrgan basicsr
```

### 3. Run the Application

```bash
python main.py
```

The first launch will download the FLUX.1-dev model (~34 GB). Subsequent launches use the cached model.

## Usage

1. **Enter a Prompt** — Describe the image you want in the text area at the bottom
2. **Adjust Settings** — Use the left sidebar to configure resolution, steps, guidance, and seed
3. **Enable 4K Upscale** — Check "Upscale to 4K" for Real-ESRGAN enhanced output
4. **Generate** — Click the Generate button or press `Ctrl+Enter`
5. **Save/Copy** — Right-click the image to save, copy, or save-as
6. **Browse History** — Click thumbnails in the right sidebar to revisit previous generations

## Model Details

### FLUX.1-dev
- **Parameters**: 12 billion
- **Architecture**: Transformer-based diffusion model
- **Developer**: Black Forest Labs
- **Strengths**: Industry-leading photorealism, skin textures, lighting, anatomy, text rendering
- **Default Resolution**: 1024×1024 (up to 1536×1536 natively)

### Real-ESRGAN (Optional Upscaler)
- **Model**: RealESRGAN_x4plus
- **Scale**: 4× (1024→4096, 1536→6144)
- **Speed**: ~2-5 seconds on RTX 5090
- **Quality**: Preserves detail and adds realistic texture enhancement

## Project Structure

```
BestAIImageCreator/
├── main.py                    # Application entry point
├── requirements.txt           # Python dependencies
├── docs/
│   └── README.md              # This file
├── app/
│   ├── main_window.py         # Main PySide6 window
│   ├── core/
│   │   ├── config.py          # App configuration
│   │   ├── pipeline.py        # FLUX pipeline management
│   │   └── upscaler.py        # Real-ESRGAN upscaler
│   ├── workers/
│   │   └── generator.py       # Background inference thread
│   ├── widgets/
│   │   ├── prompt_panel.py    # Prompt input + controls
│   │   ├── image_viewer.py    # Image display panel
│   │   ├── settings_panel.py  # Generation settings sidebar
│   │   └── gallery.py         # Image history sidebar
│   └── styles/
│       └── theme.qss          # Dark theme stylesheet
├── output/                    # Generated images saved here
└── logs/                      # Application logs
```

## License

This project uses the FLUX.1-dev model which has its own license terms. Please review and accept them on HuggingFace before use.
