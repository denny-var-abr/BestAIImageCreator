# 🎨 BestAIImageCreator

A premium local AI image generation desktop application powered by **FLUX.1-dev** — the industry-leading 12B parameter diffusion model for ultra-photorealistic image generation. Runs entirely on your GPU, with no cloud dependency, no API costs, and no rate limits.

![Python](https://img.shields.io/badge/Python-3.12+-blue)
![PySide6](https://img.shields.io/badge/UI-PySide6-green)
![CUDA](https://img.shields.io/badge/CUDA-12.8+-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## ✨ Features

- **FLUX.1-dev** — 12B parameter transformer model, optimized with 8-bit quantization for 24 GB VRAM GPUs
- **Real-ESRGAN 4x Upscaler** — One-click AI upscaling (1024×1024 → 4096×4096, or 1280×720 → 5120×2880)
- **Premium Dark UI** — Glassmorphism theme with gradient accents, built with PySide6
- **Real-Time Progress** — Step-by-step progress bar during generation
- **Smart VRAM Management** — 8-bit quantization keeps the full model on GPU (~17 GB) with room for computation
- **Image Gallery** — Scrollable history of all generated images with click-to-preview
- **Flexible Controls** — Resolution presets, inference steps (4-50), guidance scale, seed control
- **Save & Copy** — Right-click any image to save as PNG or copy to clipboard
- **Reproducible Results** — Fixed seed support for exact image recreation
- **Fully Offline** — After initial model download, works without internet

---

## 🖥️ System Requirements

### Minimum

| Component | Requirement |
|-----------|-------------|
| **GPU** | NVIDIA GPU with **16+ GB VRAM** (RTX 4080, 4090, 5080, 5090) |
| **RAM** | 32 GB system memory |
| **Disk** | ~40 GB free (model cache + application) |
| **OS** | Windows 10/11 (64-bit) |
| **Python** | 3.10 – 3.12 |
| **CUDA** | 12.1+ (included with NVIDIA drivers 530+) |

### Recommended (Tested On)

| Component | Specification |
|-----------|--------------|
| **GPU** | NVIDIA RTX 5090 Laptop GPU (24 GB GDDR7) |
| **CPU** | Intel Core Ultra 9 275HX (24 cores) |
| **RAM** | 64+ GB DDR5 |
| **Storage** | NVMe SSD |

### VRAM Usage by Quantization

| Mode | VRAM Used | Image Quality | Speed (28 steps, 1024×1024) |
|------|-----------|--------------|----------------------------|
| 8-bit (default) | ~17 GB | Excellent | ~30-60 seconds |
| NF4 (4-bit) | ~10.7 GB | Good | ~30-40 seconds |

> **Note:** The full bf16 model is ~34 GB and does NOT fit in 24 GB VRAM. Quantization is required. See [docs/VRAM_AND_MODEL_LOADING.md](docs/VRAM_AND_MODEL_LOADING.md) for technical details.

---

## 🚀 Setup Guide

### Step 1: Clone the Repository

```bash
git clone https://github.com/denny-var-abr/BestAIImageCreator.git
cd BestAIImageCreator
```

### Step 2: Create a Python Virtual Environment

```bash
python -m venv venv
```

Activate it:

- **Windows (PowerShell):**
  ```powershell
  venv\Scripts\activate
  ```
- **Windows (CMD):**
  ```cmd
  venv\Scripts\activate.bat
  ```

### Step 3: Install PyTorch with CUDA Support

Install PyTorch with CUDA 12.8 (adjust for your CUDA version if needed):

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

> **Important:** Do NOT install PyTorch from the default PyPI index — it ships without CUDA support.

To verify CUDA is working:

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0)}')"
```

You should see your GPU name. If `CUDA available: False`, check your NVIDIA drivers.

### Step 4: Install Application Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- `diffusers` — HuggingFace diffusion pipeline
- `transformers` — Text encoders (CLIP, T5)
- `accelerate` — Model loading optimization
- `bitsandbytes` — 8-bit quantization
- `PySide6` — Desktop UI framework
- `realesrgan` / `basicsr` — AI upscaling
- `sentencepiece` — Tokenizer support

### Step 5: Authenticate with HuggingFace

FLUX.1-dev is a gated model — you need a HuggingFace account with access:

1. **Create an account** at [huggingface.co](https://huggingface.co/join)
2. **Accept the FLUX.1-dev license** at [huggingface.co/black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev)
3. **Create an access token** at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) (a "Read" token is sufficient)
4. **Login from the terminal:**

```bash
python -c "from huggingface_hub import login; login(skip_if_logged_in=False)"
```

Paste your token when prompted. It will be stored at `~/.cache/huggingface/token`.

### Step 6: Launch the Application

```bash
python main.py
```

**First launch** will download the FLUX.1-dev model (~34 GB). This is a one-time download — subsequent launches load from the local cache in seconds.

---

## 🎯 Usage

### Generating an Image

1. Type your prompt in the text area at the bottom
2. Adjust settings in the left panel (resolution, steps, guidance, seed)
3. Click **✦ Generate** or press **Ctrl+Enter**
4. Watch the progress bar as each denoising step completes
5. The image appears in the center viewer when done

### Recommended Settings

| Setting | Default | Recommended Range | Notes |
|---------|---------|-------------------|-------|
| **Resolution** | 1024×1024 | 720p – 1536×1536 | Higher = more VRAM + slower |
| **Steps** | 28 | 20-30 | 28 is FLUX's recommended sweet spot |
| **Guidance** | 3.5 | 2.5-5.0 | Higher = stricter prompt following |
| **Seed** | Random | Any integer | Fix seed to reproduce exact images |

### 4K Upscaling

1. Check **"Upscale to 4K (Real-ESRGAN)"** in the settings panel
2. Generate as normal — upscaling runs automatically after generation
3. A 1024×1024 image becomes 4096×4096 (~2-5 seconds extra)

### Saving Images

- **Right-click** the image → Save Image / Copy to Clipboard
- Images are also auto-saved to the `output/` folder

---

## 📂 Project Structure

```
BestAIImageCreator/
├── main.py                          # Entry point, splash screen, logging
├── requirements.txt                 # Python dependencies
├── app/
│   ├── core/
│   │   ├── config.py                # App constants, model ID, defaults
│   │   ├── pipeline.py              # FLUX pipeline (load, generate, unload)
│   │   └── upscaler.py              # Real-ESRGAN 4x upscaler
│   ├── workers/
│   │   └── generator.py             # QThread worker for background inference
│   ├── widgets/
│   │   ├── prompt_panel.py          # Prompt input + generate button
│   │   ├── image_viewer.py          # Image display with save/copy
│   │   ├── settings_panel.py        # Resolution, steps, guidance, seed, upscale
│   │   └── gallery.py               # Image history thumbnails
│   ├── styles/
│   │   └── theme.qss                # Dark glassmorphism QSS stylesheet
│   └── main_window.py               # Main window layout + orchestration
└── docs/
    ├── README.md                    # Original setup notes
    └── VRAM_AND_MODEL_LOADING.md    # Deep dive on VRAM management
```

---

## ⚠️ Troubleshooting

### "CUDA not available"

- Ensure NVIDIA drivers are updated (530+ for CUDA 12.1)
- Verify PyTorch was installed with CUDA: `python -c "import torch; print(torch.cuda.is_available())"`
- If `False`, reinstall PyTorch: `pip install torch --index-url https://download.pytorch.org/whl/cu128`

### "GatedRepoError: 401 Client Error"

- You haven't authenticated with HuggingFace or haven't accepted the FLUX.1-dev license
- Run: `python -c "from huggingface_hub import login; login(skip_if_logged_in=False)"`
- Accept the license at: https://huggingface.co/black-forest-labs/FLUX.1-dev

### Generation is extremely slow (minutes per step)

This means the model is overflowing VRAM and swapping to system RAM. Common causes:

1. **Ollama or other GPU apps running** — Stop them: `taskkill /IM "ollama app.exe" /F`
2. **NVIDIA Sysmem Fallback enabled** — Disable in NVIDIA Control Panel → Manage 3D Settings → "CUDA - Sysmem Fallback Policy" → "Prefer No Sysmem Fallback"
3. **Too many browser tabs open** — Chrome/Edge use GPU memory with hardware acceleration

See [docs/VRAM_AND_MODEL_LOADING.md](docs/VRAM_AND_MODEL_LOADING.md) for full details.

### "ModuleNotFoundError: torchvision.transforms.functional_tensor"

This is a known `basicsr` compatibility issue with newer `torchvision`. The app handles this automatically via a compatibility shim in `main.py`. If you encounter it in a different context, see the fix documented in `docs/VRAM_AND_MODEL_LOADING.md`.

### "TypeError: BitsAndBytesConfig" error

The `diffusers` and `transformers` libraries each have their own `BitsAndBytesConfig` class. They are not interchangeable. This is handled correctly in the codebase — if you modify `pipeline.py`, ensure you use the correct import for each model component.

---

## 🔧 Performance Tips

1. **Close Ollama** before generating images — it can consume 2-20 GB of VRAM
2. **Use 1024×1024** for the best speed/quality balance
3. **Use ~15 steps** while experimenting with prompts, then **28 steps** for final renders
4. **Enable upscaling** only for final images — it adds 2-5 seconds per image
5. **Fix your seed** when iterating on prompt wording — keeps composition consistent

---

## 📝 Prompt Tips for Photorealism

- Specify **camera and lens** (e.g., "shot on Leica Q3 35mm") to influence color science
- Mention **specific skin details** (pores, age spots, individual hairs) for realism
- Use **f-stop values** (e.g., "f/5.6 medium depth of field") instead of vague "bokeh"
- Describe **lighting direction and quality** (e.g., "warm directional light from the left")
- Add **environmental micro-details** (price tags, scratches, dust particles) for authenticity
- Avoid overused AI trigger words like "8K resolution" or "hyper-detailed" — be specific instead

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) by Black Forest Labs
- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) by Xintao Wang
- [HuggingFace Diffusers](https://github.com/huggingface/diffusers)
- [PySide6](https://doc.qt.io/qtforpython-6/) by The Qt Company
