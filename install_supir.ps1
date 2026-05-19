param(
    [switch]$SkipModels = $false
)

$ErrorActionPreference = 'Stop'

Write-Host "======================================================="
Write-Host " SUPIR Ultra Upscaler - Environment Setup"
Write-Host " RTX 5090 Laptop | CUDA 12.8 | Python 3.12"
Write-Host "======================================================="

$VENDOR_DIR = "vendor\SUPIR"
$VENV_DIR = "$VENDOR_DIR\venv_supir"
$PYTHON_EXE = "$VENV_DIR\Scripts\python.exe"
$PIP_EXE = "$VENV_DIR\Scripts\pip.exe"
$MODELS_DIR = "$VENDOR_DIR\models"

# -- Step 1: Create isolated venv --
if (-Not (Test-Path $VENV_DIR)) {
    Write-Host ""
    Write-Host "[1/5] Creating isolated virtual environment..."
    python -m venv $VENV_DIR
} else {
    Write-Host ""
    Write-Host "[1/5] Virtual environment already exists."
}

# -- Step 2: Install PyTorch with CUDA 12.8 --
Write-Host ""
Write-Host "[2/5] Installing PyTorch with CUDA 12.8..."
& $PIP_EXE install --upgrade pip
& $PIP_EXE install "setuptools<70.0.0"
& $PIP_EXE install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Verify CUDA is available
$cudaCheck = & $PYTHON_EXE -c 'import torch; print(torch.cuda.is_available())'
if ($cudaCheck -ne "True") {
    Write-Host "ERROR: PyTorch CUDA not available after install!"
    Write-Host "Output: $cudaCheck"
    exit 1
}
Write-Host "  OK - PyTorch CUDA verified"

# -- Step 3: Install all dependencies --
Write-Host ""
Write-Host "[3/5] Installing dependencies..."

# xformers is intentionally excluded here because it crashes on RTX 5090 (Blackwell cap 12.0)
# SUPIR will automatically fall back to PyTorch 2.0+ native SDPA (Scaled Dot Product Attention)

# Core SUPIR dependencies
& $PIP_EXE install omegaconf==2.3.0
& $PIP_EXE install pytorch-lightning==2.1.2
& $PIP_EXE install timm
& $PIP_EXE install open-clip-torch
& $PIP_EXE install kornia
& $PIP_EXE install einops einops-exts
& $PIP_EXE install safetensors
& $PIP_EXE install k-diffusion

# Image/data processing
& $PIP_EXE install Pillow numpy opencv-python-headless
& $PIP_EXE install scipy pandas

# HuggingFace ecosystem (pinned diffusers for SUPIR compat)
& $PIP_EXE install "diffusers<0.30.0" transformers accelerate
& $PIP_EXE install huggingface_hub

# Verify key imports
$verifyScript = @'
import torch, omegaconf, pytorch_lightning, diffusers, safetensors
cuda_ok = torch.cuda.is_available()
print("torch=" + torch.__version__ + " cuda=" + str(cuda_ok))
print("diffusers=" + diffusers.__version__)
if cuda_ok:
    print("ALL_OK")
else:
    print("CUDA_MISSING")
'@
$verifyResult = $verifyScript | & $PYTHON_EXE -
Write-Host $verifyResult
if ($verifyResult[-1] -eq "CUDA_MISSING") {
    Write-Host "WARNING: CUDA not available in venv. Check torch install."
}

# -- Step 4: Download models (~15 GB) --
if (-Not $SkipModels) {
    Write-Host ""
    Write-Host "[4/5] Downloading models (~15 GB)..."
    Write-Host "  This will take a while depending on your internet speed."

    New-Item -ItemType Directory -Force -Path $MODELS_DIR | Out-Null

    $downloadScript = @'
import os
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

models_dir = Path(os.path.dirname(os.path.abspath('__placeholder__'))).parent / 'vendor' / 'SUPIR' / 'models'
# When piped via stdin, use cwd instead
import sys
models_dir = Path.cwd() / 'vendor' / 'SUPIR' / 'models'
models_dir.mkdir(exist_ok=True)

print('[DOWNLOAD] SDXL base checkpoint (sd_xl_base_1.0_0.9vae.safetensors)...')
sdxl_path = hf_hub_download(
    repo_id='stabilityai/stable-diffusion-xl-base-1.0',
    filename='sd_xl_base_1.0_0.9vae.safetensors',
    local_dir=str(models_dir),
)
print('  -> ' + str(sdxl_path))

print('[DOWNLOAD] SUPIR-v0Q weights...')
supir_path = hf_hub_download(
    repo_id='camenduru/SUPIR',
    filename='SUPIR-v0Q.ckpt',
    local_dir=str(models_dir),
)
print('  -> ' + str(supir_path))

print('[DOWNLOAD] CLIP-ViT-large-patch14 encoder...')
clip1_path = snapshot_download(
    repo_id='openai/clip-vit-large-patch14',
    local_dir=str(models_dir / 'clip-vit-large-patch14'),
)
print('  -> ' + str(clip1_path))

print('[DOWNLOAD] CLIP-ViT-bigG-14-laion2B encoder...')
clip2_path = snapshot_download(
    repo_id='laion/CLIP-ViT-bigG-14-laion2B-39B-b160k',
    local_dir=str(models_dir / 'CLIP-ViT-bigG-14-laion2B-39B-b160k'),
    allow_patterns=['*.bin', '*.json', '*.txt'],
)
print('  -> ' + str(clip2_path))

print('[DONE] All models downloaded successfully!')
'@
    $downloadScript | & $PYTHON_EXE -
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: Model download failed!"
        exit 1
    }
} else {
    Write-Host ""
    Write-Host "[4/5] Skipping model downloads (--SkipModels)."
}

# -- Step 5: Generate CKPT_PTH.py with local paths --
Write-Host ""
Write-Host "[5/5] Generating model path config..."

$pathGenScript = @'
import os
from pathlib import Path

vendor_dir = Path.cwd() / 'vendor' / 'SUPIR'
models_dir = vendor_dir / 'models'

clip1_path = str(models_dir / 'clip-vit-large-patch14')
clip2_bin = str(models_dir / 'CLIP-ViT-bigG-14-laion2B-39B-b160k' / 'open_clip_pytorch_model.bin')
sdxl_ckpt = str(models_dir / 'sd_xl_base_1.0_0.9vae.safetensors')
supir_q_ckpt = str(models_dir / 'SUPIR-v0Q.ckpt')

ckpt_pth = vendor_dir / 'CKPT_PTH.py'
content = "# Auto-generated by install_supir.ps1\n"
content += "# Model paths resolved to local vendor/SUPIR/models/ directory\n\n"
content += "SDXL_CLIP1_PATH = r'" + clip1_path + "'\n"
content += "SDXL_CLIP2_CKPT_PTH = r'" + clip2_bin + "'\n"
content += "SDXL_CKPT = r'" + sdxl_ckpt + "'\n"
content += "SUPIR_CKPT_Q = r'" + supir_q_ckpt + "'\n\n"
content += "# LLaVA not used (prompts come from FLUX generation)\n"
content += "LLAVA_CLIP_PATH = ''\n"
content += "LLAVA_MODEL_PATH = ''\n"
ckpt_pth.write_text(content, encoding='utf-8')

print('CKPT_PTH.py generated:')
print('  CLIP1:   ' + clip1_path)
print('  CLIP2:   ' + clip2_bin)
print('  SDXL:    ' + sdxl_ckpt)
print('  SUPIR-Q: ' + supir_q_ckpt)
'@
$pathGenScript | & $PYTHON_EXE -

Write-Host ""
Write-Host "======================================================="
Write-Host " SUPIR Environment setup complete!"
Write-Host " Run the app and select 'Ultra (SUPIR)' upscaler."
Write-Host "======================================================="
