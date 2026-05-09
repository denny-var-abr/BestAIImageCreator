param(
    [switch]$DownloadModels = $true
)

$ErrorActionPreference = 'Stop'

Write-Host "======================================================="
Write-Host " Setting up SUPIR Ultra Upscaler Environment"
Write-Host "======================================================="

$VENDOR_DIR = "vendor\SUPIR"
$VENV_DIR = "$VENDOR_DIR\venv_supir"
$PYTHON_EXE = "$VENV_DIR\Scripts\python.exe"

# 1. Create Venv if it doesn't exist
if (-Not (Test-Path $VENV_DIR)) {
    Write-Host "Creating isolated virtual environment for SUPIR..."
    python -m venv $VENV_DIR
}

# 2. Install dependencies (using relaxed versions for Python 3.12 compatibility)
Write-Host "Installing dependencies... (this may take a few minutes)"
& $PYTHON_EXE -m pip install --upgrade pip
& $PYTHON_EXE -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
& $PYTHON_EXE -m pip install xformers
& $PYTHON_EXE -m pip install huggingface_hub requests Pillow numpy pandas
& $PYTHON_EXE -m pip install omegaconf pytorch-lightning==2.1.2 timm open-clip-torch kornia
& $PYTHON_EXE -m pip install "diffusers<0.30.0" transformers accelerate

if ($DownloadModels) {
    Write-Host "`n======================================================="
    Write-Host " Downloading Models (approx. ~15 GB)"
    Write-Host " This will take a while depending on your internet speed."
    Write-Host "======================================================="
    
    $DOWNLOAD_SCRIPT = "$VENDOR_DIR\download_models.py"
    
    @"
import os
from huggingface_hub import hf_hub_download, snapshot_download

print('Downloading SDXL Base...')
snapshot_download(repo_id='stabilityai/stable-diffusion-xl-base-1.0', allow_patterns=['*.safetensors', '*.json', '*.txt'])

print('Downloading SUPIR-v0Q weights...')
hf_hub_download(repo_id='camenduru/SUPIR', filename='SUPIR-v0Q.ckpt', local_dir='models')

print('Downloading CLIP Encoders...')
snapshot_download(repo_id='openai/clip-vit-large-patch14')
snapshot_download(repo_id='laion/CLIP-ViT-bigG-14-laion2B-39B-b160k')

print('All models downloaded successfully!')
"@ | Out-File -FilePath $DOWNLOAD_SCRIPT -Encoding utf8

    & $PYTHON_EXE $DOWNLOAD_SCRIPT
}

Write-Host "`n✅ SUPIR Environment setup complete!"
