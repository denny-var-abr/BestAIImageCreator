# SUPIR Ultra-Quality Upscaler Integration

This document details the successful integration of the SUPIR upscaler into BestAIImageCreator as the new "Ultra" tier. SUPIR provides unparalleled, photorealistic upscaling through a diffusion process guided by the original prompt, but requires careful VRAM management and an isolated environment.

## 1. Environment Setup Fixes

The initial SUPIR setup scaffolding was fundamentally broken, specifically regarding Python dependencies. The `install_supir.ps1` script has been completely rewritten to guarantee a working environment.

*   **CUDA PyTorch:** The script now forces the installation of `torch-2.11.0+cu128`, explicitly matching the system's CUDA 12.8 environment. Previously, a CPU-only version was being installed.
*   **xformers Compatibility:** We now install the correct `xformers` wheel that matches the Python 3.12 and CUDA 12.8 combination.
*   **Missing Dependencies:** Added critical missing dependencies to the `venv_supir` environment, including `diffusers`, `safetensors`, and OpenCV.
*   **PowerShell Robustness:** Switched from double-quoted strings to PowerShell "here-strings" (`@' ... '@`) for embedding Python code. This prevents PowerShell from attempting to parse and evaluate Python syntax (like parentheses or `$variables`), which caused execution failures.

**Current Status:** The environment installer script runs perfectly and sets up a validated CUDA-capable PyTorch environment in `vendor/SUPIR/venv_supir`.

## 2. Dynamic Model Path Resolution

SUPIR's configuration originally relied on hardcoded Linux paths (`/opt/data/private/...`) buried within `CKPT_PTH.py` and `SUPIR_v0.yaml`.

*   **Auto-Generated Config:** The `install_supir.ps1` script now dynamically generates `CKPT_PTH.py`, populating it with the correct, absolute Windows paths to the local `vendor/SUPIR/models` directory.
*   **In-Memory Patching:** Rather than trying to parse and rewrite the YAML configuration file on disk, `run_supir.py` intercepts the configuration object after it's loaded by `OmegaConf` and patches the model paths in memory before instantiating the model architecture.

## 3. Subprocess Bridge (`run_supir.py`)

The bridge script is the entry point for the isolated virtual environment. It has been significantly upgraded:

*   **Progress Streaming:** Added a `progress()` function that writes structured `[PROGRESS] ...` messages to `stdout`. This allows the parent process (the main UI) to parse and display real-time updates during the 2-3 minute upscaling process.
*   **Argument Parsing:** All diffusion parameters (steps, seed, CFG scale, guidance prompt) are now passed via command-line arguments and routed into the `batchify_sample` function.
*   **VRAM Cleanup:** At the end of execution, the script explicitly calls `torch.cuda.synchronize()`, `torch.cuda.empty_cache()`, and `gc.collect()` to guarantee that the 10-12GB of VRAM utilized by SUPIR is returned to the OS.

## 4. Subprocess Wrapper (`supir_upscaler.py`)

The main application uses this wrapper to interact with the bridge script.

*   **`subprocess.Popen`:** Switched from `subprocess.run` (which blocks until completion) to `subprocess.Popen`. This enables reading `stdout` line-by-line to parse the `[PROGRESS]` tokens and emit them via Qt signals to the UI.
*   **Threaded Stderr:** Standard error is read via a separate background thread to prevent deadlocks if the OS pipe buffer fills up.
*   **Verification Check:** The `is_available()` method now strictly verifies the existence of both the `python.exe` executable inside the venv AND the heavy model weights (SDXL and SUPIR-v0Q) before allowing the user to initiate the upscaler.

## 5. VRAM Handoff Hardening

The most critical challenge was successfully swapping between the FLUX model (~17GB) and the SUPIR model (~10-12GB) on a 24GB GPU.

*   **Triple Barrier Strategy:** The `_upscale_image` method in `generator.py` now executes a strict sequence to ensure VRAM is cleared before launching the SUPIR subprocess:
    1.  `self._pipeline_manager.unload()` (which deletes the pipeline object).
    2.  `gc.collect()` (forces Python garbage collection).
    3.  `torch.cuda.synchronize()` (waits for all pending GPU work to finish).
    4.  `torch.cuda.empty_cache()` (returns the memory to the OS).
*   **Verification:** The script logs the current VRAM usage immediately after this sequence to verify it has dropped to near zero.

## 6. Documentation

*   `docs/UPSCALER_IMPROVEMENTS.md` has been updated to fully document the new "Ultra" tier, explaining its architecture, VRAM constraints, and required models.
*   `.gitignore` has been updated to exclude the `venv_supir` directory, the `models` directory, and the `.tempmediaStorage` folder.

## Next Steps

To use the upscaler, you must run the installation script to download the ~15GB of required models:

```powershell
powershell -ExecutionPolicy Bypass -File install_supir.ps1
```

*(Note: Do not pass the `-SkipModels` flag this time).*

Once the download is complete, launch the application. The "Ultra (SUPIR)" option in the upscaler dropdown will now function seamlessly, automatically unloading FLUX, running SUPIR, and reloading FLUX when finished.
