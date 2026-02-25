# AGENTS.md

## Cursor Cloud specific instructions

This repository contains two independent components:

### 1. C++ Trading Signal Generator
- Files: `main.cpp`, `signal_generator.hpp`
- Compile: `g++ -std=c++17 -o signal_generator main.cpp`
- Run: `./signal_generator`

### 2. Python Duplicate Photo/Video Detector
- Files: `feature_extractor.py`, `duplicate_remover.py`, `feature1.py`, `features.py`
- Dependencies listed in `requirements.txt`; install with `pip3 install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu`
- System dependency: `exiftool` (install via `apt-get install -y exiftool`)
- Uses PyTorch CPU-only build by default in this environment (no GPU available)
- `feature_extractor.py` is the core module imported by other scripts
- The Python scripts use hardcoded personal paths (`/mnt/d/photo/`, etc.) and `tqdm.notebook`; they are designed for interactive/notebook use. To test imports and core functionality, use `feature_extractor.py` directly

### Gotchas
- PyTorch must be installed with `--extra-index-url https://download.pytorch.org/whl/cpu` to get CPU-only wheels (no CUDA in this environment)
- `duplicate_remover.py` defaults `device='cuda'`; override with `device='cpu'` when running in this environment
- `feature1.py` and `features.py` use `tqdm.notebook` which requires `ipywidgets`; they are intended for Jupyter notebook execution
- The compiled binary `signal_generator` is gitignored; recompile after pulling changes to `main.cpp` or `signal_generator.hpp`
