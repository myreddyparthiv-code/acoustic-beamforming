@echo off
REM One-time set-up for the laptop: a private Python environment with PyTorch for an NVIDIA GPU.
REM Downloads about 2.5 GB. Skip this if you already have PyTorch: see python_path.txt in README.md.
cd /d "%~dp0"
python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
REM cu128 = built for CUDA 12.8, which the RTX 3050's current driver supports.
REM No NVIDIA GPU? Use plain:  pip install torch
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install numpy matplotlib
python -c "import torch; print('PyTorch', torch.__version__, '- GPU found:', torch.cuda.is_available())"
pause
