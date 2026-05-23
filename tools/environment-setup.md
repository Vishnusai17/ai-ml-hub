# 🛠️ Python Environment Setup for ML/DL

Setting up your environment correctly is the most important first step to avoid dependency hell.

## 1. Package Managers

We highly recommend using **uv**, **conda** (or mamba), or **poetry** instead of raw `pip` to manage your environments.

### Using `uv` (Recommended - Extremely Fast)
```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create a virtual environment
uv venv

# Activate it (macOS/Linux)
source .venv/bin/activate

# Install requirements instantly
uv pip install torch torchvision torchaudio scikit-learn pandas jupyter
```

## 2. GPU Setup (CUDA & PyTorch)

If you have an NVIDIA GPU, ensure your drivers are installed. Then install PyTorch with the specific CUDA version:
```bash
# Example for CUDA 12.1
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

If you are on a **Mac with Apple Silicon (M1/M2/M3)**, PyTorch supports MPS (Metal Performance Shaders) natively. Just install standard PyTorch:
```bash
uv pip install torch torchvision torchaudio
```

## 3. Recommended Tools
- **Jupyter Notebook / Lab**: Essential for data exploration.
- **MLflow / Weights & Biases**: For tracking your experiments and hyperparameter tuning.
