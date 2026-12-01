#!/bin/bash
#SBATCH --job-name=f1env
#SBATCH --partition=cs
#SBATCH --account=torch_pr_39_general
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/pa2753/f1/logs/env_%j.out
# Build /scratch/pa2753/f1/env (Python 3.12) with uv; all caches on scratch.
set -euo pipefail
R=/scratch/pa2753/f1
export UV_CACHE_DIR=$R/.uvcache UV_PYTHON_INSTALL_DIR=$R/.uvpython XDG_CACHE_HOME=$R/.cache HF_HOME=$R/.cache/hf
UV=/home/pa2753/.local/bin/uv
$UV python install 3.12
$UV venv --allow-existing --python 3.12 $R/env
$UV pip install --python $R/env/bin/python \
  torch torchvision av opencv-python-headless numpy pandas pyarrow scipy scikit-learn tqdm \
  timm transformers huggingface_hub safetensors faiss-cpu
# Pre-fetch DINOv2 weights (Apache-2.0) so GPU jobs do not download.
$R/env/bin/python - <<'EOF'
import torch, av, cv2, faiss, timm
print("torch", torch.__version__, "cuda", torch.version.cuda, "av", av.__version__, "faiss", faiss.__version__)
torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
print("dinov2_vitb14 cached")
EOF
echo ENV_OK
