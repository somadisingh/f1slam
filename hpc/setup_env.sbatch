#!/bin/bash
#SBATCH --job-name=f1env
#SBATCH --partition=n2c48m24
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ss20288/f1/logs/env_%j.out
# Build /scratch/ss20288/f1/env (Python 3.12) with uv. All caches on scratch (home is nearly full).
set -euo pipefail
R=/scratch/ss20288/f1
export UV_CACHE_DIR=$R/.uvcache UV_PYTHON_INSTALL_DIR=$R/.uvpython XDG_CACHE_HOME=$R/.cache PIP_CACHE_DIR=$R/.cache/pip
mkdir -p $R/tools
if [ ! -x $R/tools/bin/uv ]; then
  /share/apps/pyenv/py3.9/bin/python3 -m venv $R/tools
  $R/tools/bin/pip install -q --upgrade pip uv
fi
UV=$R/tools/bin/uv
$UV python install 3.12
$UV venv --allow-existing --python 3.12 $R/env
$UV pip install --python $R/env/bin/python \
  torch torchvision \
  av opencv-python-headless numpy pandas pyarrow scipy scikit-learn matplotlib tqdm einops \
  timm transformers huggingface_hub safetensors faiss-cpu imageio-ffmpeg
$R/env/bin/python - <<'EOF'
import torch, av, cv2, faiss, timm, transformers, numpy, pandas
print("torch", torch.__version__, "cuda build", torch.version.cuda)
print("av", av.__version__, "cv2", cv2.__version__, "faiss", faiss.__version__, "timm", timm.__version__, "transformers", transformers.__version__)
import imageio_ffmpeg; print("ffmpeg", imageio_ffmpeg.get_ffmpeg_exe())
EOF
echo ENV_OK
