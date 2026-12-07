#!/usr/bin/env bash
# Installation sur Google Colab, runtime GPU T4 (« mémoire RAM élevée »). Durée : environ 8 minutes.
# Notebook : sections 1, 10.2 et 11.0.
#
# Le code des auteurs (2020) exige Python 3.6, TensorFlow 1.15, tensorflow-compression 1.3, CUDA 10.0 et cuDNN 7.
# Colab fournit Python 3.12+ et CUDA 12+ : on installe donc un environnement micromamba séparé (/content/pcc_env)
# avec sa propre copie de CUDA 10. Le T4 (Turing) est reconnu par CUDA 10 ; un L4 ou un A100 ne le serait pas.
# Le banc PyTorch / TensorRT (étapes C et D) tourne, lui, dans le Python de Colab.
set -euo pipefail
export MAMBA_ROOT_PREFIX=/content/mamba
t0=$(date +%s)

# 1) micromamba : gestionnaire conda autonome (un seul exécutable)
if [ ! -x /content/bin/micromamba ]; then
  (cd /content && curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba)
fi

# 2) Python 3.6 + CUDA 10.0 + cuDNN 7.6 dans un environnement séparé
if [ ! -x /content/pcc_env/bin/python ]; then
  /content/bin/micromamba create -y -q -p /content/pcc_env -c conda-forge -c defaults \
      python=3.6 pip cudatoolkit=10.0 cudnn=7.6
fi

# 3) Bibliothèques aux versions du requirements.txt des auteurs,
#    + nvidia-ml-py pour lire le compteur d'énergie du GPU (NVML) depuis cet environnement
/content/pcc_env/bin/pip install -q tensorflow-gpu==1.15.0 tensorflow-compression==1.3 protobuf==3.19.6 \
    numpy==1.18.5 scipy==1.4.1 pandas==1.0.5 pyntcloud==0.1.2 numba==0.49.1 tqdm pyyaml \
    nvidia-ml-py==11.495.46 2>&1 | grep -v "WARNING: Running pip" || true

# 4) Code officiel des auteurs (nos mesures : révision b7a4ae2)
if [ ! -d /content/pcc_geo_cnn_v2 ]; then
  git clone -q --depth 1 https://github.com/mauriceqch/pcc_geo_cnn_v2 /content/pcc_geo_cnn_v2
fi
echo "révision du dépôt : $(git -C /content/pcc_geo_cnn_v2 rev-parse --short HEAD)"

# 5) Python de Colab : téléchargement partiel des archives, lecture .ply, NVML, TensorRT, ONNX
pip install -q remotezip plyfile nvidia-ml-py tensorrt-cu13 onnx 2>&1 | tail -n 2 || true

# 6) Vérifications
LD_LIBRARY_PATH=/usr/lib64-nvidia:/content/pcc_env/lib TF_CUDNN_DETERMINISTIC=1 /content/pcc_env/bin/python -c \
  "import tensorflow as tf, tensorflow_compression; print('TensorFlow', tf.__version__, '| GPU visible :', tf.test.is_gpu_available())" 2>&1 | tail -n 1
python3 -c "import torch, tensorrt; print('PyTorch', torch.__version__, '| CUDA', torch.version.cuda, '| TensorRT', tensorrt.__version__)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "installation terminée en $(( $(date +%s) - t0 )) s"
