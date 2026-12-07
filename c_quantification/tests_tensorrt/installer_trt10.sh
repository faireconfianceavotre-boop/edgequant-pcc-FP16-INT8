#!/usr/bin/env bash
# Étape C — TensorRT 10.x (version précédente, CUDA 12) dans un environnement séparé, sans toucher à TensorRT 11
# (notebook, section 11.5). Puis compilation des modèles de test et de la synthèse INT8, et noyaux choisis.
#
#   bash installer_trt10.sh      (après installation/installer_colab.sh et essais_trt.py)
set -euo pipefail
ICI="$(cd "$(dirname "$0")" && pwd)"
if [ ! -x /content/trt10_env/bin/python ]; then
  MAMBA_ROOT_PREFIX=/content/mamba /content/bin/micromamba create -y -q -p /content/trt10_env -c conda-forge python=3.11 pip
fi
/content/trt10_env/bin/pip install -q "tensorrt-cu12<11" numpy 2>&1 | tail -n 2 || true
/content/trt10_env/bin/python -c "import tensorrt as t; print('TensorRT', t.__version__)"

# Modèles ONNX de test (PyTorch, Python de Colab), puis inspection avec TensorRT 10
python3 "$ICI/exporter_onnx_test.py" /content/pcc
SYNTHESE_INT8=$(ls /content/pcc/edgequant/essai_trt/essai_trt_int8_*.onnx | head -n 1)
/content/trt10_env/bin/python "$ICI/inspecter_trt.py" /content/pcc/test_conv3d_int8.onnx /content/pcc/test_deconv3d_int8.onnx "$SYNTHESE_INT8"
