# Étape C — Modèles ONNX de test (Conv3d et ConvTranspose3d avec Q/DQ INT8) pour TensorRT 10 (notebook, section 11.5).
# S'exécute dans le Python de Colab (PyTorch) ; les fichiers sont ensuite donnés à inspecter_trt.py dans l'environnement
# TensorRT 10 (installer_trt10.sh). opset 17 : version acceptée par TensorRT 10.
#
#   python3 exporter_onnx_test.py [DOSSIER]
import sys, torch

dossier = sys.argv[1] if len(sys.argv) > 1 else "/content/pcc"


class Test(torch.nn.Module):
    def __init__(self, transposee):
        super().__init__()
        self.transposee = transposee
        self.c = (torch.nn.ConvTranspose3d if transposee else torch.nn.Conv3d)(32, 32, 3, padding=1).cuda()

    def forward(self, x):
        xq = torch.fake_quantize_per_tensor_affine(x, 0.05, 0, -128, 127)
        w = self.c.weight
        wq = torch.fake_quantize_per_tensor_affine(w, float(w.abs().max()) / 127, 0, -128, 127)
        f = torch.nn.functional.conv_transpose3d if self.transposee else torch.nn.functional.conv3d
        return torch.relu(f(xq, wq, self.c.bias, padding=1))


for nom, t in (("conv3d", False), ("deconv3d", True)):
    torch.onnx.export(Test(t).eval(), torch.zeros((4, 32, 32, 32, 32), device="cuda"), f"{dossier}/test_{nom}_int8.onnx",
                      opset_version=17, dynamo=False)
