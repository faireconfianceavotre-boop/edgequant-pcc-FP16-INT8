# Étape C — Test isolé : TensorRT a-t-il un noyau INT8 pour une convolution 3D sur ce GPU ? (notebook, section 11.5)
# Une Conv3d et une ConvTranspose3d (32 → 32 canaux, noyau 3) avec nœuds Q/DQ INT8, compilées par TensorRT ;
# on affiche la « tactique » (le noyau CUDA) choisie pour chaque convolution.
# Résultat sur T4 (TensorRT 11.4, 11.5) : noyaux FP32/FP16 seulement, aucun noyau INT8 3D.
#
#   python3 test_int8_conv3d.py
import json, torch, tensorrt as trt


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


for transposee in (False, True):
    torch.onnx.export(Test(transposee).eval(), torch.zeros((4, 32, 32, 32, 32), device="cuda"), "/tmp/t.onnx", opset_version=19, dynamo=False)
    logger = trt.Logger(trt.Logger.ERROR); b = trt.Builder(logger); n = b.create_network(0); p = trt.OnnxParser(n, logger)
    p.parse(open("/tmp/t.onnx", "rb").read())
    c = b.create_builder_config(); c.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    e = trt.Runtime(logger).deserialize_cuda_engine(b.build_serialized_network(n, c))
    info = json.loads(e.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
    print("ConvTranspose3d" if transposee else "Conv3d", "->", [l.get("TacticName") for l in info["Layers"] if "onv" in str(l.get("LayerType"))])
