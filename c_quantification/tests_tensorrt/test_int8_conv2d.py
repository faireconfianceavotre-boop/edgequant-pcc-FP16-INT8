# Étape C — Contrôle : TensorRT choisit-il un noyau INT8 pour une convolution 2D sur ce GPU ? (notebook, section 11.5)
# Si oui (c'est le cas sur T4), la limite constatée par test_int8_conv3d.py est propre aux convolutions 3D,
# et non à notre export ou à notre installation.
#
#   python3 test_int8_conv2d.py
import json, torch, tensorrt as trt


class Test(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.c = torch.nn.Conv2d(64, 64, 3, padding=1).cuda()

    def forward(self, x):
        xq = torch.fake_quantize_per_tensor_affine(x, 0.05, 0, -128, 127)
        w = self.c.weight
        wq = torch.fake_quantize_per_tensor_affine(w, float(w.abs().max()) / 127, 0, -128, 127)
        return torch.relu(torch.nn.functional.conv2d(xq, wq, self.c.bias, padding=1))


torch.onnx.export(Test().eval(), torch.zeros((4, 64, 128, 128), device="cuda"), "/tmp/t2d.onnx", opset_version=19, dynamo=False)
logger = trt.Logger(trt.Logger.ERROR); b = trt.Builder(logger); n = b.create_network(0); p = trt.OnnxParser(n, logger)
p.parse(open("/tmp/t2d.onnx", "rb").read())
c = b.create_builder_config(); c.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
e = trt.Runtime(logger).deserialize_cuda_engine(b.build_serialized_network(n, c))
info = json.loads(e.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
print("Conv2d ->", [(l.get("LayerType"), l.get("TacticName")) for l in info["Layers"] if "onv" in str(l.get("LayerType"))])
