# Étape C — Compile des modèles ONNX avec TensorRT et affiche le noyau choisi pour chaque convolution
# (notebook, section 11.5). Utilisé avec TensorRT 10.16 (environnement séparé, installer_trt10.sh).
# TensorRT 10 accepte encore les drapeaux INT8/FP16 du constructeur : on les active en plus des nœuds Q/DQ.
# Résultat sur T4 : TensorRT 10.16 aussi retombe en FP16 pour les convolutions 3D.
#
#   /content/trt10_env/bin/python inspecter_trt.py MODELE1.onnx [MODELE2.onnx ...]
import json, sys, tensorrt as trt

for chemin in sys.argv[1:]:
    logger = trt.Logger(trt.Logger.ERROR); b = trt.Builder(logger)
    n = b.create_network(0)
    p = trt.OnnxParser(n, logger)
    if not p.parse(open(chemin, "rb").read()):
        print(chemin, "analyse ONNX impossible :", [str(p.get_error(i)) for i in range(p.num_errors)]); continue
    c = b.create_builder_config(); c.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    for drapeau in ("INT8", "FP16"):
        if hasattr(trt.BuilderFlag, drapeau):
            c.set_flag(getattr(trt.BuilderFlag, drapeau))
    plan = b.build_serialized_network(n, c)
    if plan is None:
        print(chemin, "moteur impossible à construire"); continue
    e = trt.Runtime(logger).deserialize_cuda_engine(plan)
    info = json.loads(e.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
    tactiques = [str(l.get("TacticName"))[:70] for l in info["Layers"] if "onv" in str(l.get("LayerType"))]
    print(chemin.split("/")[-1], "->", tactiques)
