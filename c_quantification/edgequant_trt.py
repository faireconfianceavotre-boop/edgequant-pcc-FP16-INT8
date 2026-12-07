# Étape C.3 — Backend TensorRT (notebook, section 11.5). S'exécute dans le Python de Colab, à côté de edgequant.py.
#
# EdgeQuant-PCC, backend TensorRT : la même synthèse, exportée en ONNX puis compilée par TensorRT.
# TensorRT 11 n'a plus d'interrupteur FP16/INT8 ni de calibrateur : la précision est écrite dans le modèle.
#   - FP16 : couches exportées en FP16 ;
#   - INT8 : nœuds QuantizeLinear/DequantizeLinear (Q/DQ) avec les échelles calibrées sur loot et redandblack,
#            activations INT8 signées symétriques (seul format INT8 de TensorRT), poids par canal de sortie
#            (ou une seule échelle par noyau avec "int8_poids": "tenseur").
# Mesures identiques à edgequant.py : qualité (D1), latence, mémoire, énergie (NVML). Les échecs sont enregistrés.
#   python edgequant_trt.py --config CONFIG.json --sortie DOSSIER
import argparse, json, os, time, traceback
import numpy as np
import torch
import torch.nn.functional as F
import tensorrt as trt
import edgequant as eq

class CoucheQDQ(torch.nn.Module):
    """Version exportable d'une couche : FP32, FP16, ou INT8 par Q/DQ (fake_quantize -> QuantizeLinear/DequantizeLinear)."""
    def __init__(self, c, poids_par_canal=True):
        super().__init__()
        self.pas, self.mode, self.par_canal = c.pas, c.mode, poids_par_canal
        self.w, self.b = c.w, c.b
        if self.mode == "int8":
            self.echelle_x = float(c.borne) / 127                 # symétrique signé, comme TensorRT
            self.echelles_w = (c.w.abs().amax(dim=(0, 2, 3, 4)).clamp(min=1e-12) / 127).float()
            self.echelle_w = float(c.w.abs().max()) / 127
    def forward(self, x):
        padding = 1 if self.pas == 1 else 0
        if self.mode == "fp16":
            y = F.conv_transpose3d(x.half(), self.w.half(), self.b.half(), stride=self.pas, padding=padding)
        elif self.mode == "int8":
            x = x.float()
            xq = torch.fake_quantize_per_tensor_affine(x, self.echelle_x, 0, -128, 127)
            if self.par_canal:
                wq = torch.fake_quantize_per_channel_affine(self.w, self.echelles_w,
                                                            torch.zeros_like(self.echelles_w, dtype=torch.int32), 1, -128, 127)
            else:                                          # une seule échelle pour tout le noyau
                wq = torch.fake_quantize_per_tensor_affine(self.w, self.echelle_w, 0, -128, 127)
            y = F.conv_transpose3d(xq, wq, self.b, stride=self.pas, padding=padding)
        else:
            y = F.conv_transpose3d(x.float(), self.w, self.b, stride=self.pas, padding=padding)
        if self.pas == 2:
            y = y[:, :, :-1, :-1, :-1]
        return F.relu(y)

class SyntheseQDQ(torch.nn.Module):
    def __init__(self, modele, poids_par_canal=True):
        super().__init__()
        self.couches = torch.nn.ModuleList([CoucheQDQ(c, poids_par_canal) for c in modele.couches])
    def forward(self, x):
        for b in range(3):
            t1 = self.couches[3 * b](x)
            t3 = self.couches[3 * b + 2](self.couches[3 * b + 1](t1))
            x = t1 + t3 if t1.dtype == t3.dtype else t1.float() + t3.float()
        return self.couches[9](x).float()

class MoteurTRT:
    """Moteur TensorRT appelable comme le modèle PyTorch : entrée et sortie sont des tenseurs CUDA (lot fixe)."""
    def __init__(self, chemin_onnx, lot, journal):
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse(open(chemin_onnx, "rb").read()):
            erreurs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError("analyse ONNX : " + " | ".join(erreurs))
        config = builder.create_builder_config()
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED   # pour lire la précision de chaque couche
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError("TensorRT n'a pas pu construire le moteur (voir le journal)")
        self.moteur = trt.Runtime(logger).deserialize_cuda_engine(plan)
        self.contexte = self.moteur.create_execution_context()
        self.entree, self.sortie = self.moteur.get_tensor_name(0), self.moteur.get_tensor_name(1)
        self.lot = lot
        self.y = torch.empty((lot, 1, 64, 64, 64), device="cuda", dtype=torch.float32)
        journal["taille_moteur_Mo"] = plan.nbytes / 1e6
        # Précision réellement choisie par TensorRT pour chaque couche (si l'inspecteur le permet)
        try:
            inspecteur = self.moteur.create_engine_inspector()
            info = json.loads(inspecteur.get_engine_information(trt.LayerInformationFormat.JSON))
            resume = []
            for c in info.get("Layers", []):
                if isinstance(c, str):
                    resume.append(dict(nom=c))
                    continue
                e, s_ = (c.get("Inputs") or [{}])[0], (c.get("Outputs") or [{}])[0]
                resume.append(dict(nom=c.get("Name", ""), type=c.get("LayerType", ""), entree=e.get("Format/Datatype", ""),
                                   sortie=s_.get("Format/Datatype", ""), tactique=str(c.get("TacticName", ""))))
            journal["couches_moteur"] = json.dumps(resume)
        except Exception as e:
            journal["couches_moteur"] = f"indisponible : {e}"
    def __call__(self, x):
        if x.shape[0] != self.lot:                       # dernier lot incomplet : on complète par des zéros
            x = torch.cat([x, torch.zeros((self.lot - x.shape[0],) + tuple(x.shape[1:]), device=x.device, dtype=x.dtype)])
        x = x.contiguous()
        self.contexte.set_tensor_address(self.entree, x.data_ptr())
        self.contexte.set_tensor_address(self.sortie, self.y.data_ptr())
        self.contexte.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return self.y

if __name__ == "__main__":
    import pynvml
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--sortie", required=True)
    args = p.parse_args()
    cfg = json.load(open(args.config))
    os.makedirs(args.sortie, exist_ok=True)
    pynvml.nvmlInit()
    eq.pynvml, eq.GPU = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
    lot = cfg.get("lot", 1)
    for cas in cfg["cas"]:
        ligne = dict(experience=cfg["nom"], cas=cas["nom"], backend=f"tensorrt {trt.__version__}", lot=lot,
                     precision=cfg.get("precision", "fp32"))
        try:
            d = np.load(cas["entree"])
            modele = eq.Synthese(np.load(cas["poids"])).cuda().eval()
            calibration = torch.from_numpy(np.concatenate([np.load(f)["y_hat"] for f in cas.get("calibration", [])]))
            modes = eq.configurer(modele, {**cfg, "int8_activations": "statique"}, calibration)
            ligne["modes"] = json.dumps(modes)
            onnx = f"{args.sortie}/{cfg['nom']}_{cas['nom']}.onnx"
            exportable = SyntheseQDQ(modele, cfg.get("int8_poids", "canal") == "canal").eval()
            with torch.no_grad():
                torch.onnx.export(exportable, torch.zeros((lot, 64, 8, 8, 8), device="cuda"), onnx, opset_version=19,
                                  input_names=["y_hat"], output_names=["x_hat"], dynamo=False)
            moteur = MoteurTRT(onnx, lot, ligne)
            y_hat = torch.from_numpy(d["y_hat"]).cuda()
            original, ref = eq.original_et_reference(cas, d)
            def appel(x):
                n = x.shape[0]
                return moteur(x)[:n]
            nuage = eq.decoder_nuage(appel, y_hat, d["seuils"][d["indices_seuil"]], d["origines"], lot)
            qualite = eq.d1_psnr(original, nuage.astype(np.float64))
            m = eq.mesurer(appel, y_hat, lot, cfg.get("duree", 30), cfg.get("pause", 8)) if cas.get("energie", True) \
                else dict(durees_passes_s=[])
            ligne.update(points=len(nuage), points_differents=len(np.setxor1d(eq.cles(nuage), eq.cles(d["nuage_reference"]))),
                         d1_psnr_reference_tf=ref["d1_psnr"], **qualite, delta_d1_psnr_dB=qualite["d1_psnr"] - ref["d1_psnr"],
                         **{k: v for k, v in m.items() if k != "durees_passes_s"}, statut="ok")
            print(f"{cfg['nom']:30s} {cas['nom']:30s} D1 {qualite['d1_psnr']:.4f} (Δ {ligne['delta_d1_psnr_dB']:+.4f} dB) | "
                  + (f"{m['temps_par_bloc_ms']:.2f} ms/bloc, {m['energie_par_bloc_mJ']:.0f} mJ/bloc" if "temps_par_bloc_ms" in m else ""),
                  flush=True)
        except Exception as e:
            ligne.update(statut="échec", erreur=f"{type(e).__name__}: {e}"[:3000], trace=traceback.format_exc()[-3000:])
            print(f"{cfg['nom']:30s} {cas['nom']:30s} ÉCHEC : {ligne['erreur'][:500]}", flush=True)
        with open(f"{args.sortie}/resultats_trt.jsonl", "a") as f:
            f.write(json.dumps({k: v for k, v in ligne.items() if k != "couches_moteur"}) + "\n")
        with open(f"{args.sortie}/moteurs_trt.jsonl", "a") as f:
            f.write(json.dumps(dict(experience=cfg["nom"], cas=cas["nom"], couches_moteur=ligne.get("couches_moteur"))) + "\n")
        torch.cuda.empty_cache()