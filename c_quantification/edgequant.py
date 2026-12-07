# Étape C.2 — Banc de mesure PyTorch (notebook, section 11.2). S'exécute dans le Python de Colab.
# Lancé par experiences.py (une configuration JSON par expérience) ; ses fonctions sont aussi utilisées par
# edgequant_trt.py et par l'étape D.
#
# EdgeQuant-PCC : la synthèse du décodeur (91 % de l'énergie de décodage, section 10) portée en PyTorch,
# exécutée avec une configuration de précision par couche (FP32, FP16, INT8), puis mesurée :
# qualité 3D (D1 PSNR, comme utils/pc_metric.py), latence, mémoire GPU, énergie GPU (compteur NVML).
# Le reste du décodeur (décodage entropique, hyper-synthèse) reste celui des auteurs en FP32 : ses sorties ŷ
# sont lues dans les fichiers produits par exporter.py, avec le seuil transmis dans le flux pour chaque bloc.
#   python edgequant.py --config CONFIG.json --sortie DOSSIER
import argparse, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

COUCHES = [f"s{i}" for i in range(10)]
PAS = [2, 1, 1, 2, 1, 1, 2, 1, 1, 1]          # pas de chaque couche (le 1er de chaque bloc sur-échantillonne)

# ---------- Quantification simulée INT8 (« fake quant ») : valeurs arrondies sur 256 niveaux, calcul en FP32 ----------
def quantifier_poids(w):
    """INT8 symétrique par canal de sortie (axe 1 des poids ConvTranspose3d : Cin, Cout, k, k, k)."""
    echelle = w.abs().amax(dim=(0, 2, 3, 4), keepdim=True).clamp(min=1e-12) / 127
    return (w / echelle).round().clamp(-127, 127) * echelle

def quantifier_activation(x, borne, non_signe):
    """INT8 par tenseur : [0, borne] sur 255 niveaux si l'entrée est positive (après ReLU), sinon [-borne, borne] sur 254."""
    if non_signe:
        echelle = borne / 255
        return (x / echelle).round().clamp(0, 255) * echelle
    echelle = borne / 127
    return (x / echelle).round().clamp(-127, 127) * echelle

class Couche(torch.nn.Module):
    """Conv3DTranspose de Keras (padding « same », channels_first), noyau 3, suivie d'un ReLU."""
    def __init__(self, noyau_tf, biais, pas):
        super().__init__()
        # Keras : (k, k, k, Cout, Cin) -> PyTorch ConvTranspose3d : (Cin, Cout, k, k, k)
        self.register_buffer("w", torch.from_numpy(np.ascontiguousarray(noyau_tf.transpose(4, 3, 0, 1, 2))))
        self.register_buffer("b", torch.from_numpy(biais))
        self.pas = pas
        self.mode = "fp32"                     # fp32 | fp16 | int8
        self.dynamique = False                 # INT8 : bornes d'activation calculées à chaque appel
        self.borne, self.non_signe = None, False
        self.forcer_signe = False              # INT8 signé seulement (format de TensorRT), même pour les entrées positives
        self.collecte = None                   # calibration : liste de (max, quantile) par lot
    def preparer(self):
        self.w16, self.b16 = self.w.half(), self.b.half()
        self.wq = quantifier_poids(self.w)
    def forward(self, x):
        if self.collecte is not None:          # calibration : statistiques de l'entrée
            a = x.detach().float().abs().flatten()
            echantillon = a[torch.randint(0, a.numel(), (min(a.numel(), 4_000_000),), device=a.device)]
            self.collecte.append((float(a.max()), float(torch.quantile(echantillon, 0.9999)), float(x.min()) >= 0))
        # « same » de Keras : pas 1 -> padding 1 ; pas 2 -> padding 0 puis on retire la dernière tranche
        padding = 1 if self.pas == 1 else 0
        if self.mode == "fp16":
            y = F.conv_transpose3d(x.half(), self.w16, self.b16, stride=self.pas, padding=padding)
        elif self.mode == "int8":
            x = x.float()
            if self.dynamique:
                non_signe = bool(x.min() >= 0) and not self.forcer_signe
                borne = x.abs().max().clamp(min=1e-12)
            else:
                non_signe, borne = self.non_signe, self.borne
            y = F.conv_transpose3d(quantifier_activation(x, borne, non_signe), self.wq, self.b, stride=self.pas, padding=padding)
        else:
            y = F.conv_transpose3d(x.float(), self.w, self.b, stride=self.pas, padding=padding)
        if self.pas == 2:
            y = y[:, :, :-1, :-1, :-1]
        return F.relu(y)

class Synthese(torch.nn.Module):
    """SynthesisTransformProgressiveV2 des auteurs : 3 blocs résiduels (sortie = 1re couche + 3e couche), puis une couche finale."""
    def __init__(self, poids):
        super().__init__()
        self.couches = torch.nn.ModuleList([Couche(poids[f"s{i}_noyau"], poids[f"s{i}_biais"], PAS[i]) for i in range(10)])
    def forward(self, x):
        for b in range(3):
            t1 = self.couches[3 * b](x)
            t3 = self.couches[3 * b + 2](self.couches[3 * b + 1](t1))
            x = t1 + t3 if t1.dtype == t3.dtype else t1.float() + t3.float()
        return self.couches[9](x).float()

def configurer(modele, cfg, calibration=None, appareil="cuda"):
    """Précision de chaque couche : cfg['precision'] (globale) puis cfg['couches'] (exceptions, quantification sélective)."""
    modes = {n: cfg.get("precision", "fp32") for n in COUCHES}
    modes.update(cfg.get("couches", {}))
    for nom, c in zip(COUCHES, modele.couches):
        c.mode = modes[nom]
        c.dynamique = cfg.get("int8_activations", "statique") == "dynamique"
        c.forcer_signe = cfg.get("int8_format", "non_signe") == "signe"
        c.preparer()
    if any(c.mode == "int8" and not c.dynamique for c in modele.couches):
        assert calibration is not None, "INT8 statique : il faut des données de calibration"
        for c in modele.couches:
            c.collecte = []
        modes_sauves = [c.mode for c in modele.couches]
        for c in modele.couches:
            c.mode = "fp32"                    # statistiques prises sur le modèle FP32
        with torch.no_grad():
            for lot in torch.split(calibration, 8):
                modele(lot.to(appareil))
        methode = cfg.get("calibration", "quantile")
        for c, mode in zip(modele.couches, modes_sauves):
            maxs, quantiles, positifs = zip(*c.collecte)
            c.borne = torch.tensor(max(maxs) if methode == "max" else float(np.mean(quantiles)), device=appareil)
            c.non_signe = all(positifs) and not c.forcer_signe
            c.collecte, c.mode = None, mode
    return modes

# ---------- Mesures ----------
def d1_psnr(p0, p1, crete=1023):
    """Comme utils/pc_metric.compute_metrics : erreur point-à-point, max des deux sens, PSNR avec crête 3·1023²."""
    if len(p1) == 0:
        return dict(d1_psnr=float("nan"), d1_mse=float("nan"))
    ab = cKDTree(p1).query(p0, workers=-1)[0] ** 2
    ba = cKDTree(p0).query(p1, workers=-1)[0] ** 2
    mse = max(ab.mean(), ba.mean())
    return dict(d1_psnr=float(10 * np.log10(3 * crete ** 2 / mse)) if mse > 0 else float("inf"), d1_mse=float(mse),
                d1_mse_AB=float(ab.mean()), d1_mse_BA=float(ba.mean()))

def decoder_nuage(modele, y_hat, seuils, origines, lot):
    """Synthèse de tous les blocs puis seuillage avec le seuil transmis (comparaison en float64, comme numpy chez les auteurs)."""
    points = []
    with torch.no_grad():
        for debut in range(0, len(y_hat), lot):
            xh = modele(y_hat[debut:debut + lot])[:, 0].double()
            for j in range(xh.shape[0]):
                p = torch.nonzero(xh[j] > seuils[debut + j]).cpu().numpy()
                points.append(p + origines[debut + j])
    return np.vstack(points).astype(np.int32)

def cles(points):
    """Un entier par point (coordonnées < 1024) pour comparer deux nuages vite."""
    p = points.astype(np.int64)
    return (p[:, 0] << 20) | (p[:, 1] << 10) | p[:, 2]

def original_et_reference(cas, d):
    """Nuage original et D1 du décodeur TensorFlow, calculés une fois puis gardés à côté des fichiers d'entrée."""
    cache = cas["entree"].replace(".npz", ".original.npy")
    if not os.path.exists(cache):
        from plyfile import PlyData
        v = PlyData.read(cas["original"])["vertex"]
        np.save(cache, np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64))
    original = np.load(cache)
    cache_ref = cas["entree"].replace(".npz", ".reference.json")
    if not os.path.exists(cache_ref):
        json.dump(d1_psnr(original, d["nuage_reference"].astype(np.float64)), open(cache_ref, "w"))
    return original, json.load(open(cache_ref))

def energie_mJ():
    return float(pynvml.nvmlDeviceGetTotalEnergyConsumption(GPU))

def mesurer(modele, y_hat, lot, duree, pause):
    """Exécute la synthèse de tous les blocs en boucle pendant au moins `duree` s ; énergie par le compteur NVML."""
    with torch.no_grad():
        for _ in range(3):                                         # échauffement (et choix des algorithmes cuDNN)
            for debut in range(0, len(y_hat), lot):
                modele(y_hat[debut:debut + lot])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        passes, durees_passes = 0, []
        e0, t0 = energie_mJ(), time.perf_counter()
        while True:
            tp = time.perf_counter()
            for debut in range(0, len(y_hat), lot):
                modele(y_hat[debut:debut + lot])
            torch.cuda.synchronize()
            durees_passes.append(time.perf_counter() - tp)
            passes += 1
            if time.perf_counter() - t0 >= duree:
                break
        t1, e1 = time.perf_counter(), energie_mJ()
    memoire = torch.cuda.max_memory_allocated() / 2 ** 20
    time.sleep(pause)                                              # GPU allumé sans calcul : plancher de puissance
    e2 = energie_mJ()
    plancher_W = (e2 - e1) / 1000 / pause
    n = passes * len(y_hat)
    energie = (e1 - e0) / 1000
    return dict(passes=passes, blocs_mesures=n, duree_s=t1 - t0, temps_par_bloc_ms=1000 * (t1 - t0) / n,
                energie_gpu_J=energie, energie_par_bloc_mJ=1000 * energie / n, puissance_W=energie / (t1 - t0),
                plancher_W=plancher_W, energie_au_dessus_plancher_par_bloc_mJ=1000 * (energie - plancher_W * (t1 - t0)) / n,
                memoire_max_Mio=memoire, durees_passes_s=durees_passes)

if __name__ == "__main__":
    import pynvml
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--sortie", required=True)
    args = p.parse_args()
    cfg = json.load(open(args.config))
    os.makedirs(args.sortie, exist_ok=True)
    pynvml.nvmlInit(); GPU = pynvml.nvmlDeviceGetHandleByIndex(0)
    torch.backends.cudnn.benchmark = cfg.get("cudnn", "deterministe") == "benchmark"
    torch.backends.cudnn.deterministic = cfg.get("cudnn", "deterministe") == "deterministe"
    deja = set()
    if os.path.exists(f"{args.sortie}/resultats.jsonl"):           # reprise : on ne refait pas ce qui est déjà mesuré
        for l in open(f"{args.sortie}/resultats.jsonl"):
            r = json.loads(l)
            deja.add((r["experience"], r["cas"]))
    for cas in cfg["cas"]:
        if (cfg["nom"], cas["nom"]) in deja and not cfg.get("refaire", False):
            print(f"{cfg['nom']:30s} {cas['nom']:30s} déjà mesuré", flush=True)
            continue
        d = np.load(cas["entree"])
        modele = Synthese(np.load(cas["poids"])).cuda().eval()
        calibration = torch.from_numpy(np.concatenate([np.load(f)["y_hat"] for f in cas.get("calibration", [])])) \
            if cas.get("calibration") else None
        y_hat = torch.from_numpy(d["y_hat"]).cuda()
        if cfg.get("memoire", "ncdhw") == "channels_last":       # avant configurer() : les copies FP16/INT8 suivent
            modele = modele.to(memory_format=torch.channels_last_3d)
            y_hat = y_hat.contiguous(memory_format=torch.channels_last_3d)
        modes = configurer(modele, cfg, calibration)
        lot = cfg.get("lot", 1)
        # Qualité
        t = time.time()
        nuage = decoder_nuage(modele, y_hat, d["seuils"][d["indices_seuil"]], d["origines"], lot)
        original, ref = original_et_reference(cas, d)
        qualite = d1_psnr(original, nuage.astype(np.float64))
        n_diff = len(np.setxor1d(cles(nuage), cles(d["nuage_reference"])))
        # Contrôle direct de la synthèse sur 16 blocs : écart à la sortie x̂ de TensorFlow FP32
        with torch.no_grad():
            xh = modele(y_hat[:16]).cpu().numpy()
        ecart = np.abs(xh - d["x_hat_reference_16"])
        # Énergie, latence, mémoire
        m = mesurer(modele, y_hat, lot, cfg.get("duree", 30), cfg.get("pause", 8)) if cas.get("energie", True) \
            else dict(durees_passes_s=[])
        ligne = dict(experience=cfg["nom"], cas=cas["nom"], lot=lot, cudnn=cfg.get("cudnn", "deterministe"),
                     memoire_format=cfg.get("memoire", "ncdhw"), precision=cfg.get("precision", "fp32"),
                     int8_activations=cfg.get("int8_activations", "statique"), calibration=cfg.get("calibration", "quantile"),
                     int8_format=cfg.get("int8_format", "non_signe"), repetition=cfg.get("repetition", 0),
                     modes=json.dumps(modes), points=len(nuage), points_reference=len(d["nuage_reference"]),
                     points_differents=n_diff, d1_psnr_reference_tf=ref["d1_psnr"], **qualite,
                     delta_d1_psnr_dB=qualite["d1_psnr"] - ref["d1_psnr"],
                     x_hat_ecart_max=float(ecart.max()), x_hat_ecart_moyen=float(ecart.mean()),
                     **{k: v for k, v in m.items() if k != "durees_passes_s"}, duree_qualite_s=time.time() - t)
        with open(f"{args.sortie}/resultats.jsonl", "a") as f:
            f.write(json.dumps(ligne) + "\n")
        with open(f"{args.sortie}/passes.jsonl", "a") as f:
            f.write(json.dumps(dict(experience=cfg["nom"], cas=cas["nom"], durees_passes_s=m["durees_passes_s"])) + "\n")
        cout = (f"{m['temps_par_bloc_ms']:.2f} ms/bloc, {m['energie_par_bloc_mJ']:.0f} mJ/bloc "
                f"({m['energie_au_dessus_plancher_par_bloc_mJ']:.0f} au-dessus du plancher), {m['memoire_max_Mio']:.0f} Mio"
                if "temps_par_bloc_ms" in m else "énergie non mesurée")
        print(f"{cfg['nom']:30s} {cas['nom']:30s} D1 {qualite['d1_psnr']:.4f} (Δ {ligne['delta_d1_psnr_dB']:+.4f} dB, "
              f"{ligne['points_differents']} points diff.) | {cout} | écart x̂ max {ligne['x_hat_ecart_max']:.2e}", flush=True)
        del modele, y_hat
        torch.cuda.empty_cache()