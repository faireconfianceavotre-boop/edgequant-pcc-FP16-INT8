# Étape D — Décodeur complet (notebook, section 11.8). S'exécute dans le Python de Colab.
#
# Décodeur hybride, étape 2 (PyTorch) : ŷ de chaque bloc -> synthèse (précision au choix) -> seuillage avec le seuil
# transmis -> nuage reconstruit écrit en .ply binaire (x, y, z en float32).
#   python decodeur_etape2.py --entree Y.npz --poids P.npz --sortie N.ply --precision fp16 --lot 16 --memoire channels_last
import argparse, os, sys
# La synthèse PyTorch (edgequant.py) est dans le dossier de l'étape C
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "c_quantification"))
import numpy as np
import torch
import edgequant as eq
p = argparse.ArgumentParser()
p.add_argument("--entree", required=True); p.add_argument("--poids", required=True); p.add_argument("--sortie", required=True)
p.add_argument("--precision", default="fp32"); p.add_argument("--lot", type=int, default=1)
p.add_argument("--cudnn", default="benchmark"); p.add_argument("--memoire", default="ncdhw")
args = p.parse_args()
torch.backends.cudnn.benchmark = args.cudnn == "benchmark"
torch.backends.cudnn.deterministic = args.cudnn == "deterministe"
d = np.load(args.entree)
modele = eq.Synthese(np.load(args.poids)).cuda().eval()
y_hat = torch.from_numpy(d["y_hat"]).cuda()
if args.memoire == "channels_last":
    modele = modele.to(memory_format=torch.channels_last_3d)
    y_hat = y_hat.contiguous(memory_format=torch.channels_last_3d)
eq.configurer(modele, {"precision": args.precision})
nuage = eq.decoder_nuage(modele, y_hat, d["seuils"], d["origines"], args.lot).astype(np.float32)
with open(args.sortie, "wb") as f:
    f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(nuage)}\nproperty float x\nproperty float y\n"
            f"property float z\nend_header\n".encode())
    f.write(nuage.tobytes())