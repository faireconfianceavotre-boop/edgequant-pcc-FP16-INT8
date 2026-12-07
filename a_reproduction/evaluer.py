# Étape A — Évaluation d'un cas avec la métrique officielle du dépôt (notebook, section 5).
# S'exécute dans l'environnement des auteurs (Python 3.6, TensorFlow 1.15) : il importe leur code.
#
#   python evaluer.py ORIGINAL.ply DECODE.ply DECODE_ENCODEUR.ply FLUX.bin SORTIE.json
#
# Métriques (comme l'article) : D1 MSE (point à point, pire des deux sens), D1 PSNR (crête 1023), débit (bits par point
# d'entrée), taille. D2 n'est pas calculé : il exige les normales de référence MPEG, qui ne sont pas publiques.
# On vérifie aussi que le décodeur retrouve exactement la reconstruction calculée par l'encodeur.
import json, os, sys
sys.path.insert(0, "/content/pcc_geo_cnn_v2/src")
import numpy as np
from scipy.spatial import cKDTree
from utils import pc_io
from utils.pc_metric import compute_metrics

original, decode, decode_encodeur, flux, sortie = sys.argv[1:6]
p0 = pc_io.load_pc(original)[:, :3]
resultat = dict(points_original=int(len(p0)), taille_octets=os.path.getsize(flux),
                bpp=os.path.getsize(flux) * 8 / len(p0))
nuages = {}
for nom, chemin in (("decodeur", decode), ("encodeur", decode_encodeur)):
    p = pc_io.load_pc(chemin)[:, :3]
    nuages[nom] = p
    metriques = compute_metrics(p0, p, 1023)                      # métrique officielle, crête 1023
    resultat.update({f"{nom}_{k}": float(v) for k, v in metriques.items()})
    resultat[f"{nom}_points"] = int(len(p))

# Le décodeur retrouve-t-il exactement la reconstruction de l'encodeur ?
a = set(map(tuple, nuages["decodeur"].astype(np.int64)))
b = set(map(tuple, nuages["encodeur"].astype(np.int64)))
resultat.update(decodeur_egal_encodeur=(a == b), points_seulement_decodeur=len(a - b), points_seulement_encodeur=len(b - a))

# Erreur de chaque point (carré de la distance au plus proche voisin), gardée pour les figures
d_ab = cKDTree(nuages["decodeur"]).query(p0)[0] ** 2             # original -> décodé
d_ba = cKDTree(p0).query(nuages["decodeur"])[0] ** 2             # décodé -> original
np.savez_compressed(sortie.replace(".json", ".erreurs.npz"), d_ab=np.round(d_ab).astype(np.uint16), d_ba=np.round(d_ba).astype(np.uint16))
resultat.update(erreur_max_ab=float(d_ab.max() ** 0.5), erreur_max_ba=float(d_ba.max() ** 0.5),
                part_points_exacts_ab=float((d_ab == 0).mean()), part_points_exacts_ba=float((d_ba == 0).mean()))
json.dump(resultat, open(sortie, "w"), indent=1)
print(json.dumps(resultat, indent=1))
