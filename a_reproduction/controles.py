"""Étape A.4 — Contrôles de la reproduction (notebook, section 9).

1. Contenu du checkpoint : l'architecture c3p est-elle bien celle des poids chargés ? Combien de paramètres ?
2. Flux identiques : notre flux compressé est-il identique à celui des auteurs (contenu décompressé, hors en-tête gzip) ?
3. Répétabilité du décodage : le décodage entropique de y dépend de σ, calculé par un réseau sur GPU ; un écart minime
   entre encodeur et décodeur fait dérailler un bloc entier. On décode 3 fois le même flux avec TF_CUDNN_DETERMINISTIC=1
   (réglage utilisé partout) et 3 fois sans.

    python3 a_reproduction/controles.py      (après campagne.py)
"""
import filecmp
import gzip
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd

from a_reproduction.codec import EVALUER, chemins, lancer
from commun.config import ENV_TF, MODEL_CONFIG, PY_TF, RES

ICI = os.path.dirname(os.path.abspath(__file__))
PC, LAM = "longdress_vox10_1300", "1.00e-04"


def contenu_checkpoint():
    c = chemins(PC, LAM)
    r = subprocess.run([PY_TF, f"{ICI}/lister_checkpoint.py", c["checkpoint"], f"{RES}/checkpoint_variables.json"],
                       env=ENV_TF, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    groupes = json.load(open(f"{RES}/checkpoint_variables.json"))
    total = 0
    for groupe, variables in groupes.items():
        n = sum(v[2] for v in variables)
        total += n
        print(f"{groupe:40s} {len(variables):3d} variables {n:>10,d} paramètres".replace(",", " "),
              "| noyaux :", [tuple(v[1]) for v in variables if len(v[1]) == 5][:4])
    print(f"total : {total:,d} paramètres".replace(",", " "))


def flux_identiques():
    mesures = pd.read_csv(f"{RES}/mesures.csv", dtype={"lambda_": str})
    for pc, lam in zip(mesures.nuage, mesures.lambda_):
        c = chemins(pc, lam)
        ref = f"{c['ref']}/{pc}_d1.ply.bin"
        a, b = open(c["flux"], "rb").read(), open(ref, "rb").read()
        print(f"{pc} λ={lam} : fichier identique = {filecmp.cmp(c['flux'], ref, shallow=False)} | "
              f"contenu décompressé identique = {gzip.decompress(a) == gzip.decompress(b)} "
              f"(les en-têtes gzip contiennent la date et le nom)")


def repetabilite():
    c = chemins(PC, LAM)
    env_defaut = {k: v for k, v in ENV_TF.items() if k != "TF_CUDNN_DETERMINISTIC"}
    lignes = []
    for mode, env in (("deterministe", ENV_TF), ("defaut", env_defaut)):
        for essai in (1, 2, 3):
            sortie = f"{c['dossier']}/repetition_{mode}_{essai}.ply"
            m = lancer(f"{PC}_{LAM}_repetition_{mode}_{essai}",
                       ["decompress_octree.py", "--input_files", c["flux"], "--output_files", sortie,
                        "--checkpoint_dir", c["checkpoint"], "--model_config", MODEL_CONFIG], env=env)
            r = subprocess.run([PY_TF, EVALUER, c["original"], sortie, c["decode_encodeur"], c["flux"], sortie + ".json"],
                               env=ENV_TF, capture_output=True, text=True)
            assert r.returncode == 0, r.stderr[-1500:]
            e = json.load(open(sortie + ".json"))
            lignes.append(dict(mode=mode, essai=essai, temps_s=round(m["temps_s"], 1), gpu_energie_J=round(m["gpu_energie_J"]),
                               points=e["decodeur_points"], d1_psnr=round(e["decodeur_d1_psnr"], 4),
                               identique_a_l_encodeur=e["decodeur_egal_encodeur"],
                               points_differents=e["points_seulement_decodeur"] + e["points_seulement_encodeur"]))
            pd.DataFrame(lignes).to_csv(f"{RES}/repetabilite.csv", index=False)
    print(pd.DataFrame(lignes).to_string(index=False))


if __name__ == "__main__":
    contenu_checkpoint()
    flux_identiques()
    repetabilite()
